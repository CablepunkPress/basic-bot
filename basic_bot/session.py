"""A running agent, as a front end sees it.

The bountiful command opens a session and hands it to a front end.
The front end does everything through the session. It never touches
the models, the servers, or the database.

    with Session.open(agent_path, data_dir) as session:
        session.start()
        reply = session.send("Hello")
        if reply.memory_update_due:
            session.update_memory()

The agent's folder holds who the agent is. Its data folder holds its
database, its logs, its saved cache, and its backups.

Every way of stopping ends in close(), except a force quit. close()
stops every server the session started.

Modules read config values when their functions run, not when they're
imported. This lets open() apply config.toml after everything is
imported.

How the session works is in bountiful-docs, in technical/session.md.
"""

import fcntl
import logging
import signal
import sqlite3
import threading
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

import basic_bot.config as config
from basic_bot.agent import AgentError, load_agent
from basic_bot.backups import back_up
from basic_bot.chat import TurnInterrupted, chat_with_model, warm_request
from basic_bot.events import Events
from basic_bot.factory import create_runtime
from basic_bot.fold import build_metadata, should_fold
from basic_bot.infrastructure.llamacpp import LLAMA_COMMIT, LLAMA_VERSION
from basic_bot.infrastructure.orchestration import fold_sequential
from basic_bot.infrastructure.server import (
    ServerError,
    set_log_dir,
    set_slot_dir,
    stop_all,
)
from basic_bot.memory import get_messages
from basic_bot.profile import ProfileError, profile_name
from basic_bot.providers.protocol import (
    REASONING_ALWAYS,
    REASONING_NONE,
    ModelInfo,
)
from basic_bot.providers.router import NoModelsError
from basic_bot.shutdown import begin_shutdown, shutting_down

logger = logging.getLogger(__name__)

DEFAULT_USER = "local"

# Log rotation: when the log reaches LOG_MAX_BYTES, it becomes
# {agent-id}.log.1, older files move up a number, and the oldest
# beyond LOG_BACKUPS is deleted. Total size stays under about
# LOG_MAX_BYTES * (LOG_BACKUPS + 1).
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUPS = 3


class SessionError(Exception):
    """Something to tell the user. The message is user-facing."""


class SessionBusy(SessionError):
    """The session is still answering; try again when it's done."""


class SessionInterrupted(SessionError):
    """The user interrupted the turn, so nothing of it was saved."""


INTERRUPTED = (
    "You interrupted the agent, so this message wasn't sent. "
    "You can send it again."
)


@dataclass
class Reply:
    """The answer to one message, with what actually produced it.

    sent_at and replied_at are UTC ISO timestamps: when the user's
    message arrived, and when the reply was finished. They're the
    times stored with messages seq and seq + 1.

    memory_update_due means the conversation is ready to fold: the
    front end should call update_memory() next, and show that the
    agent is updating its memory while it runs.
    """
    text: str
    seq: int
    model_used: str
    display_name: str
    effort: str | None
    thinking: bool
    fallback: bool
    sent_at: str
    replied_at: str
    memory_update_due: bool


@dataclass
class Controls:
    """What a front end should show, and the settings in effect."""
    host: str
    hosts: list[str]
    model: ModelInfo
    models: list[ModelInfo]          # the current host's models, by rank
    reasoning_shown: bool            # show the Deep Reasoning toggle
    reasoning_locked: bool           # shown checked, and can't be changed
    reasoning_on: bool
    effort_levels: list[str] | None  # None: don't show effort
    effort: str | None
    settings_shown: bool


def _utc_now() -> str:
    """The current time, as stored: a UTC ISO timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _read_config(agent_path: Path) -> dict:
    config_file = agent_path / "config.toml"
    if config_file.exists():
        return tomllib.loads(config_file.read_text())
    return {}


def _configure_logging(agent_id: str, log_path: Path, to_terminal: bool) -> None:
    """Send engine logs to the rotating file, and optionally the terminal."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            log_path,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUPS,
            encoding="utf-8",
        ),
    ]
    if to_terminal:
        handlers.append(logging.StreamHandler())

    logging.basicConfig(
        format=f"%(asctime)s - [{agent_id}] %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
        handlers=handlers,
        force=True,
    )


def _stop_on_signal(signum, frame) -> None:
    """Turn a hang-up or termination into an orderly shutdown.

    Shutdown begins at once, so cleanup that runs while the program
    unwinds, like a fold resuming chat, doesn't start a server. Then
    raising SystemExit unwinds the program normally, so the
    `with Session.open(...)` block runs close() and stops llama-server.
    """
    logger.info("Received %s, shutting down", signal.Signals(signum).name)
    begin_shutdown()
    raise SystemExit(128 + signum)


def _handle_shutdown_signals() -> None:
    """Shut down cleanly when the window closes, or on logout or kill.

    Closing the terminal window sends SIGHUP; logout or `kill` sends
    SIGTERM. By default either ends Python on the spot, skipping
    close(). Python only allows handlers from the main thread, which
    is where a session is opened.
    """
    if threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, _stop_on_signal)


def _versions() -> str:
    """What's running: basic-bot, the llama.cpp pin, and the profile."""
    try:
        engine = version("basic-bot")
    except PackageNotFoundError:
        engine = "unknown"

    return (
        f"basic-bot {engine}, "
        f"llama.cpp {LLAMA_VERSION} ({LLAMA_COMMIT[:7]}), "
        f"profile {profile_name()}"
    )


def _lock(data_dir: Path, agent: dict) -> TextIO:
    """Lock the agent for this process, or refuse if it's already running.

    The lock is released when the file is closed or the process ends,
    however it ends.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    handle = open(data_dir / f"{agent['id']}.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SessionError(
            f"{agent['name']} is already running, in another window or terminal."
        ) from None
    return handle


class Session:
    """A running agent. Create with Session.open()."""

    def __init__(
        self, runtime, agent_config: dict, data_dir: Path, log_path: Path,
        agent_lock: TextIO,
    ):
        self._runtime = runtime
        self._agent_lock = agent_lock
        self._router = runtime.chat_provider
        self.agent_config = agent_config
        self.data_dir = data_dir
        self.log_path = log_path
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._turn = False
        self.events = Events()

        # The user's choices. None means "this model's default."
        self._model_id: str | None = None
        self._thinking: bool | None = None
        self._effort: str | None = None

    # --- Opening and closing ---

    @classmethod
    def open(
        cls, agent_path: str | Path, data_dir: str | Path, *,
        log_to_terminal: bool = False,
        built_in: tuple[str, ...] = (),
        custom_tools: Path | None = None,
    ) -> "Session":
        """Lock the agent, apply config, start logging, and build the runtime.

        agent_path is the agent's folder; data_dir is where its
        database and logs go, created if needed. The agent is locked
        first, so a second session of the same agent is refused before
        it touches anything. Nothing is started
        yet; call start() for that. The agent log always goes to
        logs/agent/{agent-id}.log in data_dir. With log_to_terminal,
        it also goes to the terminal, as it does for the web page.
        built_in names the built-in tool groups, and custom_tools is
        the folder of custom tool groups.
        """
        agent_path = Path(agent_path).resolve()
        data_dir = Path(data_dir).expanduser().resolve()
        try:
            agent = load_agent(agent_path)
        except AgentError as e:
            raise SessionError(str(e)) from e
        agent_id = agent["id"]
        agent_lock = _lock(data_dir, agent)

        # Overrides before anything reads config
        agent_config = _read_config(agent_path)
        config.apply_overrides(agent_config)

        logs_dir = data_dir / "logs"
        log_path = logs_dir / "agent" / f"{agent_id}.log"
        _configure_logging(agent_id, log_path, log_to_terminal)
        set_log_dir(logs_dir / "server")
        set_slot_dir(data_dir / "slots")

        # From here on, closing the window shuts down through close()
        _handle_shutdown_signals()

        try:
            runtime = create_runtime(agent_path, data_dir, built_in, custom_tools)
            versions = _versions()
        except (NoModelsError, ProfileError) as e:
            logger.error("Session could not open: %s", e)
            agent_lock.close()
            raise SessionError(str(e)) from e

        logger.info("Session opened: %s", versions)
        logger.info("Agent data: %s", data_dir)
        return cls(runtime, agent_config, data_dir, log_path, agent_lock)

    def start(self) -> None:
        """Start the default model, then back up the database."""
        with self._busy():
            self._select(self._router.get_default_model())
            self._back_up()
            self._warm()

    def _back_up(self) -> None:
        """Back up the database once it holds a conversation, logging a failure rather than stopping."""
        try:
            if not self._runtime.store.get_messages(DEFAULT_USER, 1):
                return
            back_up(self._runtime.store, self.data_dir, self.agent_id)
        except (OSError, sqlite3.Error) as e:
            logger.error("Could not back up the database: %s", e)

    def close(self) -> None:
        """Stop every server this session started.

        Shutdown begins first, so nothing still running on another
        thread, like a fold in the web front end, can start a server
        after the rest have been stopped.
        """
        begin_shutdown()
        stop_all()
        logger.info("Session closed")
        self._agent_lock.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- Identity ---

    @property
    def agent_id(self) -> str:
        return self._runtime.agent_id

    @property
    def name(self) -> str:
        return self._runtime.dashboard.get("name", self.agent_id)

    # --- Controls ---

    def controls(self) -> Controls:
        """What to show, from the current choices and the model's rules.

        The model, reasoning, and effort settings are shown only when
        there is more than one chat model to choose from.
        """
        models = self._router.get_models()
        model_id = self._model_id or self._router.get_default_model()
        info = models[model_id]

        reasoning_on, effort = info.resolve(self._thinking, self._effort)

        effort_levels = info.effort_levels
        if info.effort_needs_reasoning and not reasoning_on:
            effort_levels = None

        host_models = sorted(
            (m for m in models.values() if m.host == info.host),
            key=lambda m: m.rank,
        )
        return Controls(
            host=info.host,
            hosts=self._router.hosts(),
            model=info,
            models=host_models,
            reasoning_shown=info.reasoning != REASONING_NONE,
            reasoning_locked=info.reasoning == REASONING_ALWAYS,
            reasoning_on=reasoning_on,
            effort_levels=effort_levels,
            effort=effort,
            settings_shown=len(host_models) > 1,
        )

    def select_host(self, host: str) -> None:
        """Switch host, right away, to that host's default model."""
        if host not in self._router.hosts():
            raise SessionError(f"Unknown host '{host}'.")

        with self._busy():
            self._select(self._router.default_for(host))
            self._warm()

    def select_model(self, model_id: str) -> None:
        """Switch model, right away. Settings reset to its defaults."""
        if model_id not in self._router.get_models():
            raise SessionError(f"Unknown model '{model_id}'.")
        with self._busy():
            self._select(model_id)
            self._warm()

    def set_reasoning(self, on: bool) -> None:
        info = self.controls().model
        if info.reasoning == REASONING_ALWAYS:
            raise SessionError(
                f"{info.display_name} always reasons. "
                f"Deep Reasoning can't be turned off."
            )
        if info.reasoning == REASONING_NONE:
            raise SessionError(f"{info.display_name} doesn't use Deep Reasoning.")
        self._thinking = on
        logger.info("Deep Reasoning turned %s", "on" if on else "off")
        self._warm_if_idle()

    def set_effort(self, level: str) -> None:
        controls = self.controls()
        info = controls.model
        if not info.effort_levels:
            raise SessionError(f"{info.display_name} doesn't use effort levels.")
        if controls.effort_levels is None:
            raise SessionError(
                f"Effort applies to {info.display_name} only with "
                f"Deep Reasoning on."
            )
        if level not in info.effort_levels:
            raise SessionError(
                f"Effort for {info.display_name} can be: "
                f"{', '.join(info.effort_levels)}."
            )
        self._effort = level
        logger.info("Effort set to %s", level)
        self._warm_if_idle()

    def _select(self, model_id: str) -> None:
        """Select a model and reset settings. Caller holds the lock."""
        switching = self._model_id is not None and self._model_id != model_id
        self._model_id = model_id
        self._thinking = None
        self._effort = None

        info = self._router.get_models()[model_id]
        logger.info(
            "Selecting %s (%s)%s",
            info.display_name, info.host,
            "; settings reset to its defaults" if switching else "",
        )
        try:
            self._router.select(model_id)
        except ServerError as e:
            logger.error("Could not start %s: %s", info.display_name, e)
            raise SessionError(str(e)) from e

    # --- Conversation ---

    def send(self, message: str) -> Reply:
        """Answer a message and save the turn.

        Returns as soon as both are done. If the conversation is ready
        to fold, the reply's memory_update_due is set, and the front
        end should call update_memory() next.

        If an update is still due from an earlier turn, because a front
        end skipped it or it was interrupted, it runs first, so the
        answer is always given with memory up to date.
        """
        sent_at = _utc_now()

        message = message.strip()
        if not message:
            raise SessionError("Type a message to send.")

        with self._busy(), self._turn_running():
            store = self._runtime.store

            if should_fold(store, DEFAULT_USER):
                logger.info("Memory update still due from an earlier turn; running it first")
                self._fold_if_due()
            self._raise_if_interrupted()

            model_id = self._model_id or self._router.get_default_model()

            try:
                result = chat_with_model(
                    self._runtime, DEFAULT_USER, message,
                    model_id, self._effort, self._thinking,
                    stop=self._stop,
                    narrate=lambda text: self.events.publish("narration", text),
                )
            except TurnInterrupted:
                self._raise_if_interrupted()
                raise
            except ServerError as e:
                raise SessionError(str(e)) from e
            except Exception as e:
                self._raise_if_interrupted()
                if shutting_down():
                    logger.info("Stopped before the reply was finished")
                    raise SessionError(
                        "Your agent was stopped before it could answer."
                    ) from e
                logger.exception("Chat failed")
                raise SessionError(f"The model couldn't answer: {e}") from e

            replied_at = _utc_now()
            self._raise_if_interrupted()

            seq = store.save_turn(
                DEFAULT_USER, message, result["reply"],
                metadata=build_metadata(result),
                user_at=sent_at,
                assistant_at=replied_at,
            )
            logger.info("Saved turn (seq %d–%d)", seq, seq + 1)

            # A fold rewrites the prompt, so warming waits for it
            memory_update_due = bool(should_fold(store, DEFAULT_USER))
            if not memory_update_due:
                self._warm()

            return Reply(
                text=result["reply"],
                seq=seq,
                model_used=result["model_used"],
                display_name=result["display_name"],
                effort=result["effort"],
                thinking=result["thinking"],
                fallback=result["fallback"],
                sent_at=sent_at,
                replied_at=replied_at,
                memory_update_due=memory_update_due,
            )

    def update_memory(self) -> bool:
        """Fold the conversation into memory, if it's due.

        Call it when a reply's memory_update_due is set, and show that
        the agent is updating its memory while it runs. Returns True
        when memory is up to date, including when no update was due,
        and False when the update failed. A failure isn't raised: the
        turn is already saved, and the update runs again before the
        next message is answered.
        """
        with self._busy():
            due = bool(should_fold(self._runtime.store, DEFAULT_USER))
            done = self._fold_if_due()
            if due and done:
                self._warm()
            return done

    def _fold_if_due(self) -> bool:
        """Run a fold if one is due. Caller holds the lock.

        Returns True when memory is up to date afterward, False when a
        due fold failed or was stopped by shutdown.
        """
        store = self._runtime.store
        fold_state = should_fold(store, DEFAULT_USER)
        if not fold_state:
            return True
        try:
            fold_sequential(self._runtime, store, DEFAULT_USER, fold_state)
        except Exception:
            # The turn is saved. The boundary didn't move, so the
            # update runs again before the next message is answered.
            if shutting_down():
                logger.info("Memory update stopped: shutting down")
            else:
                logger.exception("Fold failed — will retry before the next reply")
            return False
        return True

    # --- Warming ---

    def _warm(self) -> None:
        """Ready the cache for the next message, in the background.

        Caller holds the lock. The request is built now, while nothing
        else is using the store, and sent on its own thread, so the
        session is free again at once.
        """
        if shutting_down():
            return
        model_id = self._model_id or self._router.get_default_model()
        try:
            request = warm_request(
                self._runtime, DEFAULT_USER, model_id,
                self._effort, self._thinking,
            )
        except Exception:
            logger.exception("Couldn't prepare to warm the cache")
            return
        threading.Thread(
            target=self._send_warm, args=(request,), name="warm", daemon=True,
        ).start()

    def _warm_if_idle(self) -> None:
        """Warm after a setting changes the prompt, unless work is under way.

        Effort and Deep Reasoning change the start of the prompt for
        some models (Muse's strength, Gemma's thinking switch, Qwen's
        effort), so the next message would reread everything. A turn or
        memory update in progress warms when it finishes, with the new
        setting, so nothing is lost by skipping here.
        """
        if not self._lock.acquire(blocking=False):
            return
        try:
            self._warm()
        finally:
            self._lock.release()

    def _send_warm(self, request: dict) -> None:
        """Send a warming request. A failure costs only the head start."""
        try:
            self._router.warm(**request)
        except Exception as e:
            if not shutting_down():
                logger.info("Warming the cache didn't finish: %s", e)

    def history(self, limit: int | None = None) -> list[dict]:
        """Recent messages, oldest first: role, content, seq, metadata,
        created_at (UTC)."""
        if limit is None:
            limit = config.HISTORY_LIMIT
        limit = min(limit, config.WINDOW_CEILING)
        return get_messages(self._runtime.store, DEFAULT_USER, limit)

    def interrupt(self) -> bool:
        """Stop the turn in progress, so nothing of it is saved.

        A fold is never stopped: a turn interrupted during one stops
        when the fold is done. Returns whether a turn was running.
        """
        if not self._turn:
            return False
        logger.info("Interrupt requested")
        self._stop.set()
        self._router.cancel()
        return True

    def _raise_if_interrupted(self) -> None:
        """Raise SessionInterrupted if the user interrupted this turn."""
        if self._stop.is_set():
            logger.info("Turn interrupted; nothing was saved")
            raise SessionInterrupted(INTERRUPTED)

    @contextmanager
    def _turn_running(self):
        """Mark a turn as running, so interrupt() can stop it."""
        self._stop.clear()
        self._turn = True
        try:
            yield
        finally:
            self._turn = False

    # --- Locking ---

    @contextmanager
    def _busy(self):
        """One operation at a time. A second caller gets SessionBusy."""
        if not self._lock.acquire(blocking=False):
            raise SessionBusy(
                "Still working on the last request. "
                "Try again when it finishes."
            )
        try:
            yield
        finally:
            self._lock.release()
