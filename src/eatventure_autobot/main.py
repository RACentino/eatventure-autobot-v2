"""Entrypoint: logging, hotkeys, signal handling, and the composition root that wires every
module together. Hotkeys match both source repos: Z primes/starts/retries/stops, M toggles
Fast/Normal red-icon matching while stopped, X logs the cursor position, P exits.
"""

import logging
import os
import queue
import signal
import sys
import threading
import time
from contextlib import ExitStack
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from typing import Any

from eatventure_autobot.capture import create_screen_capture
from eatventure_autobot.detection import create_template_matcher
from eatventure_autobot.domain.config import BotConfig
from eatventure_autobot.domain.types import Zone
from eatventure_autobot.input import create_input_controller
from eatventure_autobot.notifier import create_notifier
from eatventure_autobot.notifier.desktop import notify_desktop
from eatventure_autobot.runtime.bot import EatventureBot, _config_fingerprint
from eatventure_autobot.runtime.config_factory import build_default_config
from eatventure_autobot.runtime.game_recovery import GameLauncher
from eatventure_autobot.runtime.progress import ProgressLedger, candidate_identity
from eatventure_autobot.runtime.vision import GameVision

logger = logging.getLogger(__name__)

HOTKEYS = {"z", "x", "m", "p"}

bot_instance: EatventureBot | None = None
should_exit = threading.Event()
toggle_requested = threading.Event()
mode_toggle_requested = threading.Event()
cursor_log_requested = threading.Event()
_loop_wake = threading.Event()
primed_event_count: int | None = None
_log_listener: QueueListener | None = None
_log_handlers: list[logging.Handler] = []
_pressed_keys: set[str] = set()
_pressed_keys_lock = threading.Lock()
# time.monotonic() of the latest key press anywhere on the PC (the hotkey listener is global): the
# keyboard half of the "is a person here" gate that auto-resume waits on.
_last_key_at = 0.0


# --- composition root ---------------------------------------------------------------------


def build_bot(config: BotConfig) -> EatventureBot:
    # One stop event shared by the bot and by every blocking wait underneath it, so a Z-stop
    # interrupts an in-flight sleep/hold immediately. Deliberately NOT the program-exit event.
    stop_event = threading.Event()
    capture = create_screen_capture(
        config.window.title, config.window.width, config.window.height, stop_event
    )
    vision = GameVision(capture, create_template_matcher(config.box.match_threads), config)
    failed = vision.load_templates()
    if failed:
        logger.warning("Templates that failed to load: %s", ", ".join(failed))

    zones = config.forbidden_zones
    static_zones = (*zones.numbered_zones, zones.click_zone)
    input_controller = create_input_controller(
        capture, config.input_timing, static_zones, stop_event
    )
    launcher = GameLauncher(config.game_recovery)
    fingerprint = _config_fingerprint(config)
    identity, revision = candidate_identity(config, fingerprint)
    progress = ProgressLedger(
        config.paths.logs_dir / "progress.json", identity, revision=revision,
        config=fingerprint, loadout=config.measurement.loadout,
        candidate=config.measurement.candidate, detailed=config.measurement.detailed,
        order_mode=config.strategy.order_mode,
    )
    bot = EatventureBot(
        config,
        vision,
        input_controller,
        create_notifier(config.telegram),
        stop_event,
        game_launcher=launcher,
        desktop_notifier=notify_desktop,
        progress=progress,
    )
    if config.measurement.profile:
        from eatventure_autobot.runtime.profiling import profile_session

        profile_session(bot, progress)
    return bot


# --- hotkeys ------------------------------------------------------------------------------


def _key_character(key: Any) -> str | None:
    character = getattr(key, "char", None)
    return str(character).lower() if character is not None else None


def on_press(key: Any) -> None:
    global _last_key_at
    _last_key_at = time.monotonic()
    character = _key_character(key)
    if character not in HOTKEYS:
        return
    with _pressed_keys_lock:
        if character in _pressed_keys:
            return
        _pressed_keys.add(character)
    if character == "z":
        if bot_instance is not None and (
            bot_instance.running or bot_instance.recovering or bot_instance.starting
        ):
            bot_instance.request_stop(manual=True)
        toggle_requested.set()
    elif character == "x":
        cursor_log_requested.set()
    elif character == "m":
        mode_toggle_requested.set()
    elif character == "p":
        _request_exit()
        return
    _loop_wake.set()


def on_release(key: Any) -> None:
    character = _key_character(key)
    if character is not None:
        with _pressed_keys_lock:
            _pressed_keys.discard(character)


def _log_cursor() -> None:
    if bot_instance is None:
        return
    position = bot_instance.cursor_position_in_window()
    if position is None:
        logger.info("[X] Target window is unavailable")
        return
    logger.info("[X] Window position: (%s, %s)", position[0], position[1])


def _toggle_red_icon_mode() -> None:
    if bot_instance is None:
        return
    if bot_instance.running:
        logger.warning("Red-icon mode can only be changed while stopped")
        return
    logger.info("Red-icon mode: %s", bot_instance.toggle_red_icon_mode())


# --- priming and start/stop ----------------------------------------------------------------


def _select_event_count(config: BotConfig) -> int | None:
    """Asks how many in-game events are active, which selects the forbidden zone protecting the
    event banner. Runs the blocking input() on a worker so P/Ctrl-C still exit promptly."""
    options = dict(sorted(config.forbidden_zones.event_zone_options.items()))
    if not options:
        logger.error("Cannot prime without configured event zones")
        return None

    selection: queue.SimpleQueue[int | None] = queue.SimpleQueue()

    def read_selection() -> None:
        print("\nSelect the number of active Eatventure events:")
        for count, zone in options.items():
            print(f"  {count}: protect x={zone.x_min}-{zone.x_max}, y={zone.y_min}-{zone.y_max}")
        while not should_exit.is_set():
            try:
                raw = input("Selection: ").strip()
            except EOFError:
                selection.put(None)
                _loop_wake.set()
                return
            try:
                count = int(raw)
            except ValueError:
                count = 0
            if count in options:
                selection.put(count)
                _loop_wake.set()
                return
            print(f"Enter one of: {', '.join(map(str, options))}.")

    threading.Thread(target=read_selection, name="event_selection", daemon=True).start()
    while True:
        _loop_wake.clear()
        if should_exit.is_set():
            return None
        try:
            return selection.get_nowait()
        except queue.Empty:
            _loop_wake.wait()


def _toggle_bot(config: BotConfig) -> None:
    global primed_event_count
    if bot_instance is None or should_exit.is_set():
        return
    if bot_instance.running or bot_instance.manual_stop_pending:
        bot_instance.stop(manual=True)
        bot_instance.acknowledge_manual_stop()
        # v1's exact (asymmetric) behavior: priming is cleared only on this manual-stop path.
        # An internal auto-stop (watchdog escalation, foreground loss, an unhandled exception)
        # leaves the prior event-zone selection primed, so the next Z press restarts instantly
        # without re-prompting — including v1's own unclosed race where on_press("z")'s
        # request_stop() and toggle_requested.set() are two separate statements, so step() can
        # self-stop in the gap before this function ever runs for that press.
        primed_event_count = None
        logger.info("Bot stopped; press Z to prime the next run")
        return

    if primed_event_count is None:
        count = _select_event_count(config)
        toggle_requested.clear()
        if count is None:
            logger.warning("Bot priming cancelled")
            return
        zone: Zone = config.forbidden_zones.event_zone_options[count]
        bot_instance.set_event_forbidden_zone(zone)
        primed_event_count = count
        logger.info(
            "Bot primed for %s event(s). Focus '%s' and press Z again to start.",
            count, config.window.title,
        )
        return

    if bot_instance.start():
        logger.info("Bot started")
    else:
        logger.warning(
            "Start failed; selection stays primed. Focus '%s' and press Z to retry",
            config.window.title,
        )


# --- logging -------------------------------------------------------------------------------


def setup_logging(config: BotConfig) -> None:
    global _log_listener, _log_handlers
    level = logging.DEBUG if config.window.debug else logging.INFO
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    outputs: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    file_error: OSError | None = None
    try:
        logs_dir = Path(config.paths.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        outputs.append(
            RotatingFileHandler(
                logs_dir / "bot.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
            )
        )
    except OSError as exc:
        file_error = exc
        outputs = [logging.StreamHandler(sys.stderr)]
    for handler in outputs:
        handler.setLevel(level)
        handler.setFormatter(formatter)

    records: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
    root = logging.getLogger()
    root.handlers[:] = [QueueHandler(records)]
    root.setLevel(level)
    logging.raiseExceptions = False
    _log_handlers = outputs
    _log_listener = QueueListener(records, *outputs, respect_handler_level=True)
    _log_listener.start()
    if file_error is not None:
        logger.warning("Log file unavailable. Using console only (%s)", file_error)


def shutdown_logging() -> bool:
    global _log_listener, _log_handlers
    logging.getLogger().handlers.clear()
    listener, handlers = _log_listener, _log_handlers
    _log_listener, _log_handlers = None, []
    if listener is None and not handlers:
        return True

    def drain() -> None:
        if listener is not None:
            listener.stop()
        for handler in handlers:
            handler.close()
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                stream.flush()

    worker = threading.Thread(target=drain, name="log_shutdown", daemon=True)
    worker.start()
    worker.join(timeout=1)
    return not worker.is_alive()


# --- run loop ------------------------------------------------------------------------------


def _run(config: BotConfig) -> None:
    while True:
        # Clear before reading the request flags so a concurrent hotkey cannot be lost.
        _loop_wake.clear()
        if should_exit.is_set():
            return
        active_delay = config.flow_timing.event_loop_interval
        delay: float | None = active_delay
        if toggle_requested.is_set():
            toggle_requested.clear()
            _toggle_bot(config)
        elif mode_toggle_requested.is_set():
            mode_toggle_requested.clear()
            _toggle_red_icon_mode()
        elif cursor_log_requested.is_set():
            cursor_log_requested.clear()
            _log_cursor()
        elif bot_instance is not None and bot_instance.running:
            if bot_instance.step():
                if active_delay == 0:
                    continue
            else:
                delay = active_delay or 0.001
        elif bot_instance is not None:
            bot_instance.poll_resume(lambda: _last_key_at)
            if not bot_instance.running:
                delay = bot_instance.resume_poll_delay
        else:
            delay = None
        if not should_exit.is_set():
            _loop_wake.wait(delay)


def _request_exit(_signum: int = 0, _frame: Any = None) -> None:
    if bot_instance is not None:
        bot_instance.request_stop(manual=True)
    should_exit.set()
    _loop_wake.set()


def _close_bot() -> None:
    global bot_instance
    bot, bot_instance = bot_instance, None
    if bot is not None:
        bot.close()


def _run_application(config: BotConfig) -> None:
    global bot_instance
    for event in (should_exit, toggle_requested, mode_toggle_requested, cursor_log_requested):
        event.clear()
    with _pressed_keys_lock:
        _pressed_keys.clear()
    with ExitStack() as cleanup:
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            cleanup.callback(signal.signal, signal_number, signal.getsignal(signal_number))
            signal.signal(signal_number, _request_exit)
        try:
            from pynput import keyboard
        except Exception as exc:
            raise RuntimeError(f"Cannot initialize keyboard listener: {exc}") from exc

        bot_instance = build_bot(config)
        cleanup.callback(_close_bot)
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener_failed = threading.Event()

        def watch_keyboard() -> None:
            try:
                # pynput can exit before publishing its callback result. Wait for the thread
                # first, then read any exception already queued by the backend.
                threading.Thread.join(listener)
                listener.join(timeout=0)
            except Exception:
                logger.exception("Keyboard listener failed")
            else:
                if should_exit.is_set():
                    return
            listener_failed.set()
            _request_exit()

        monitor = threading.Thread(target=watch_keyboard, name="hotkey_monitor", daemon=True)
        try:
            listener.start()
            monitor.start()
            logger.info("Z: prime/start/stop | M: Fast/Normal (stopped) | X: cursor | P: exit")
            _run(config)
        finally:
            should_exit.set()
            listener.stop()
            if monitor.ident is not None:
                monitor.join(timeout=1)
        if listener_failed.is_set():
            raise RuntimeError("Keyboard listener stopped unexpectedly")


def main() -> int:
    config = build_default_config(Path(__file__).resolve().parent.parent.parent)
    status = 1
    try:
        setup_logging(config)
        logger.info("Eatventure Autobot target %s (%sx%s)", config.window.title,
                    config.window.width, config.window.height)
        _run_application(config)
        status = 0
    except KeyboardInterrupt:
        status = 0
    except Exception:
        logger.exception("Fatal error")
    finally:
        if not shutdown_logging():
            # Interpreter finalizers would take the same blocked stream/handler lock again.
            os._exit(status)
    return status


if __name__ == "__main__":
    sys.exit(main())
