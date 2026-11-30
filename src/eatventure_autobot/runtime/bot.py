"""Bot lifecycle, handler dispatch, and shared runtime guards."""

import dataclasses
import hashlib
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack

import numpy as np

from eatventure_autobot.domain.config import BotConfig
from eatventure_autobot.domain.errors import CaptureError, ObservationError, WindowNotAvailableError
from eatventure_autobot.domain.protocols import InputController, Notifier
from eatventure_autobot.domain.state import (
    X_LOCKED_STATES,
    PauseReason,
    State,
    StationPanel,
)
from eatventure_autobot.domain.types import BoundingBox, Point, Zone
from eatventure_autobot.resilience.repair import repair_attempt, time_left, window_change_allowed
from eatventure_autobot.resilience.watchdog import StallWatchdog
from eatventure_autobot.runtime._handlers import _HandlersMixin
from eatventure_autobot.runtime._recovery import _RecoveryMixin
from eatventure_autobot.runtime._resume import _ResumeMixin, _ResumeWatch
from eatventure_autobot.runtime._telemetry import (  # noqa: F401  (re-exported: tests import them)
    _format_near_misses,
    _nl_routes,
    _popup_summary,
    _TelemetryMixin,
    _top_close_position,
)
from eatventure_autobot.runtime.game_recovery import GameLauncher
from eatventure_autobot.runtime.progress import ProgressLedger
from eatventure_autobot.runtime.vision import GameVision, StationPanelRead
from eatventure_autobot.state.context import FlowContext

logger = logging.getLogger(__name__)
# The calibrated panel touch area extends beyond its visible/template bounds.
_IDLE_PANEL_PADDING_PX = 30


# Names the state flow in effect. Bump it when the flow changes without a config change: the
# fingerprint below hashes config only, so metrics lines from before and after would otherwise
# carry the same cfg= id and could not be told apart.
FLOW_REVISION = (
    "confirmed-transitions; device-latched-resume; bounded-hold; first-last-reverse-v1; "
    "neutral-idle-v1; two-frame-targets-v1; "
    "visual-manual-reconstruction-v1; rightmost-column-last-v2; protected-station-reframe-v1; "
    "footer-only-find-v1; candidate-no-drag-handoff-v1; "
    "scroll-pause-observation-v1; known-lock-stats-v1; narrow-terminal-row-v1; "
    "edge-gated-station-matching-v1; bounded-renovation-verification-v1; "
    "consistent-last-two-views-v1; economy-footer-preemption-v1; "
    "open-upgrade-handoff-v1; repeat-hold-observation-v1; shared-renovation-frame-v1; "
    "step-local-asset-frame-v1; bounded-panel-preprocessing-v1; "
    "last-column-v3; tracked-last-reframe-v1; active-last-retry-v1; direct-economy-and-open-v2; "
    "bounded-station-retry-v1; hold-opportunities-and-frame-reuse-v1; vertical-endpoints-v1; "
    "station-panel-recheck-v1; two-empty-target-views-v1; single-station-endpoints-v1; "
    "crash-only-launch-v1; active-localization-v2; vision-fast-paths-v1; "
    "verified-station-controls-and-crates-v1; displaced-watch-v1; confirmed-city-orders-v1; "
    "unattended-outcome-recovery-v1"
)


def _config_fingerprint(config: BotConfig) -> str:
    """Short stable id of the tuning in effect, so a metrics line says which config produced it.
    paths and telegram are left out: one is machine-specific, the other holds a secret."""
    tuning = {
        field.name: getattr(config, field.name)
        for field in dataclasses.fields(config)
        if field.name not in ("paths", "telegram")
    }
    tuning["flow_revision"] = FLOW_REVISION
    return hashlib.sha1(repr(tuning).encode(), usedforsecurity=False).hexdigest()[:8]


class EatventureBot(_TelemetryMixin, _RecoveryMixin, _ResumeMixin, _HandlersMixin):
    def __init__(
        self,
        config: BotConfig,
        vision: GameVision,
        input_controller: InputController,
        notifier: Notifier,
        stop_event: threading.Event | None = None,
        game_launcher: GameLauncher | None = None,
        desktop_notifier: Callable[[str, str], None] | None = None,
        progress: ProgressLedger | None = None,
    ) -> None:
        self._config = config
        self._progress = progress
        self.pause_reason: PauseReason | None = PauseReason.MANUAL
        self.starting = False
        self._release_pending = False
        self._manual_stop_requested = threading.Event()
        self._device_check_at = 0.0
        self._phone_game_foreground: bool | None = None
        self._strategy_target_frame: np.ndarray | None = None
        self._measured_station_names: list[np.ndarray] = []
        self._vision = vision
        self._input = input_controller
        self._notifier = notifier
        # (title, body) popup shown when the bot stops itself; None = off (tests, other platforms).
        self._desktop_notifier = desktop_notifier
        self._level_active_before_stop = 0.0
        self._started_at = 0.0  # monotonic start() time of this run, for the self-stop line
        # Armed (not None) only while the bot is stopped after an environment self-stop and nobody
        # has restarted it since; see poll_resume.
        self._resume: _ResumeWatch | None = None
        self._stop_requested = stop_event or threading.Event()
        self._running = threading.Event()
        self._step_lock = threading.RLock()

        self.state = State.FIND_RED_ICONS
        self.context = FlowContext()
        if progress is not None:
            self.context.total_levels_completed = int(progress.record["completions"])
        self._watchdog = StallWatchdog(config=config.flow_timing)
        # ponytail: cumulative since process start, no rolling window; subtract consecutive
        # metrics lines for a per-period rate. Upgrade path: a windowed deque if that gets tedious.
        self._config_fingerprint = _config_fingerprint(config)
        self._state_seconds: dict[State, float] = dict.fromkeys(State, 0.0)
        # Handler calls per state (a self-loop counts every pass): a state's seconds divided by it
        # is the cost per entry, and the OPEN_BOXES count gives the crate-scan cadence.
        self._state_calls: dict[State, int] = dict.fromkeys(State, 0)
        # When the last OPEN_BOXES scan was captured (None after a start), for the box_gap_ms tally.
        self._last_box_scan_at: float | None = None
        # The state whose handler ran last step; self.state is already the NEXT one by the time the
        # popup pre-check runs, which is why the "Closed popup" line carries it as after=.
        self._last_handled_state: State | None = None
        self._last_metrics_at = 0.0
        # Where the last few boxes were clicked and how sure the match was, logged when the
        # dead-loop guard trips so a UI-fixed stuck target (same coordinates every pass) and a
        # weak-match false positive (low confidence) are both visible in bot.log.
        self._recent_box_clicks: deque[tuple[int, int, float]] = deque(maxlen=8)
        # Stall alert (see _maybe_alert_stall): when the idle streak began, and whether the next
        # OPEN_BOXES scan should log what box detection actually saw.
        self._idle_started_at = 0.0
        self._stall_probe_pending = False
        self._early_probe_pending = False
        self._launcher = game_launcher
        self._package_probed = False
        # Red-X rule (see _dismiss_popup): where the last X was tapped and how many times in a row,
        # when the rule may act again after standing down, when the post-level lock ends, and the
        # time the pre-check has cost (capture + match), reported in the metrics line.
        self._close_last_pos: Point | None = None
        self._close_streak = 0
        self._close_suppressed_until = 0.0
        self._close_level_lock_until = 0.0
        self._close_check_seconds = 0.0
        self._asset_frame: np.ndarray | None = None
        self._asset_frame_at: float | None = None
        self._clock: Callable[[], float] = time.monotonic
        self._handlers: dict[State, Callable[[], State]] = {
            State.FIND_RED_ICONS: self._handle_find_red_icons,
            State.CLICK_RED_ICON: self._handle_click_red_icon,
            State.CHECK_UNLOCK: self._handle_check_unlock,
            State.SEARCH_UPGRADE_STATION: self._handle_search_upgrade_station,
            State.HOLD_UPGRADE_STATION: self._handle_hold_upgrade_station,
            State.UPGRADE_STATS: self._handle_upgrade_stats,
            State.OPEN_BOXES: self._handle_open_boxes,
            State.SCROLL: self._handle_scroll,
            State.CHECK_NEW_LEVEL: self._handle_check_new_level,
            State.TRANSITION_LEVEL: self._handle_transition_level,
            State.WAIT_FOR_UNLOCK: self._handle_wait_for_unlock,
            State.CONFIRM_RESTAURANT: self._handle_confirm_restaurant,
        }
        install_guard = getattr(input_controller, "set_device_guard", None)
        self._input_guarded = callable(install_guard)
        if callable(install_guard):
            install_guard(self._input_device_ready)
        missing = set(State) - self._handlers.keys()
        if missing:
            raise ValueError(f"Missing state handlers: {sorted(s.name for s in missing)}")

    # --- lifecycle ------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._running.is_set()

    @property
    def recovering(self) -> bool:
        return self._resume is not None

    @property
    def manual_stop_pending(self) -> bool:
        return self._manual_stop_requested.is_set()

    def acknowledge_manual_stop(self) -> None:
        self._manual_stop_requested.clear()

    def _restart_mirror(self, cancelled: threading.Event) -> bool:
        if self._launcher is None:
            return False
        window = self._config.window
        if not self._launcher.restart_mirror(window.title, window.width, window.height, cancelled):
            return False
        if cancelled.is_set() or time_left() <= 0:
            return False
        if self._launcher.mirror_pid is not None:
            self._vision.bind_mirror(self._launcher.mirror_pid)
        return True

    def _bind_existing_mirror(self) -> bool:
        if self._launcher is None:
            return False
        process_id = self._launcher.bind_existing_mirror(self._vision.mirror_windows())
        if process_id is None or self._manual_stop_requested.is_set():
            return False
        self._vision.bind_mirror(process_id)
        return True

    def _prepare_mirror(self, *, report: bool) -> bool:
        launcher = self._launcher
        if launcher is None:
            return True
        if not report:
            return launcher.mirror_bound()
        missing_window = not self._bind_existing_mirror() and launcher.mirror_pid is not None
        if launcher.mirror_bound() and not missing_window:
            return True
        recovery = self._config.game_recovery
        if recovery.command_timeout <= 0 or recovery.recovery_poll_seconds <= 0:
            logger.error("scrcpy startup needs a positive timeout and polling interval")
            return False
        if not self._restart_mirror(self._manual_stop_requested):
            return False
        attempts = math.ceil(recovery.command_timeout / recovery.recovery_poll_seconds)
        for _ in range(attempts):
            if (self._stop_requested.is_set() or not launcher.connected()
                    or not window_change_allowed() or self._stop_requested.is_set()):
                return False
            try:
                self._vision.ensure_target_ready(force=True)
                return True
            except WindowNotAvailableError:
                delay = time_left(recovery.recovery_poll_seconds)
                if delay <= 0 or not self._sleep(delay):
                    return False
        logger.error("Timed out waiting for the selected-device scrcpy window")
        return False

    def _prepare_start(self, *, report: bool) -> bool:
        if self._launcher is not None:
            available = self._launcher.select_device() if report else self._launcher.connected()
            if available is not True:
                if available is False:
                    self._disconnect()
                return False
        missing = self._vision.validate_required_templates()
        if missing:
            logger.error("Cannot start, missing required templates: %s", ", ".join(missing))
            return False
        if self._manual_stop_requested.is_set():
            return False
        try:
            if not self._prepare_mirror(report=report):
                if report and self._config.resume.enabled:
                    self._arm_resume("selected-device mirror unavailable")
                self._stop_requested.set()
                return False
            if self._manual_stop_requested.is_set() or time_left() <= 0:
                return False
            if not report and not self._vision.environment_ready():
                return False
            self._vision.ensure_target_ready(force=True)
        except CaptureError as exc:
            logger.error("Cannot start bot: %s", exc)
            if report:
                self._report_self_stop(f"cannot start: {exc}")
                if self._config.resume.enabled:
                    self._arm_resume(str(exc))
            self._stop_requested.set()
            return False
        if self._launcher is not None and not self._launcher.mirror_bound():
            logger.error("Selected-device scrcpy binding was lost before startup")
            self._stop_requested.set()
            return False
        if not self._input.is_target_foreground():
            logger.error("Cannot start: '%s' is not foreground", self._config.window.title)
            if report:
                self._report_self_stop("cannot start: target window is not foreground")
                if self._config.resume.enabled:
                    self._arm_resume("target window is not foreground", takeover=True)
            self._stop_requested.set()
            return False
        if self._launcher is not None and not self._package_probed:
            self._package_probed = True  # package discovery is once per process
            self._launcher.detect_package()
        return True

    def start(self, *, report: bool = True) -> bool:
        """report=False is for the auto-resume retries, which must not alert on every failed try."""
        with self._step_lock, repair_attempt(
            self._clock, self._config.game_recovery.command_timeout, self._manual_stop_requested,
        ):
            if self._manual_stop_requested.is_set():
                return False
            if self.running:
                return True
            if not report and (self._manual_stop_requested.is_set() or self.pause_reason in (
                PauseReason.MANUAL, PauseReason.DISCONNECTED, PauseReason.ERROR
            )):
                return False
            self.starting = True
            try:
                self._stop_requested.clear()
                if self._release_pending and not self._release_input():
                    if report and self._config.resume.enabled:
                        self._arm_resume("mouse release unconfirmed")
                    return False
                if not self._prepare_start(report=report):
                    return False
                if self._manual_stop_requested.is_set() or self._stop_requested.is_set():
                    return False
                if time_left() <= 0:
                    if report and self._config.resume.enabled:
                        self._arm_resume("device startup deadline expired")
                    return False
                self._device_check_at = 0.0  # Verify the selected app before the first input.
                self._running.set()
            finally:
                self.starting = False
            survey = self.context.survey
            if report and not (self._timed_order() and survey.registered):
                self.context.reset_station_strategy()
            else:
                self.context.invalidate_viewport()
                self.context.strategy_seek = True
                self.context.strategy_pan_after_miss = False
            if survey.paused_seconds is not None:
                survey.deadline = self._clock() + survey.paused_seconds
                survey.paused_seconds = None
            self.pause_reason = None
            if report or self.context.station_progress_at == 0.0:
                self.context.station_progress_at = self._clock()
            self.context.strategy_scrolls = self.context.strategy_stationary_count = 0
            if self._progress is not None:
                self._progress.checkpoint("active")
            self._resume = None  # running again, by a person or by poll_resume
            self._watchdog.reset()
            self._last_box_scan_at = None  # a gap that spans a stop is not a scan cadence
            self._started_at = self._last_metrics_at = time.monotonic()
            self.context.state_attempt = 1
            if self.context.current_level_start_time is None:
                self.context.current_level_start_time = time.monotonic()
            self._notifier.notify_bot_started()
            return True

    def request_stop(self, *, manual: bool = False) -> None:
        if manual:
            self._manual_stop_requested.set()
            self.pause_reason = PauseReason.MANUAL
            self._resume = None
        self._stop_requested.set()

    def stop(self, *, manual: bool = False) -> None:
        self.request_stop(manual=manual or self._manual_stop_requested.is_set())
        with self._step_lock:
            was_running = self.running
            self._running.clear()
            survey = self.context.survey
            if survey.deadline is not None:
                survey.paused_seconds = max(0., survey.deadline - self._clock())
                survey.deadline = None
            if was_running and not self._config.measurement.detailed:
                self._level_active_before_stop = self._active_level_elapsed(time.monotonic())
            self._release_input()
            self.state = State.FIND_RED_ICONS
            self.context.reset_run()
            self.context.invalidate_viewport()
            self.context.transition_pending = False
            if self._progress is not None:
                reason = self.pause_reason or PauseReason.ERROR
                self._progress.checkpoint(reason.value)
                self._progress.cancel_transition()
            self._watchdog.reset()
            if (was_running and self._config.measurement.detailed
                    and self._config.flow_timing.metrics_log_interval > 0):
                self._log_metrics()
        # v1 only sends "Bot Stopped" from the manual Z-toggle stop path; an internal auto-stop
        # (stop-requested race, lost foreground, an unhandled handler exception, or close()'s
        # own cleanup call) never notifies there, so it doesn't here either.
        if was_running and manual:
            self._notifier.notify_bot_stopped()

    def close(self) -> None:
        with ExitStack() as cleanup:
            if self._launcher is not None:
                cleanup.callback(self._launcher.close)
            cleanup.callback(self._vision.close)
            cleanup.callback(self._notifier.close)
            if self._progress is not None:
                cleanup.callback(self._progress.close)
            self.stop()

    def set_event_forbidden_zone(self, zone: Zone) -> None:
        self._input.set_event_forbidden_zone(zone)

    def toggle_red_icon_mode(self) -> str:
        return self._vision.toggle_red_icon_mode()

    def cursor_position_in_window(self) -> Point | None:
        return self._vision.cursor_position_in_window(self._input)

    # --- step loop ------------------------------------------------------------------------

    def step(self) -> bool:
        if not self._step_lock.acquire(blocking=False):
            logger.warning("Ignoring reentrant bot step")
            return False
        try:
            if not self.running:
                return False
            if self._stop_requested.is_set():
                self.stop()
                return False
            if self._progress is not None:
                self._progress.retry_pending()
            if not self._device_available():
                return False
            self._vision.ensure_target_ready()
            if not self._input.is_target_foreground():
                logger.error("Target lost foreground; stopping bot")
                self._report_self_stop("target lost foreground")
                self.pause_reason = PauseReason.RECOVERY
                self.stop()
                self._arm_resume("target lost foreground", takeover=True)
                return False

            waiting, observed = self._observe_stall()
            if self._stop_requested.is_set():
                self.stop()
                return False
            if waiting:
                return True
            popup_handled, observed = self._dismiss_popup(observed)
            if self._stop_requested.is_set():
                self.stop()
                return False
            if popup_handled:
                self._station_tap = None
                return True

            if self._expire_first() and self.state in (
                State.CLICK_RED_ICON, State.CHECK_UNLOCK,
                State.SEARCH_UPGRADE_STATION, State.HOLD_UPGRADE_STATION,
            ):
                self.state = State.FIND_RED_ICONS
            return self._run_state_handler(observed)
        except ObservationError as exc:
            if not self._stop_requested.is_set() and self._retry_station_localization(exc):
                return True
            if self.running:
                self.stop()
            return False
        except CaptureError as exc:
            logger.error("Stopping bot: %s", exc)
            self._report_self_stop(str(exc))
            if (not self._manual_stop_requested.is_set()
                    and self.pause_reason != PauseReason.DISCONNECTED):
                self.pause_reason = PauseReason.RECOVERY
            self.stop()
            self._arm_resume(str(exc))
            return False
        except Exception:
            logger.exception("Stopping bot after an unexpected handler failure")
            self._report_self_stop("unexpected handler failure")
            self.pause_reason = PauseReason.ERROR
            self.stop()
            return False
        finally:
            self._step_lock.release()

    def _retry_station_localization(self, error: ObservationError) -> bool:
        if not self._release_input():
            self.pause_reason = PauseReason.RECOVERY
            self.stop()
            self._arm_resume("mouse release unconfirmed")
            return False
        self.context.strategy_unknown_panels = 0
        self.state = self._retry_station_pass(str(error))
        self.context.strategy_pan_after_miss = not self.context.strategy_watching
        self._strategy_target_frame = None
        self._station_landing = None
        self.context.state_attempt = 1
        return (self._sleep(self._config.strategy.target_observation_interval)
                and self.running and not self._stop_requested.is_set())

    def _run_state_handler(self, observed: np.ndarray | None = None) -> bool:
        previous_state = self.state
        started = time.monotonic() if self._config.measurement.detailed else None
        self._asset_frame = observed if self._config.strategy.enabled else None
        try:
            next_state = self._handlers[previous_state]()
        finally:
            self._asset_frame = None
            self._asset_frame_at = None
        if started is not None:
            self._state_seconds[previous_state] += time.monotonic() - started
            self._state_calls[previous_state] += 1
        self._last_handled_state = previous_state
        if next_state not in (State.CHECK_UNLOCK, State.SEARCH_UPGRADE_STATION,
                              State.HOLD_UPGRADE_STATION):
            self._station_tap = None
        if previous_state in X_LOCKED_STATES:
            # Avoid dismissing a restaurant dialog that still owns the next UI action.
            self._close_level_lock_until = max(
                self._close_level_lock_until,
                self._clock() + self._config.close_button.new_level_lock_seconds,
            )
        if not isinstance(next_state, State):
            raise RuntimeError(f"{previous_state.name} handler returned {next_state!r}")
        if not self.running:
            return False
        if next_state != previous_state:
            logger.debug("State %s -> %s", previous_state.name, next_state.name)
        self.context.state_attempt = (
            self.context.state_attempt + 1 if next_state == previous_state else 1
        )
        self.state = next_state
        self._apply_watchdog(next_state)
        if self._config.measurement.detailed:
            self._maybe_log_metrics()
            if self._progress is not None:
                self._progress.checkpoint()
        return True

    # --- shared helpers -------------------------------------------------------------------

    def _disconnect(self) -> None:
        if self._manual_stop_requested.is_set():
            return
        if self.pause_reason == PauseReason.DISCONNECTED and not self.running:
            return
        armed = self.running or self.recovering
        self.pause_reason = PauseReason.DISCONNECTED
        self._phone_game_foreground = None
        self.stop()
        if armed and self._launcher is not None and self._config.resume.enabled:
            if self._resume is None:
                self._arm_resume("selected device disconnected", disconnected=True)
            logger.warning("Device disconnected; watching for the selected phone")
        else:
            self._resume = None
            logger.warning("Device disconnected; manual start required")

    def _input_device_ready(self) -> bool:
        """A cached observation may drive a scan but never authorize desktop input."""
        if self._stop_requested.is_set() or self._manual_stop_requested.is_set():
            return False
        launcher = self._launcher
        if launcher is None:
            return True
        with repair_attempt(self._clock, self._config.game_recovery.command_timeout,
                            self._manual_stop_requested):
            ready = (launcher.connected() is True and launcher.game_foreground() is True
                     and launcher.mirror_bound() and time_left() > 0)
        if self._stop_requested.is_set() or self._manual_stop_requested.is_set():
            return False
        if not ready:
            # Unwind the input lock and release any held gesture before step handles recovery.
            raise CaptureError("Selected device, game or mirror changed before input")
        return True

    def _device_available(self, *, force: bool = False) -> bool:
        if self._launcher is None:
            return True
        with repair_attempt(self._clock, self._config.game_recovery.command_timeout,
                            self._manual_stop_requested):
            return self._observe_device(self._launcher, force=force)

    def _observe_device(self, launcher: GameLauncher, *, force: bool) -> bool:
        now = self._clock()
        if self._input_guarded and not force and now < self._device_check_at:
            return (self.pause_reason != PauseReason.DISCONNECTED
                    and self._phone_game_foreground is True)
        self._device_check_at = now + 1.0
        returning = self.pause_reason == PauseReason.DISCONNECTED and self._resume is not None
        connected = launcher.reconnect_selected() if returning else launcher.connected()
        if self._manual_stop_requested.is_set():
            if self.running:
                self.stop(manual=True)
            return False
        if time_left() <= 0:
            connected = None
        if connected is False:
            self._disconnect()
            return False
        self._phone_game_foreground = (
            launcher.game_foreground()
            if connected and launcher.package is not None else None
        )
        if self.running and self._manual_stop_requested.is_set():
            self.stop(manual=True)
            return False
        if self._manual_stop_requested.is_set():
            return False
        if time_left() <= 0:
            connected, self._phone_game_foreground = None, None
        if returning and connected and self._resume is not None:
            self.pause_reason = PauseReason.RECOVERY
            self._resume.activity_at = self._clock()
            self._resume.cursor = None
            if self._progress is not None:
                self._progress.checkpoint("recovery")
        if connected and self._phone_game_foreground is True:
            if not self.running or launcher.mirror_bound():
                return True
            reason = "selected-device mirror binding unavailable"
        elif self._phone_game_foreground is False:
            reason = "selected game left Android foreground"
        else:
            reason = "Android device or foreground observation unavailable"
        if self.running:
            self.pause_reason = PauseReason.RECOVERY
            self.stop()
            takeover = self._phone_game_foreground is False and (
                not self._config.game_recovery.enabled or not launcher.game_exited()
            )
            self._arm_resume(reason, takeover=takeover)
            return False
        # The stopped scheduler may discover a package or observe a background game.
        return connected is True

    def _sleep(self, duration: float) -> bool:
        if duration <= 0:
            return not self._stop_requested.is_set()
        return not self._stop_requested.wait(duration)

    def _click_idle(
        self, exclude: BoundingBox | None = None, *, alternate: bool = False,
        observed: tuple[np.ndarray, StationPanelRead] | None = None,
    ) -> bool:
        if self._stop_requested.is_set():
            return False
        targets = self._config.click_targets
        anchor = self.context.strategy_anchor
        if self._config.strategy.enabled:
            if not self._input.is_target_foreground():
                return False
            if observed is not None:
                exclude = observed[1].bounds
            if exclude is None:
                return True
            padding = _IDLE_PANEL_PADDING_PX
            blocked = BoundingBox(exclude.x_min - padding, exclude.y_min - padding,
                                  exclude.x_max + padding, exclude.y_max + padding)
            occupied = tuple(self.context.maxed_positions) + (() if anchor is None else (anchor,))
            frame = self._vision.capture() if observed is None else observed[0]
            point = (None if alternate
                     else self._vision.empty_world_point(frame, blocked, occupied))
            if point is None or not self._is_clickable(point):
                read = self._vision.read_station_panel(frame) if observed is None else observed[1]
                panel = read.bounds
                if panel is None or read.state == StationPanel.UNKNOWN:
                    return False
                x, y = targets.scroll_start_pos
                positions: tuple[Point, ...] = (
                    (x, y), (panel.x_max + padding + 1, y),
                    (panel.x_min - padding - 1, y),
                )
                for candidate in positions:
                    x, y = candidate
                    if (not (0 <= x < self._config.window.width
                             and 0 <= y < self._config.window.height)
                            or not self._is_clickable(candidate)
                            or (panel.x_min - padding <= x <= panel.x_max + padding
                                and panel.y_min - padding <= y <= panel.y_max + padding)):
                        continue
                    return self._input.click(*candidate)
                return False
            return self._is_clickable(point) and self._input.click(*point)
        positions = (targets.idle_click_pos, targets.scroll_start_pos)
        for position in positions:
            if exclude is not None and (
                exclude.x_min - _IDLE_PANEL_PADDING_PX <= position[0]
                <= exclude.x_max + _IDLE_PANEL_PADDING_PX
                and exclude.y_min - _IDLE_PANEL_PADDING_PX <= position[1]
                <= exclude.y_max + _IDLE_PANEL_PADDING_PX
            ):
                continue
            return self._input.click(*position)
        return False

    def _scrcpy_recovery(self, delay: float) -> bool:
        if not self._config.scrcpy_recovery.enabled:
            return False
        return self._sleep(delay)

    def _is_clickable(self, point: Point) -> bool:
        return not self._input.is_in_forbidden_zone(*point)
