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
    DetourRole,
    PauseReason,
    State,
    StationPanel,
)
from eatventure_autobot.domain.types import BoundingBox, Point, Zone
from eatventure_autobot.resilience.watchdog import StallWatchdog
from eatventure_autobot.runtime._handlers import _HandlersMixin, _StationSearchReset
from eatventure_autobot.runtime._popups import _PopupMixin
from eatventure_autobot.runtime._resume import _ResumeMixin, _ResumeWatch
from eatventure_autobot.runtime._telemetry import _TelemetryMixin
from eatventure_autobot.runtime.device import DeviceLink
from eatventure_autobot.runtime.progress import ProgressLedger
from eatventure_autobot.runtime.vision import GameVision
from eatventure_autobot.state.context import FlowContext

logger = logging.getLogger(__name__)
# The calibrated panel touch area extends beyond its visible/template bounds.
_IDLE_PANEL_PADDING_PX = 30
# Background device check (DeviceConfig.background_device_poll): the old inline cadence, and
# how old its result may be before _device_available runs the adb calls itself again.
_DEVICE_POLL_SECONDS = 1.0
_DEVICE_SNAPSHOT_MAX_AGE = 2.5
# Unexpected handler/resume failures auto-resume until this many arrive with no hold between them.
_CRASH_LIMIT = 3
# Crash recovery: after the launch, Android's focus is re-read this often, for at most
# DeviceConfig.command_timeout, until the game is in front.
_FOCUS_POLL_SECONDS = 1.0


# Names the state flow in effect. Bump it when the flow changes without a config change: the
# fingerprint below hashes config only, so metrics lines from before and after would otherwise
# carry the same cfg= id and could not be told apart.
FLOW_REVISION = (
    "confirmed-transitions; device-latched-resume; bounded-hold; first-last-reverse-v1; "
    "neutral-idle-v1; two-frame-targets-v1; viewport-mirror-first-v1; phone-progress-proof-v1; "
    "visual-manual-reconstruction-v1; rightmost-column-last-v2; protected-station-reframe-v1; "
    "observation-recovery-v1; footer-only-find-v1; candidate-no-drag-handoff-v1; "
    "scroll-pause-observation-v1; known-lock-stats-v1; narrow-terminal-row-v1; "
    "edge-gated-station-matching-v1; bounded-renovation-verification-v1; "
    "consistent-last-two-views-v1; economy-footer-preemption-v1; "
    "open-upgrade-handoff-v1; repeat-hold-observation-v1; shared-renovation-frame-v1; "
    "step-local-asset-frame-v1; bounded-panel-preprocessing-v1; background-device-poll-v1; "
    "self-recovery-v1; in-flow-unknown-reset-v1; first-station-detour-v1; "
    "first-station-alternate-v1; no-game-recovery-v1; always-in-flow-reset-v1; "
    "measured-alternation-v1; affordable-alternation-v1; sweep-counts-landed-moves-v1; "
    "nonblocking-hold-device-check-v1; guarded-hold-and-start-v2; template-consensus-v2; "
    "confirmed-station-reframe-v2; panel-header-pass-v1; waiting-panel-reread-v1; "
    "verify-reuses-read-v1; stats-close-in-handler-v1; idle-tap-reuses-frame-v1; "
    "popup-fresh-hold-and-vision-throughput-v1; stats-stop-needs-grey-v1; "
    "game-away-relaunch-v1; every-phase-icon-gate-v2; scroll-config-sweep-everywhere-v1"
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


class EatventureBot(_TelemetryMixin, _PopupMixin, _ResumeMixin, _HandlersMixin):
    def __init__(
        self,
        config: BotConfig,
        vision: GameVision,
        input_controller: InputController,
        notifier: Notifier,
        stop_event: threading.Event | None = None,
        device_link: DeviceLink | None = None,
        desktop_notifier: Callable[[str, str], None] | None = None,
        progress: ProgressLedger | None = None,
    ) -> None:
        self._config = config
        self._progress = progress
        self.pause_reason: PauseReason | None = PauseReason.MANUAL
        self._manual_stop_requested = threading.Event()
        self._device_check_at = 0.0
        # Latest (connected, monotonic time) from the background device poll; the thread writes
        # only this tuple, every reaction to it stays on the bot thread.
        self._device_snapshot: tuple[bool, float] | None = None
        self._device_poller: threading.Thread | None = None
        self._device_poller_closed = threading.Event()
        # When the poll first saw Android report the game not in front, in this absence (None =
        # in front, or not timing); _recover_game acts on it. Written by the poll thread.
        self._game_away_since: float | None = None
        self._strategy_target_frame: np.ndarray | None = None
        self._detour_frames: dict[DetourRole, np.ndarray] = {}
        # The popup pre-check's clean frame, lent to the state handler's first read of this step.
        self._asset_frame: np.ndarray | None = None
        self._vision = vision
        self._input = input_controller
        self._notifier = notifier
        # (title, body) popup shown when the bot stops itself; None = off (tests, other platforms).
        self._desktop_notifier = desktop_notifier
        self._started_at = 0.0  # monotonic start() time of this run, for the self-stop line
        # Armed (not None) only while the bot is stopped after an environment self-stop and nobody
        # has restarted it since; see poll_resume.
        self._resume: _ResumeWatch | None = None
        self._crash_streak = 0
        self._crash_holds = -1  # holds_completed at the last unexpected failure
        self._stop_requested = stop_event or threading.Event()
        self._running = threading.Event()
        self._step_lock = threading.RLock()

        self.state = State.FIND_RED_ICONS
        self.context = FlowContext()
        if progress is not None:
            self.context.total_levels_completed = int(progress.record["completions"])
        self._watchdog = StallWatchdog(config=config.flow_timing)
        self._device_link = device_link  # None = no adb (tests)
        self._package_probed = False
        self._init_telemetry(config)
        # Clock for the station time limits, the device check and resume (a test advances it);
        # everything else keeps using time.monotonic directly.
        self._clock: Callable[[], float] = time.monotonic
        self._handlers = self._state_handlers()

    def _init_telemetry(self, config: BotConfig) -> None:
        """What the bot only reports or throttles on: the metrics tallies, the stall-probe
        pictures and the red-X rule's bookkeeping (_TelemetryMixin, _PopupMixin)."""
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
        self._last_probe_thumb: np.ndarray | None = None
        # Early probe (see _maybe_alert_stall): armed once per idle streak and logged on the next
        # OPEN_BOXES scan. _scan_delta is how far that scan's picture is from the previous scan's
        # (taken before the last drag): near the animation-only level means the drag moved nothing.
        self._early_probe_pending = False
        self._scan_delta: float | None = None
        # Stall-probe pictures: thumbnail of the first OPEN_BOXES scan of the current idle streak
        # (the "before" picture), the latest scan, and the one at the previous metrics line. They
        # feed the probes and the frame_delta_5m metric only.
        self._streak_thumb: np.ndarray | None = None
        # Armed by the first landed scroll of an idle streak (_maybe_alert_stall); the next
        # OPEN_BOXES scan takes the "before" picture and disarms it, whatever else happened between.
        self._streak_anchor_pending = False
        self._latest_thumb: np.ndarray | None = None
        self._metrics_thumb: np.ndarray | None = None
        # Red-X rule (see _dismiss_popup): where the last X was tapped and how many times in a row,
        # when the rule may act again after standing down, when the post-level lock ends, and the
        # time the pre-check has cost (capture + match), reported in the metrics line.
        self._close_last_pos: Point | None = None
        self._close_streak = 0
        self._close_suppressed_until = 0.0
        self._close_level_lock_until = 0.0
        self._close_check_seconds = 0.0

    def _state_handlers(self) -> dict[State, Callable[[], State]]:
        handlers: dict[State, Callable[[], State]] = {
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
        missing = set(State) - handlers.keys()
        if missing:
            raise ValueError(f"Missing state handlers: {sorted(s.name for s in missing)}")
        return handlers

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
        link = self._device_link
        if link is None:
            return False
        window = self._config.window
        if not link.restart_mirror(window.title, window.width, window.height, cancelled):
            return False
        if link.mirror_pid is not None:
            self._vision.bind_mirror(link.mirror_pid)
        return True

    def _bind_existing_mirror(self) -> bool:
        if self._device_link is None:
            return False
        process_id = self._device_link.bind_existing_mirror(self._vision.mirror_windows())
        if process_id is None:
            return False
        self._vision.bind_mirror(process_id)
        return True

    def _prepare_mirror(self, *, report: bool) -> bool:
        link = self._device_link
        if link is None:
            return True
        missing_window = False
        if report or not link.mirror_bound():
            missing_window = not self._bind_existing_mirror() and link.mirror_pid is not None
        if link.mirror_bound() and not missing_window:
            return True
        if not report:  # auto-resume only re-binds an existing window; scrcpy starts only on Z
            logger.warning("No selected-device scrcpy window to resume into; press Z to start one")
            return False
        device = self._config.device
        if device.command_timeout <= 0 or device.mirror_poll_seconds <= 0:
            logger.error("scrcpy startup needs a positive timeout and polling interval")
            return False
        if not self._restart_mirror(self._manual_stop_requested):
            return False
        attempts = math.ceil(device.command_timeout / device.mirror_poll_seconds)
        for _ in range(attempts):
            if self._stop_requested.is_set() or not link.connected():
                return False
            try:
                self._vision.ensure_target_ready(force=True)
                return True
            except WindowNotAvailableError:
                if not self._sleep(device.mirror_poll_seconds):
                    return False
        logger.error("Timed out waiting for the selected-device scrcpy window")
        return False

    def _prepare_start(self, *, report: bool) -> bool:
        link = self._device_link
        if link is not None:
            available = link.select_device() if report else link.connected()
            if not available:
                self._disconnect()
                return False
        missing = self._vision.validate_required_templates()
        if missing:
            logger.error("Cannot start, missing required templates: %s", ", ".join(missing))
            return False
        if self._stop_requested.is_set():
            return False
        try:
            if not self._prepare_mirror(report=report):
                return False
            self._vision.ensure_target_ready(force=True)
        except CaptureError as exc:
            logger.error("Cannot start bot: %s", exc)
            if report:
                self._report_self_stop(f"cannot start: {exc}")
            return False
        if self._device_link is not None and not self._device_link.mirror_bound():
            logger.error("Selected-device scrcpy binding was lost before startup")
            return False
        if not self._input.is_target_foreground():
            logger.error("Cannot start: '%s' is not foreground", self._config.window.title)
            if report:
                self._report_self_stop("cannot start: target window is not foreground")
            return False
        if self._device_link is not None and not self._package_probed:
            self._package_probed = True  # package discovery (for the focus log) once per process
            self._device_link.detect_package()
        return True

    def start(self, *, report: bool = True) -> bool:
        """report=False is for the auto-resume retries, which must not alert on every failed try."""
        with self._step_lock:
            if self.running:
                return True
            if not report and (self._manual_stop_requested.is_set() or self.pause_reason in (
                PauseReason.MANUAL, PauseReason.DISCONNECTED, PauseReason.ERROR
            )):
                return False
            if report:
                self._manual_stop_requested.clear()
            self._stop_requested.clear()
            if not self._prepare_start(report=report):
                self._stop_requested.set()
                return False
            if self._manual_stop_requested.is_set() or self._stop_requested.is_set():
                return False
            self._running.set()
            self._start_device_poller()
            self.pause_reason = None
            self.context.invalidate_viewport()
            if report:  # an auto-resume keeps the route and its first-station clock
                self.context.restart_route()
            elif self.context.detour_turn_at is not None:
                # Time spent stopped (for another reason) is not the station's: restart its turn.
                self.context.detour_turn_at = self._clock()
            self.context.strategy_seek = True
            self.context.restart_camera_search()
            if self._progress is not None:
                self._progress.checkpoint("active")
            self._resume = None  # running again, by a person or by poll_resume
            self._game_away_since = None  # an absence timed before the stop is stale
            self._watchdog.reset()
            self._last_box_scan_at = None  # a gap that spans a stop is not a scan cadence
            self._started_at = self._last_metrics_at = time.monotonic()
            self.context.state_attempt = 1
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
            self._input.release_left_button()
            self.state = State.FIND_RED_ICONS
            self.context.reset_run()
            self.context.invalidate_viewport()
            self.context.transition_pending = False
            if self._progress is not None:
                reason = self.pause_reason or PauseReason.ERROR
                self._progress.checkpoint(reason.value)
                self._progress.cancel_transition()
            self._watchdog.reset()
            if was_running and self._config.flow_timing.metrics_log_interval > 0:
                self._log_metrics()
        # v1 only sends "Bot Stopped" from the manual Z-toggle stop path; an internal auto-stop
        # (stop-requested race, lost foreground, an unhandled handler exception, or close()'s
        # own cleanup call) never notifies there, so it doesn't here either.
        if was_running and manual:
            self._notifier.notify_bot_stopped()

    def close(self) -> None:
        self._device_poller_closed.set()
        with ExitStack() as cleanup:
            if self._device_link is not None:
                cleanup.callback(self._device_link.close)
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
            if not self._device_available():
                return False
            self._vision.ensure_target_ready()
            if not self._input.is_target_foreground():
                logger.error("Target lost foreground; stopping bot")
                self._report_self_stop("target lost foreground")
                self.pause_reason = PauseReason.RECOVERY
                self.stop()
                self._arm_resume("target lost foreground")
                return False
            if self._recover_game():
                return True  # the game was relaunched (or tried); the handler runs next step

            dismissed, observed = self._dismiss_popup()
            if dismissed:
                self.context.upgrade_read = None  # The next HOLD must verify the post-popup view.
                return True  # a popup was closed this step; the handler runs on the next one

            return self._run_state_handler(observed)
        except (ObservationError, CaptureError) as exc:
            if isinstance(exc, ObservationError):
                logger.warning(
                    "Screen observation unavailable; scheduling localization retry: %s", exc
                )
            else:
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
            retry = self._count_crash()
            self.pause_reason = PauseReason.RECOVERY if retry else PauseReason.ERROR
            self.stop()
            if retry:
                self._arm_resume("unexpected handler failure")
            return False
        finally:
            self._step_lock.release()

    def _run_state_handler(self, observed: np.ndarray | None = None) -> bool:
        previous_state = self.state
        started = time.monotonic()
        self._asset_frame = observed if self._config.strategy.enabled else None
        try:
            next_state = self._handlers[previous_state]()
        except _StationSearchReset as exc:
            logger.warning("%s; resetting the station search without stopping", exc)
            self._reset_station_search()
            next_state = State.FIND_RED_ICONS
        finally:
            self._asset_frame = None
        self._state_seconds[previous_state] += time.monotonic() - started
        self._state_calls[previous_state] += 1
        self._last_handled_state = previous_state
        if previous_state in X_LOCKED_STATES:
            # Avoid dismissing a restaurant dialog that still owns the next UI action.
            self._close_level_lock_until = max(
                self._close_level_lock_until,
                time.monotonic() + self._config.close_button.new_level_lock_seconds,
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
        self._maybe_log_metrics()
        if self._progress is not None:
            self._progress.checkpoint()
        return True

    # --- shared helpers -------------------------------------------------------------------

    def _disconnect(self) -> None:
        if self.pause_reason != PauseReason.DISCONNECTED:
            self._report_self_stop("device disconnected")
        self.pause_reason = PauseReason.DISCONNECTED
        self._resume = None
        self.stop()
        logger.warning("Device disconnected; manual resume required")

    def _count_crash(self) -> bool:
        """True = retry this unexpected failure; False = it is the _CRASH_LIMIT-th in a row with no
        completed hold between, so stay stopped and keep the bug visible."""
        holds = self.context.holds_completed
        self._crash_streak = self._crash_streak + 1 if holds == self._crash_holds else 1
        self._crash_holds = holds
        if self._crash_streak < _CRASH_LIMIT:
            return True
        logger.error("%d unexpected failures with no completed hold between them; staying stopped",
                     self._crash_streak)
        return False

    def _reset_station_search(self) -> None:
        """The context resets of stop() + start(report=False), without stopping: no idle wait, no
        alert. Used when a station's panel stayed UNKNOWN or localization failed on a live screen;
        the raiser has already invalidated the viewport."""
        self._input.release_left_button()
        self.context.reset_run()
        self.context.transition_pending = False
        self.context.strategy_seek = True
        self.context.restart_camera_search()
        self._watchdog.reset()

    def _device_available(self, *, force: bool = False) -> bool:
        if self._device_link is None:
            return True
        now = self._clock()
        if not force and now < self._device_check_at:
            return self.pause_reason != PauseReason.DISCONNECTED
        self._device_check_at = now + _DEVICE_POLL_SECONDS
        snapshot = self._device_snapshot
        # Only a running bot reads the background result: stopped paths (resume) keep the inline
        # check, so nothing acts on a pre-stop reading.
        if (not force and snapshot is not None and self.running
                and self._config.device.background_device_poll
                and time.monotonic() - snapshot[1] <= _DEVICE_SNAPSHOT_MAX_AGE):
            connected = snapshot[0]
        else:
            connected = self._device_link.connected()
        # One re-check before calling it a disconnect: one failed adb call latched a 5.6 h stop
        # (2026-11-30). Not _sleep(): while stopped (resume polls) _stop_requested is set, so that
        # would skip the re-check and latch DISCONNECTED (manual Z) on a single failed call.
        if not connected and not self._device_poller_closed.wait(_DEVICE_POLL_SECONDS):
            connected = self._device_link.connected()
        if connected:
            return True
        self._disconnect()
        return False

    def _device_gone_during_hold(self) -> bool:
        """The hold's device check. With the background poll it only reads that poll's latest
        fresh verdict: an adb call made here can hang for command_timeout with the button down,
        holding past click_hold_max_duration. The next step's _device_available() confirms and
        latches a real disconnect. Without the poll it stays the old inline check."""
        if not self._config.device.background_device_poll:
            return not self._device_available()
        snapshot = self._device_snapshot
        return (snapshot is not None and not snapshot[0]
                and time.monotonic() - snapshot[1] <= _DEVICE_SNAPSHOT_MAX_AGE)

    def _start_device_poller(self) -> None:
        if (self._device_link is None or not self._config.device.background_device_poll
                or (self._device_poller is not None and self._device_poller.is_alive())):
            return
        self._device_poller = threading.Thread(
            target=self._poll_device, name="device-poll", daemon=True,
        )
        self._device_poller.start()

    def _poll_device(self) -> None:
        """The adb half of _device_available, off the bot thread (~70-106 ms per second measured
        there): it only stores a snapshot, then runs the Android focus check and notes when the
        game left the front (_note_focus); the reaction is _recover_game's, on the bot thread.
        Idles while the bot is stopped; ends on close()."""
        link = self._device_link
        if link is None:
            return
        while not self._device_poller_closed.is_set():
            if self._running.is_set():
                try:
                    self._device_snapshot = (link.connected(), time.monotonic())
                    if self._device_snapshot[0] and link.package is not None:
                        self._note_focus(link.check_focus())  # also a log line on change
                except Exception:
                    logger.debug("Background device poll failed", exc_info=True)
            self._device_poller_closed.wait(_DEVICE_POLL_SECONDS)

    def _note_focus(self, in_front: bool | None) -> None:
        """Time one continuous absence of the game from the front. None (adb could not tell)
        changes nothing: a lost device is _device_available's call."""
        if in_front:
            self._game_away_since = None
        elif in_front is False and self._game_away_since is None:
            self._game_away_since = self._clock()

    def _recover_game(self) -> bool:
        """Crash / force-close recovery; True = this step went to it. Acts only when the poll has
        seen the game out of the front for game_away_seconds AND a fresh check still says so. Then
        the launcher intent cold-starts a crashed game or brings a live one back (no force-stop),
        the bot waits for Android to report it in front plus game_launch_settle_seconds with no
        input, and restarts the station search. Every wait ends at once on a stop request.
        ponytail: a game frozen while in front is not caught (no picture judgement, owner rule
        2026-12-03); a launch that keeps failing retries every game_away_seconds with no cap, and
        the flow keeps tapping whatever is on screen in between; a warm bring-to-front also waits
        the full settle. Upgrade path: a pidof check to shorten the warm-case settle."""
        device = self._config.device
        link = self._device_link
        away = self._game_away_since
        if (link is None or link.package is None or away is None or device.game_away_seconds <= 0
                or self._clock() - away < device.game_away_seconds):
            return False
        self._game_away_since = None  # the next attempt needs a new full window
        if link.check_focus() is not False:  # back in front, or adb could not tell
            return False
        logger.warning("Game not in front for %.0f s; launching %s",
                       self._clock() - away, link.package)
        self.context.game_launches += 1
        if not link.launch_game():
            return True
        for _ in range(math.ceil(device.command_timeout / _FOCUS_POLL_SECONDS)):
            if link.check_focus():
                break
            if not self._sleep(_FOCUS_POLL_SECONDS):
                return True
        else:
            logger.error("Game still not in front %.0f s after the launch; retrying after "
                         "%.0f s away", device.command_timeout, device.game_away_seconds)
            return True
        if not self._sleep(device.game_launch_settle_seconds):
            return True
        self._reset_station_search()
        self.context.invalidate_viewport()
        self.state = State.FIND_RED_ICONS
        self.context.state_attempt = 1
        logger.info("Game back in front after a %.0f s settle; restarting the station search",
                    device.game_launch_settle_seconds)
        return True

    def _sleep(self, duration: float) -> bool:
        if duration <= 0:
            return not self._stop_requested.is_set()
        return not self._stop_requested.wait(duration)

    def _click_idle(
        self, exclude: BoundingBox | None = None, *, alternate: bool = False,
        frame: np.ndarray | None = None,
    ) -> bool:
        """Tap neutral ground to dismiss whatever `exclude` bounds (a station panel). In strategy
        mode: empty floor clear of the panel and of known stations, else beside the panel;
        alternate=True skips the floor pick (that tap selected another station last time). `frame`:
        a full-height read the caller just made with no input since; else one is captured."""
        if self._stop_requested.is_set():
            return False
        if not self._config.strategy.enabled:
            return self._click_legacy_idle(exclude)
        if not self._input.is_target_foreground():
            return False
        if exclude is None:
            return True
        if frame is None:
            frame = self._vision.capture()
        point = None if alternate else self._empty_idle_point(frame, exclude)
        if point is not None and self._is_clickable(point):
            return self._input.click(*point)
        return self._click_beside_panel(frame)

    def _empty_idle_point(self, frame: np.ndarray, exclude: BoundingBox) -> Point | None:
        anchor = self.context.strategy_anchor
        occupied = tuple(self.context.maxed_positions) + (() if anchor is None else (anchor,))
        return self._vision.empty_world_point(
            frame, exclude.expanded(_IDLE_PANEL_PADDING_PX), occupied,
        )

    def _click_beside_panel(self, frame: np.ndarray) -> bool:
        """The scroll origin, else just right, else just left of the open panel: the first spot
        inside the window, outside every forbidden zone and clear of the padded panel."""
        panel = self._vision.station_panel_bounds(frame)
        if panel is None or self._vision.station_panel(frame) == StationPanel.UNKNOWN:
            return False
        padding = _IDLE_PANEL_PADDING_PX
        guarded = panel.expanded(padding)
        window = self._config.window
        x, y = self._config.click_targets.scroll_start_pos
        for candidate in ((x, y), (panel.x_max + padding + 1, y), (panel.x_min - padding - 1, y)):
            inside_window = 0 <= candidate[0] < window.width and 0 <= candidate[1] < window.height
            if inside_window and self._is_clickable(candidate) and not guarded.covers(candidate):
                return self._input.click(*candidate)
        return False

    def _click_legacy_idle(self, exclude: BoundingBox | None) -> bool:
        targets = self._config.click_targets
        guarded = None if exclude is None else exclude.expanded(_IDLE_PANEL_PADDING_PX)
        for position in (targets.idle_click_pos, targets.scroll_start_pos):
            if guarded is None or not guarded.covers(position):
                return self._input.click(*position)
        return False

    def _scrcpy_recovery(self, delay: float) -> bool:
        if not self._config.scrcpy_recovery.enabled:
            return False
        return self._sleep(delay)

    def _is_clickable(self, point: Point) -> bool:
        return not self._input.is_in_forbidden_zone(*point)
