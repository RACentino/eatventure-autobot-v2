"""Screen observations and guarded actions for each bot state."""

import logging
import math
import time
from collections import deque
from collections.abc import Callable
from copy import copy
from threading import Event, Thread
from typing import TYPE_CHECKING

import cv2
import numpy as np

from eatventure_autobot.domain.config import BotConfig
from eatventure_autobot.domain.errors import ObservationError
from eatventure_autobot.domain.protocols import InputController
from eatventure_autobot.domain.state import GameplayPhase, State, StationPanel
from eatventure_autobot.domain.types import BoundingBox, MatchCandidate, Point, TemplateExplanation
from eatventure_autobot.runtime._telemetry import _frame_thumbnail
from eatventure_autobot.runtime.progress import ProgressLedger
from eatventure_autobot.runtime.vision import GameVision, StationPanelRead
from eatventure_autobot.state import transitions as flow
from eatventure_autobot.state.context import FlowContext, LevelMark

logger = logging.getLogger("eatventure_autobot.runtime.bot")

# Two consecutive scans of the station popup this close (px) count as "has stopped moving"
# (ScrcpyRecoveryConfig.popup_early_exit). The matcher reports whole-pixel positions, so a settled
# panel reads 0; 2 only absorbs a single sub-pixel rounding flip.
_POPUP_STILL_PX = 2.0
_VIEWPORT_MAX_SETTLE_SAMPLES = 12
_VIEWPORT_REQUIRED_STILL_SAMPLES = 2
_VIEWPORT_MAX_PANEL_DISMISSALS = 2
_VIEWPORT_FRESH_ENTRY_PROBES = 3
_VIEWPORT_SAME_PANEL_IOU = 0.5
_MIN_STATION_TARGET_Y = 300
# Stats burst probe (StatsUpgradeConfig.burst_probe): half-size in px of the patch sampled at
# stats_upgrade_pos.
_BURST_PATCH_HALF = (20, 10)


class _ViewportError(ObservationError):
    """Bounded viewport readiness failure, separate from unrelated detector failures."""


class _HandlersMixin:
    # What this mixin reaches on self. EatventureBot.__init__ (bot.py) creates the attributes;
    # the methods live in bot.py or another mixin.
    _clock: Callable[[], float]
    _config: BotConfig
    _asset_frame: np.ndarray | None
    _early_probe_pending: bool
    _input: InputController
    _latest_thumb: np.ndarray | None
    _recent_box_clicks: deque[tuple[int, int, float]]
    _recent_thumb: np.ndarray | None
    _scan_delta: float | None
    _stall_probe_pending: bool
    _streak_anchor_pending: bool
    _streak_thumb: np.ndarray | None
    _vision: GameVision
    context: FlowContext
    _progress: ProgressLedger | None
    _strategy_health_thumb: np.ndarray | None
    _strategy_target_frame: np.ndarray | None
    _strategy_top_frame: np.ndarray | None
    _asset_captured_at: float
    _strategy_alive_at: float
    _stop_requested: Event

    if TYPE_CHECKING:  # annotation only: nothing here exists at runtime

        def _maybe_alert_stall(self) -> None:
            ...

        def _log_box_near_misses(self, frame: np.ndarray, detected: int) -> None:
            ...

        def _log_early_probe(self, frame: np.ndarray, detected: int) -> None:
            ...

        def _sleep(self, duration: float) -> bool:
            ...

        def _click_idle(
            self, exclude: BoundingBox | None = None, *, alternate: bool = False,
        ) -> bool:
            ...

        def _scrcpy_recovery(self, delay: float) -> bool:
            ...

        def _record_box_scan(self) -> None:
            ...

        def _record_popup_seen(self, milliseconds: int) -> None:
            ...

        def _is_clickable(self, point: Point) -> bool:
            ...

        def _record_hold(self, seconds: float) -> None:
            ...

        def _game_looks_dead(self, thumb: np.ndarray) -> bool:
            ...

        def _relaunch_game(self) -> State:
            ...

        def _queue_game_recovery(self) -> State: ...

        def _arm_resume(self, reason: str) -> None: ...

        def stop(self, *, manual: bool = False) -> None: ...

        def _level_mark(self) -> LevelMark:
            ...

        def _report_level_completion(self) -> None:
            ...

        def _device_available(self, *, force: bool = False) -> bool: ...

        def _recover_stalled_mirror(self) -> bool: ...

    def _settle_and_watch(self, duration: float) -> bool:
        """_sleep(duration) that also notes when the popup the last click opened first shows (tally
        in the metrics line). It clicks nothing and never raises: any trouble just stops the looking
        and sleeps the rest.
        With popup_early_exit it may end BEFORE the deadline, only when the popup is fresh and
        still: some scan since the click saw no popup (so it did not predate the click) and the
        station match then sat at the same spot on two consecutive scans (so it stopped moving).
        Anything else, including a popup already up on the first scan, runs the full `duration`.
        ponytail: watches for the station popup only, so a locked station (which shows `unlock`)
        counts as never seen; the last scan can run one capture past the deadline."""
        config = self._config.scrcpy_recovery
        interval = config.popup_probe_interval
        if interval <= 0 or duration <= 0:
            return self._sleep(duration)
        started = self._clock()
        deadline = started + duration
        watching = True
        seen = False
        fresh = False  # a scan since the click showed no popup
        last: Point | None = None  # where the previous scan saw it, None once it was missing
        closest: float | None = None  # the smallest scan-to-scan jump seen, for the moving tally
        while (remaining := deadline - self._clock()) > 0:
            if watching:
                try:
                    frame = self._vision.capture(
                        max_y=self._config.capture_regions.upgrade_station_search_y
                    )
                    best = self._vision.find_upgrade_station(frame).best
                    if best is None:
                        fresh, last = True, None
                    else:
                        if not seen:
                            seen = True
                            self._record_popup_seen(round(1000 * (self._clock() - started)))
                        jump = None if last is None else math.dist(last, best.center)
                        if not config.popup_early_exit:
                            watching = False
                        elif fresh and jump is not None and jump <= _POPUP_STILL_PX:
                            self.context.popup_early += 1
                            return True
                        else:
                            if jump is not None and (closest is None or jump < closest):
                                closest = jump
                            last = best.center
                except Exception:
                    logger.debug("Popup probe stopped", exc_info=True)
                    watching = False
                remaining = deadline - self._clock()
            nap = min(interval, remaining) if watching else remaining
            if nap > 0 and not self._sleep(nap):
                return False
        context = self.context
        if not seen and watching:
            context.popup_never += 1
        elif seen and watching:  # popup_early_exit is on here (off would have stopped watching)
            # The popup showed but the settle still ran in full. Already up from the first scan on:
            # stale (nothing the click did). Appeared after the click but never held still twice
            # in a row: moving, with how close two scans came (a few px = tolerance, tens = real).
            if not fresh:
                context.popup_stale += 1
            else:
                context.popup_moving += 1
                if closest is not None:
                    context.popup_moving_px.append(round(closest))
        return True

    def _settle_and_time_unlock(self, duration: float) -> bool:
        """_sleep(duration) that also notes when the Unlock dialog first shows (unlock_ms in the
        metrics line), to learn how much of WAIT_FOR_UNLOCK's blind settle is needed. Log-only: it
        clicks nothing, ends at the same deadline, and never raises (trouble just stops the looking
        and sleeps the rest). "Shows" = the raw best `unlock` match reaches greyed_unlock_min_conf,
        which a greyed and an enabled button both do; a first try that never gets there is
        unlock_never (the dialog did not open, or the screen is something else).
        ponytail: the early exit waits for these numbers; upgrade path: end the settle at the first
        sighting once unlock_ms p95 is well under focus_settle_delay."""
        interval = self._config.scrcpy_recovery.popup_probe_interval
        if interval <= 0 or duration <= 0:
            return self._sleep(duration)
        started = self._clock()
        deadline = started + duration
        floor = self._config.level_transition.greyed_unlock_min_conf
        watching = True
        while (remaining := deadline - self._clock()) > 0:
            if watching:
                try:
                    seen = self._vision.unlock_near_miss(self._vision.capture())
                    if seen is not None and seen.confidence >= floor:
                        watching = False
                        self.context.unlock_ms.append(round(1000 * (self._clock() - started)))
                except Exception:
                    logger.debug("Unlock probe stopped", exc_info=True)
                    watching = False  # a broken probe has no verdict: no sighting, no unlock_never
                remaining = deadline - self._clock()
            nap = min(interval, remaining) if watching else remaining
            if nap > 0 and not self._sleep(nap):
                return False
        if watching:
            self.context.unlock_never += 1
        return True

    def _capture_first_asset_frame(self, max_y: int) -> np.ndarray:
        """Reuse the popup scan only on a handler's first read before input or a wait."""
        frame = self._asset_frame
        self._asset_frame = None
        if frame is None:
            frame = self._vision.capture(max_y=max_y)
            self._asset_captured_at = self._clock()
        return frame[:max_y]

    def _handle_find_red_icons(self) -> State:
        monitoring = self._config.strategy.enabled and self.context.strategy_waiting_liveness
        if not self._config.strategy.enabled and not self._click_idle():
            return State.FIND_RED_ICONS
        regions = self._config.capture_regions
        needs_panel_read = self._asset_frame is None and self.context.station_tapped
        frame = self._capture_first_asset_frame(regions.extended_search_y)
        if self._config.strategy.enabled and needs_panel_read:
            self._read_active_station(frame, self._asset_captured_at)
        if self._progress is not None:
            self._progress.checkpoint(boost=self._vision.boost_level(frame))
        if monitoring:
            return self._handle_strategy_find(frame)
        if self._handle_city_arrival(frame):
            return State.FIND_RED_ICONS
        # v1 checks the newLevel button against a frame limited to max_search_y, distinct from the
        # full extended_search_y frame used for the red-icon scan below.
        if self._vision.find_new_level_button(frame[: regions.max_search_y]).found:
            logger.info("New level button visible during red-icon scan")
            return flow.decide_find_red_icons(
                self.context, flow.RedIconScanObservation(True, False, ())
            )

        if self._config.strategy.enabled:
            if (renovation := self._candidate_renovation_footer(frame)) is not None:
                return renovation
            return self._handle_strategy_find(frame)

        candidates = self._vision.find_red_icons(frame)
        actionable, new_level_seen, _ = self._vision.split_red_icons(candidates)
        # Verified v1 gate: retry only when neither an ordinary icon nor the footer new-level icon
        # was seen. A lone stats badge (classified out by split_red_icons) must not suppress it,
        # but a new-level badge does: that goes straight to CHECK_NEW_LEVEL.
        if (
            not actionable
            and not new_level_seen
            and self._scrcpy_recovery(self._config.scrcpy_recovery.red_icon_delay)
        ):
            frame = self._vision.capture(max_y=regions.extended_search_y)
            if self._vision.find_new_level_button(frame[: regions.max_search_y]).found:
                return flow.decide_find_red_icons(
                    self.context, flow.RedIconScanObservation(True, False, ())
                )
            candidates = self._vision.find_red_icons(frame)
            actionable, new_level_seen, _ = self._vision.split_red_icons(candidates)

        offset_x, offset_y = self._config.red_icon.offset
        clickable = tuple(
            candidate
            for candidate in actionable
            if self._is_clickable((candidate.center[0] + offset_x, candidate.center[1] + offset_y))
        )
        return flow.decide_find_red_icons(
            self.context, flow.RedIconScanObservation(False, new_level_seen, clickable)
        )

    def _candidate_renovation_footer(self, frame: np.ndarray) -> State | None:
        if self._config.strategy.enabled and self._vision.new_level_icon_seen(frame):
            return flow.decide_find_red_icons(
                self.context, flow.RedIconScanObservation(False, True, ())
            )
        return None

    def _handle_click_red_icon(self) -> State:
        target = flow.current_red_icon_target(self.context)
        if target is None:
            return State.FIND_RED_ICONS if self._config.strategy.enabled else State.OPEN_BOXES
        if self._config.strategy.enabled:
            context = self.context
            if (self._defer_first_if_due() or context.target_viewport != context.viewport
                    or context.strategy_anchor != target.center or context.survey.selected is None):
                return State.FIND_RED_ICONS
            frame = self._vision.capture()
            reference = self._strategy_target_frame
            if (interrupted := self._station_screen_interrupt(frame)) is not None:
                context.clear_station_target()
                return interrupted
            height = min(reference.shape[0], frame.shape[0]) if reference is not None else 0
            if (reference is None or not self._input.is_target_foreground()
                    or self._vision.viewport_still(reference[:height], frame[:height]) is not True):
                context.invalidate_viewport("pre_tap_check")
                return State.FIND_RED_ICONS
            clicked = self._station_click(target.center)
            context.station_tapped = clicked
            if clicked:
                logger.info("Tapped %s station %s at screen %s", context.gameplay_phase.value,
                            context.survey.selected, target.center)
            return State.CHECK_UNLOCK if clicked else State.FIND_RED_ICONS
        offset_x, offset_y = self._config.red_icon.offset
        x, y = target.center[0] + offset_x, target.center[1] + offset_y
        # Verified v1 behavior: a plain click() (with its post-click delay), not precise_click();
        # CHECK_UNLOCK already does the scrcpy settle when it opens.
        return flow.decide_click_red_icon(self.context, self._input.click(x, y))

    def _handle_check_unlock(self) -> State:
        if self._config.strategy.enabled:
            return self._check_selected_unlock()
        if not self._settle_and_watch(self._config.scrcpy_recovery.action_settle_delay):
            return State.CHECK_UNLOCK
        frame = self._vision.capture(max_y=self._config.capture_regions.max_search_y)
        result = self._vision.find_unlock_button(frame)
        if result.best is None or not self._is_clickable(result.best.center):
            return flow.decide_check_unlock(False, None)
        clicked = self._input.click(*result.best.center)
        if clicked:
            self.context.check_unlock_clicks += 1
            self._sleep(self._config.level_transition.unlock_settle_delay)
        return flow.decide_check_unlock(True, clicked)

    def _check_selected_unlock(self) -> State:
        context = self.context
        previous: Point | None = None
        attempts = max(2, self._config.upgrade_station.search_attempts)
        for attempt in range(attempts):
            frame = self._vision.capture(
                max_y=self._config.capture_regions.upgrade_station_search_y,
            )
            read = self._read_active_station(frame)
            if read.state == StationPanel.MAX or context.strategy_anchor is None:
                return State.FIND_RED_ICONS
            if read.state == StationPanel.LOCKED:
                return self._station_income_wait()
            if read.upgrade is not None and self._is_clickable(read.upgrade.center):
                context.survey.income_wait = None
                return flow.decide_search_upgrade_station(
                    context, self._config.upgrade_station,
                    flow.UpgradeStationSearchObservation(True, read.upgrade.center, 1),
                )
            if (read.unlock is not None and not context.survey.cash_unlock_sent
                    and self._is_clickable(read.unlock.center)):
                point = read.unlock.center
                if previous is not None and math.dist(previous, point) <= _POPUP_STILL_PX:
                    clicked = self._station_click(point)
                    if self._defer_first_if_due() or context.strategy_anchor is None:
                        return State.FIND_RED_ICONS
                    if clicked:
                        context.survey.cash_unlock_sent = True
                        context.check_unlock_clicks += 1
                        logger.info("Dispatched cash unlock for station %s at %s",
                                    context.survey.selected, point)
                        self._sleep(self._config.level_transition.unlock_settle_delay)
                        return State.SEARCH_UPGRADE_STATION
                    return self._station_panel_failed("cash unlock input failed")
                previous = point
            else:
                previous = None
            if attempt + 1 < attempts and not self._sleep(
                self._config.strategy.target_observation_interval
            ):
                return State.FIND_RED_ICONS
        reason = "panel absent"
        if read.bounds is not None:
            reason = ("waiting for Level card" if context.survey.cash_unlock_sent
                      else "control unreadable")
        elif self._vision.station_panel_bounds(frame) is not None:
            reason = "panel pointer unverified"
        return self._station_panel_failed(reason)

    def _station_income_wait(self) -> State:
        context = self.context
        context.strategy_unknown_panels = 0
        context.survey.panel_wait_pose = None
        context.survey.income_wait = context.survey.selected
        context.stats_from_find = True
        return State.UPGRADE_STATS

    def _handle_search_upgrade_station(self) -> State:
        if self._config.strategy.enabled:
            return self._check_selected_unlock()
        station = self._config.upgrade_station
        attempt = self.context.state_attempt
        threshold = self._config.thresholds.upgrade_station
        if attempt > 2:
            threshold -= station.threshold_relaxation
        max_y = self._config.capture_regions.upgrade_station_search_y
        frame = self._capture_first_asset_frame(max_y)
        position = self._clickable_upgrade(frame, threshold)
        found = position is not None
        # Verified v1: no scrcpy-recovery delay in the search itself (only the hold monitor has
        # one), and no sleep before giving up on the last attempt.
        if not found and attempt < station.search_attempts:
            self._sleep(station.search_interval)
        return flow.decide_search_upgrade_station(
            self.context,
            station,
            flow.UpgradeStationSearchObservation(found, position, attempt),
        )

    def _clickable_upgrade(self, frame: np.ndarray, threshold: float) -> Point | None:
        candidates = self._vision.find_upgrade_station_candidates(frame, threshold)
        return next((c.center for c in candidates if self._is_clickable(c.center)), None)

    def _handle_hold_upgrade_station(self) -> State:
        station = self._config.upgrade_station
        candidate = self._config.strategy.enabled
        if candidate and self._defer_first_if_due():
            return State.FIND_RED_ICONS
        position = self.context.upgrade_station_pos
        if not candidate and (position is None or not self._is_clickable(position)):
            return flow.decide_hold_upgrade_station(
                self.context,
                self._config.flow_timing,
                flow.UpgradeHoldObservation(False, False, False),
            )

        verified = self._verify_upgrade_station()
        if candidate and (self._defer_first_if_due() or not self.context.station_tapped):
            return State.FIND_RED_ICONS
        if verified is None:
            if candidate:
                if self.context.survey.income_wait is not None:
                    return self._station_income_wait()
                return self._station_panel_failed("upgrade did not settle")
            return flow.decide_hold_upgrade_station(
                self.context,
                self._config.flow_timing,
                flow.UpgradeHoldObservation(True, False, False),
            )

        target, relaxed_threshold = verified
        selected = self.context.survey.selected
        if candidate:
            self.context.upgrade_station_pos = target
            logger.info("Verified upgrade for %s station %s at %s",
                        self.context.gameplay_phase.value, selected, target)
        check_interval = max(
            station.hold_check_interval_min,
            min(station.hold_check_interval_max, station.verify_search_interval),
        )
        hold_started = time.monotonic()
        monitor = self._make_disappearance_check(relaxed_threshold, target,
                                                 station.disappear_confirmation_count)
        deadline = self.context.first_station_deadline
        if self._config.strategy.enabled and deadline is not None:
            duration = min(station.click_hold_max_duration, deadline - self._clock())
            if duration <= 0:
                self._defer_first_if_due()
                return State.FIND_RED_ICONS
            held = self._input.hold_at(
                *target, duration, check_interval, monitor, release_by=deadline,
            )
        else:
            held = self._input.hold_at(*target, station.click_hold_max_duration,
                                       check_interval, monitor)
        if candidate:
            logger.info("Upgrade hold at %s completed=%s", target, held)
            if not held:
                return self._station_panel_failed("upgrade hold input failed")
        panel_region = None
        follow_up = None
        if held:
            self._record_hold(time.monotonic() - hold_started)
            if candidate and self.context.station_tapped:
                frame = self._vision.capture()
                read = self._read_active_station(frame)
                logger.info("Station %s panel after upgrade hold: %s", selected, read.state.value)
                if read.state == StationPanel.UNKNOWN:
                    follow_up = self._station_panel_failed("panel lost after hold")
                else:
                    self.context.reset_station_interaction()
                    panel_region = read.bounds
                    if read.state == StationPanel.LOCKED:
                        follow_up = self._station_income_wait()
        if candidate and (self._defer_first_if_due() or not self.context.station_tapped):
            follow_up = State.FIND_RED_ICONS
        post_ok = (
            held and follow_up is None
            and self._click_idle(panel_region)
            and self._sleep(self._config.flow_timing.state_delay)
        )
        next_state = flow.decide_hold_upgrade_station(
            self.context,
            self._config.flow_timing,
            flow.UpgradeHoldObservation(True, True, held, post_ok, verified_position=target),
        )
        return follow_up or next_state

    def _defer_first_if_due(self) -> bool:
        now = self._clock()
        if not flow.expire_first(self.context, now):
            return False
        self._log_first_route(now)
        return True

    def _log_first_route(self, captured_at: float) -> None:
        started = self.context.survey.first_started_at
        if started is not None:
            logger.info("FIRST elapsed %.3f s, choosing %s", captured_at - started,
                        self.context.gameplay_phase.name)

    def _station_click(self, point: Point) -> bool:
        if self._defer_first_if_due() or self.context.survey.selected is None:
            return False
        deadline = self.context.first_station_deadline
        if deadline is None:
            return self._input.click(*point)
        return self._input.click(*point, press_before=deadline)

    def _selected_station_panel(self, frame: np.ndarray) -> StationPanelRead:
        context = self.context
        survey = context.survey
        anchor = context.strategy_anchor
        reference = self._strategy_target_frame
        if anchor is None or context.target_viewport != context.viewport or reference is None:
            return StationPanelRead()
        if (self._stop_requested.is_set() or not self._input.is_target_foreground()
                or self._vision.find_close_buttons(frame)
                or self._vision.find_new_level_button(
                    frame[:self._config.capture_regions.max_search_y],
                ).found):
            context.clear_station_target()
            return StationPanelRead()
        if survey.camera_y is not None and survey.selected is not None:
            projected = (survey.selected[0], survey.selected[1] - survey.camera_y)
            if math.dist(projected, anchor) >= self._config.red_icon.fast_min_distance:
                context.clear_station_target()
                return StationPanelRead()
        bounds = self._vision.station_panel_bounds(frame)
        if bounds is None or not self._vision.panel_points_to(frame, bounds, anchor):
            # The card header can match one frame before its pointer finishes opening.
            shift = self._vision.station_pan(reference, frame)
            if shift is not None and max(map(abs, shift)) > _POPUP_STILL_PX:
                context.invalidate_viewport("panel_pan")
            return StationPanelRead()
        if not self._vision.station_view_still(reference, frame):
            context.invalidate_viewport("panel_view_moved")
            return StationPanelRead()
        return self._vision.read_station_panel(frame)

    def _read_active_station(
        self, frame: np.ndarray, captured_at: float | None = None,
    ) -> StationPanelRead:
        if captured_at is None:
            captured_at = self._clock()
        context = self.context
        survey = context.survey
        read = self._selected_station_panel(frame)
        if read.upgrade is None:
            context.upgrade_station_pos = None
        anchor = context.strategy_anchor
        phase = context.gameplay_phase
        if read.bounds is not None and anchor is not None:
            # A verified panel authenticates the selected landmark even if its arrow disappeared.
            if survey.selected is None:
                survey.selected = (anchor[0], anchor[1] + (survey.camera_y or 0))
            context.station_tapped = True
            if read.state == StationPanel.MAX:
                logger.info("Confirmed MAX for %s station %s", phase.value, survey.selected)
            flow.observe_station(context, read.state, captured_at,
                                 self._config.strategy.first_station_timeout_seconds)
        if phase == GameplayPhase.FIRST and phase != context.gameplay_phase:
            self._log_first_route(captured_at)
            if read.state != StationPanel.MAX:
                return StationPanelRead()
        if self._defer_first_if_due():
            return StationPanelRead()
        return read

    def _station_panel_failed(self, reason: str) -> State:
        context = self.context
        survey = context.survey
        anchor, camera = context.strategy_anchor, survey.camera_y
        if (self._stop_requested.is_set() or self._defer_first_if_due()
                or anchor is None or survey.selected is None):
            return State.FIND_RED_ICONS
        context.strategy_unknown_panels += 1
        if context.strategy_unknown_panels == 1:
            action = "reacquiring camera"
            context.invalidate_viewport("panel_failed")
        else:
            action = "waiting for station evidence"
            if context.strategy_unknown_panels == 2:  # this station's first wait: start its clock
                survey.panel_wait_started = self._clock()
            survey.panel_wait_pose = (anchor, survey.selected[1] - anchor[1]
                                      if camera is None else camera)
            context.clear_station_target()
            self._recover_stalled_mirror()
        logger.warning("Station %s at %s attempt %d: %s; %s", survey.selected, anchor,
                       context.strategy_unknown_panels, reason, action)
        return State.FIND_RED_ICONS

    def _verify_upgrade_station_round(self) -> tuple[Point, float] | None:
        """One legacy verification round, with threshold relaxation after the first miss."""
        station = self._config.upgrade_station
        base = self._config.thresholds.upgrade_station
        relaxed = base - station.threshold_relaxation
        attempts = max(1, station.verify_search_attempts)
        for attempt in range(attempts):
            threshold = base if attempt == 0 else relaxed
            frame = self._vision.capture(
                max_y=self._config.capture_regions.upgrade_station_search_y
            )
            button = self._vision.find_upgrade_station(frame, threshold).best
            if button is not None and self._is_clickable(button.center):
                return button.center, relaxed
            # v1 doesn't sleep before giving up on the last attempt.
            if attempt < attempts - 1 and not self._sleep(station.verify_search_interval):
                return None
        return None

    def _verify_upgrade_station(self) -> tuple[Point, float] | None:
        """Two fresh checks before holding. Candidate checks cannot spend the available cash;
        legacy mode retains its priming click between rounds."""
        station = self._config.upgrade_station
        if not self._sleep(station.verify_settle_delay):
            return None

        if self._config.strategy.enabled:
            # The CHECK_UNLOCK read that queued this hold can count as the first agreeing read.
            previous: Point | None = (self.context.upgrade_station_pos
                                      if station.verify_reuses_unlock_read else None)
            attempts = max(2, station.verify_search_attempts)
            relaxed = self._config.thresholds.upgrade_station - station.threshold_relaxation
            for attempt in range(attempts):
                frame = self._vision.capture(
                    max_y=self._config.capture_regions.upgrade_station_search_y,
                )
                read = self._read_active_station(frame)
                if self.context.strategy_anchor is None or read.state == StationPanel.MAX:
                    return None
                if read.state == StationPanel.LOCKED:
                    self.context.survey.income_wait = self.context.survey.selected
                    return None
                button = read.upgrade
                if button is not None and self._is_clickable(button.center):
                    if (previous is not None
                            and math.dist(previous, button.center) <= _POPUP_STILL_PX):
                        return button.center, relaxed
                    previous = button.center
                else:
                    previous = None
                if attempt + 1 < attempts and not self._sleep(
                    self._config.strategy.target_observation_interval,
                ):
                    return None
            return None

        first = self._verify_upgrade_station_round()
        if first is None:
            logger.info("Upgrade station was not visible during verification")
            return None

        target, _ = first
        if not self._input.precise_click(*target):
            logger.info("Upgrade station verification click failed at (%s, %s)", *target)
            return None
        if not self._sleep(station.verify_settle_delay):
            return None

        second = self._verify_upgrade_station_round()
        if second is None:
            logger.info("Upgrade station was not visible during verification")
            return None
        return second

    def _station_seen_near(
        self, frame: np.ndarray, threshold: float, position: Point,
    ) -> bool:
        """Check the current frame at the relaxed verification threshold.

        A match is only accepted if it's near `position` (the position we're actually holding).
        Live-verified this matters: at the relaxed threshold, once the real station's popup
        changes to its "MAX" state late in a hold, the template can false-positive match an
        unrelated button elsewhere on screen (observed: the footer's "Boost x12" banner, ~389px
        away, at a confidence around/above the base threshold) — high enough that tightening the
        threshold alone would not reliably exclude it. Rejecting matches far from the held
        position catches this regardless of where the false positive happens to appear, without
        assuming the real popup is confined to any particular screen region."""
        station = self._config.upgrade_station
        tolerance = station.disappear_position_tolerance_px
        region = BoundingBox(
            position[0] - tolerance, position[1] - tolerance,
            position[0] + tolerance + 1, position[1] + tolerance + 1,
        )
        result = self._vision.find_upgrade_station(frame, threshold, search_region=region)
        if result.found and result.best is not None:
            dx = abs(result.best.center[0] - position[0])
            dy = abs(result.best.center[1] - position[1])
            box = result.best.bounding_box
            return (dx <= tolerance and dy <= tolerance and (
                not self._config.strategy.enabled or (
                    box.x_min <= position[0] < box.x_max and box.y_min <= position[1] < box.y_max
                )
            ))
        # A held upgrade resumes when income arrives; grey is not a vanished control.
        if (
            not self._config.strategy.enabled
            or self._vision.station_panel(frame, held_position=position) != StationPanel.LOCKED
        ):
            return False
        # Release before the next stats action; the existing flow opens free worker crates too.
        return not self._vision.stats_icon_seen(frame)

    def _make_disappearance_check(
        self, threshold: float, position: Point, required_misses: int
    ) -> Callable[[], bool]:
        """Requires `required_misses` CONSECUTIVE misses before treating the station as gone —
        debounces a single flaky/transient miss so a real hold isn't cut short by one bad frame."""
        if self._config.strategy.enabled:
            def check_selected() -> bool:
                if not self._device_available():
                    return True
                frame = self._vision.capture(
                    max_y=self._config.capture_regions.upgrade_station_search_y,
                )
                read = self._read_active_station(frame)
                if read.upgrade is None and read.state != StationPanel.LOCKED:
                    return True
                return not self._station_seen_near(frame, threshold, position)

            return check_selected
        misses = 0

        def station_seen() -> bool:
            frame = self._vision.capture(
                max_y=self._config.capture_regions.upgrade_station_search_y,
            )
            return self._station_seen_near(frame, threshold, position)

        def check() -> bool:
            nonlocal misses
            if not self._device_available():
                return True
            gone = not station_seen() and (
                not self._scrcpy_recovery(self._config.scrcpy_recovery.upgrade_delay)
                or not station_seen()
            )
            misses = misses + 1 if gone else 0
            return misses >= max(1, required_misses)

        return check

    def _handle_upgrade_stats(self) -> State:
        # Consumed on every entry, even through the idle-click bail-out below, so it can't go stale.
        from_find = self.context.stats_from_find
        self.context.stats_from_find = False
        # Verified v1 behavior: single-shot, no retry loop and no scrcpy-recovery here. This is
        # also the one state where an idle-click failure does NOT retry itself.
        if not self._click_idle():
            return State.OPEN_BOXES
        frame = self._capture_first_asset_frame(self._config.capture_regions.extended_search_y)
        if self._vision.find_new_level_button(
            frame[: self._config.capture_regions.max_search_y]
        ).found:
            return flow.decide_upgrade_stats(
                self.context, flow.StatsIconObservation(True, False, from_find)
            )
        if (renovation := self._candidate_renovation_footer(frame)) is not None:
            return renovation

        if (station := self._station_opportunity(frame, captured_at=self._asset_captured_at)):
            return station
        stats_seen = self._vision.stats_icon_seen(frame)
        if not stats_seen:
            return flow.decide_upgrade_stats(
                self.context, flow.StatsIconObservation(False, False, from_find)
            )

        targets = self._config.click_targets
        button_clicked = self._input.click(*targets.stats_upgrade_button_pos)
        if button_clicked and self._config.strategy.enabled:
            self.context.clear_station_target()
        if (button_clicked and self._sleep(self._config.flow_timing.state_delay)
                and self._wait_for_stats_panel()):
            # stats_upgrade_pos (290, 310) sits inside the 2-/3-event forbidden zones
            # (ForbiddenZoneConfig.event_zone_options) meant to protect the event banner from
            # stray clicks elsewhere in the flow. By the time we click here the stats panel is
            # already open and covers that banner, so the protection is a false positive for
            # this one call — bypass it rather than shrinking the zones or moving this
            # confirmed-correct click target.
            if self._spam_stats_upgrade():
                self._click_idle()
            else:
                logger.warning("Stats upgrade spam-click failed at %s", targets.stats_upgrade_pos)
        return flow.decide_upgrade_stats(
            self.context, flow.StatsIconObservation(False, True, from_find)
        )

    def _spam_stats_upgrade(self) -> bool:
        """The pinned stats burst. With burst_probe on, a helper thread logs the button patch's mean
        HSV saturation/value (numbers only) every burst_probe_interval, plus once after the last
        tap: when the button stops being affordable is what an early stop would act on.
        ponytail: log-only; the early stop itself waits for a run's numbers."""
        stats = self._config.stats_upgrade
        x, y = self._config.click_targets.stats_upgrade_pos
        samples: list[tuple[int, int, int]] = []
        done = Event()
        probe: Thread | None = None
        if stats.burst_probe and stats.burst_probe_interval > 0:
            started = time.monotonic()
            half_x, half_y = _BURST_PATCH_HALF

            def sample() -> None:
                try:
                    finished = False
                    while True:
                        frame = self._vision.capture(max_y=y + half_y + 1)
                        patch = frame[max(0, y - half_y):y + half_y + 1,
                                      max(0, x - half_x):x + half_x + 1]
                        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                        samples.append((round(1000 * (time.monotonic() - started)),
                                        round(float(hsv[..., 1].mean())),
                                        round(float(hsv[..., 2].mean()))))
                        if finished:
                            return
                        finished = done.wait(stats.burst_probe_interval)
                except Exception:
                    logger.debug("Stats burst probe stopped", exc_info=True)

            probe = Thread(target=sample, name="stats-burst-probe", daemon=True)
            probe.start()
        try:
            return self._input.spam_click_at(
                x, y, stats.click_duration, stats.click_delay,
                down_duration=stats.mouse_down_duration,
                up_duration=stats.mouse_up_duration,
                check_forbidden=False,
            )
        finally:
            done.set()
            if probe is not None:
                probe.join()
                logger.info("Stats burst probe at (%d, %d) ms:S/V %s", x, y,
                            " ".join(f"{ms}:{sat}/{val}" for ms, sat, val in samples) or "-")

    def _wait_for_stats_panel(self) -> bool:
        deadline = self._clock() + self._config.stats_upgrade.panel_ready_timeout
        while (remaining := deadline - self._clock()) > 0:
            if self._stop_requested.is_set():
                return False
            if self._vision.stats_panel_ready(self._vision.capture()):
                return not self._stop_requested.is_set()
            interval = max(0.001, self._config.flow_timing.event_loop_interval)
            if not self._sleep(min(interval, remaining)):
                return False
        logger.warning("Stats panel did not reach its ready position; skipping burst")
        return False

    def _handle_open_boxes(self) -> State:
        if not self._click_idle():
            return State.OPEN_BOXES  # retries this same pass, so the after-scroll flag is kept
        # Consumed only now that the pass is really running (FlowContext.scan_boxes_after_scroll).
        after_scroll = self.context.scan_boxes_after_scroll
        self.context.scan_boxes_after_scroll = False
        box_search_y = self._config.capture_regions.box_search_y
        frame = self._capture_first_asset_frame(box_search_y)
        self._record_box_scan()
        self._update_box_scan_thumbnail(frame)
        new_level = self._vision.find_new_level_button(frame).found
        if new_level:
            logger.info("New level found while opening boxes")
        elif (renovation := self._candidate_renovation_footer(frame)) is not None:
            return renovation
        elif (station := self._station_opportunity(frame, captured_at=self._asset_captured_at)):
            return station

        # These crates come from purchases already made. Station spending is gated earlier.
        boxes = [] if new_level else self._vision.find_boxes(frame)
        if not new_level and not boxes and self._config.scrcpy_recovery.box_rescan and (
            self._scrcpy_recovery(self._config.scrcpy_recovery.box_delay)
        ):
            frame = self._vision.capture(max_y=box_search_y)
            new_level = self._vision.find_new_level_button(frame).found
            if not new_level:
                if (renovation := self._candidate_renovation_footer(frame)) is not None:
                    return renovation
                if (station := self._station_opportunity(frame)) is not None:
                    return station
                boxes = self._vision.find_boxes(frame)
        if new_level:
            return flow.decide_open_boxes(
                self.context,
                self._config.upgrade_station,
                self._config.scroll.max_idle_pass_attempts,
                flow.BoxCycleObservation(True),
            )

        if self._box_scan_needs_recovery(frame, len(boxes)):
            return self._queue_game_recovery()
        opened, renovation = self._open_visible_boxes(boxes, box_search_y)
        if opened:
            logger.info("Opened %s boxes", opened)
        trips = self.context.box_guard_trips
        next_state = flow.decide_open_boxes(
            self.context,
            self._config.upgrade_station,
            self._config.scroll.max_idle_pass_attempts,
            flow.BoxCycleObservation(False, opened, after_scroll),
        )
        if renovation is not None:
            return renovation
        if self.context.box_guard_trips != trips:
            logger.warning(
                "Box loop guard: %s box passes without a scroll or upgrade; forcing a scroll. "
                "Last clicked positions: %s",
                self._config.upgrade_station.max_box_only_passes,
                [(x, y, round(conf, 3)) for x, y, conf in self._recent_box_clicks],
            )
        return next_state

    def _update_box_scan_thumbnail(self, frame: np.ndarray) -> None:
        thumb = _frame_thumbnail(frame)
        previous = self._latest_thumb
        self._scan_delta = None if previous is None else float(np.abs(thumb - previous).mean())
        self._latest_thumb = thumb
        if self._streak_anchor_pending:
            self._streak_anchor_pending = False
            self._streak_thumb = thumb

    def _box_scan_needs_recovery(self, frame: np.ndarray, detected: int) -> bool:
        if self._early_probe_pending:
            self._early_probe_pending = False
            self._log_early_probe(frame, detected)
            # Keep an earlier comparison frame if this scan also triggers the stall probe.
            if self.context.idle_scrolls > 0 and not self._stall_probe_pending:
                self._recent_thumb = _frame_thumbnail(frame)

        if not self._stall_probe_pending:
            return False
        self._stall_probe_pending = False
        self._log_box_near_misses(frame, detected)
        alert_thumb = _frame_thumbnail(frame)
        if self._game_looks_dead(alert_thumb):
            return True
        self._recent_thumb = alert_thumb
        return False

    def _open_visible_boxes(
        self, boxes: list[MatchCandidate], box_search_y: int,
    ) -> tuple[int, State | None]:
        clickable = [box for box in boxes if self._is_clickable(box.center)]
        self.context.box_zone_skips += len(boxes) - len(clickable)
        cap = self._config.box.max_clicks_per_pass
        if cap and len(clickable) > cap:
            # See BoxDetectionConfig.max_clicks_per_pass: not a crate scene, so click nothing. The
            # idle ladder below scrolls on, and idle_scrolls (left alone here) can arm the stall
            # checks.
            self.context.box_floods += 1
            best = sorted(clickable, key=lambda box: -box.confidence)
            logger.warning(
                "Box flood: %d clickable matches > cap %d, none clicked (conf %.3f-%.3f; top: %s)",
                len(clickable),
                cap,
                best[-1].confidence,
                best[0].confidence,
                [(*box.center, round(box.confidence, 3)) for box in best[:3]],
            )
            return 0, None
        opened = 0
        for index, box in enumerate(clickable):
            if index:
                frame = self._vision.capture(max_y=box_search_y)
                if (renovation := self._candidate_renovation_footer(frame)) is not None:
                    return opened, renovation
                if (station := self._station_opportunity(frame)) is not None:
                    return opened, station
                fresh = self._vision.find_boxes(frame)
                refreshed = next((item for item in fresh
                                  if item.bounding_box.iou(box.bounding_box) > 0.2
                                  and self._is_clickable(item.center)), None)
                if refreshed is None:
                    continue
                box = refreshed
            if self._input.click(*box.center):
                opened += 1
                self._recent_box_clicks.append((*box.center, box.confidence))
            else:
                self.context.box_click_fails += 1
        return opened, None

    def _handle_scroll(self) -> State:
        if self._config.strategy.enabled:
            self.context.scan_boxes_after_scroll = True
            return State.OPEN_BOXES
        if not self._click_idle():
            return State.SCROLL
        scroll = self._config.scroll
        distance = round(scroll.pixel_step * scroll.distance_ratio)
        start_x, start_y = self._config.click_targets.scroll_start_pos
        direction = 1 if self.context.oscillation_leg_direction > 0 else -1
        target_y = start_y - distance if direction > 0 else start_y + distance
        logger.info(
            "Oscillating scroll: cycle=%s direction=%s",
            self.context.oscillation_cycle_index,
            "down" if direction > 0 else "up",
        )
        moved = self._input.drag(start_x, start_y, start_x, target_y, duration=scroll.duration)
        if moved:
            self.context.invalidate_viewport("legacy_scroll")
            self.context.advance_oscillation(scroll.increment_step, scroll.max_cycles)
            moved = self._sleep(scroll.post_scroll_settle) and self._sleep(scroll.interval_pause)
        next_state = flow.decide_scroll(self.context, moved)
        if moved:  # decide_scroll only advances the idle streak on a landed scroll
            self._maybe_alert_stall()
        return next_state

    def _perform_new_level_verification_scroll(self) -> bool:
        """Restored from v1 (73f5db0/eccd810): one mouse-drag "scroll" gesture used solely to
        force a fresh render before re-scanning for the new-level red icon. Reuses the shared
        scroll_start_pos origin; distance/duration/settle timing are dedicated to this step on
        LevelTransitionConfig, independent of the oscillating ScrollConfig used by _handle_scroll.
        """
        level = self._config.level_transition
        start_x, start_y = self._config.click_targets.scroll_start_pos
        # Dragging from start_y to start_y - distance scrolls the CONTENT DOWN (finger moves up).
        target_y = start_y - level.verification_scroll_distance
        # A rejected drag can still have moved the camera before input was interrupted.
        self.context.invalidate_viewport("nl_verify_scroll")
        if not self._input.drag(
            start_x, start_y, start_x, target_y, duration=level.verification_scroll_duration
        ):
            return False
        if not self._sleep(level.verification_scroll_settle_delay):
            return False
        return self._sleep(level.verification_scroll_interval_pause)

    def _handle_check_new_level(self) -> State:
        # Verified v1 behavior: no attempt caps and no scrcpy-recovery here — a verify miss resets
        # immediately (single-shot), and the click-retry tail is an unbounded, watchdog-only loop.
        if self.context.nl_first_mark is None:  # every sighting routes here; first one per level
            self.context.nl_first_mark = self._level_mark()
        if not self._click_idle():
            return State.CHECK_NEW_LEVEL
        if not self._sleep(self._config.flow_timing.focus_settle_delay):
            return State.CHECK_NEW_LEVEL

        candidate_checked_open = False
        if not self.context.new_level_red_icon_verified:
            if not self._perform_new_level_verification_scroll():
                logger.warning("Failed to perform verification scroll for new level red icon")
                return flow.decide_check_new_level(
                    self.context,
                    flow.NewLevelVerificationObservation(False, None, None, scroll_succeeded=False),
                )
            if self._config.strategy.enabled:
                frame = self._vision.capture()
                if self._vision.restaurant_start(frame):
                    return State.TRANSITION_LEVEL
                candidate_checked_open = True
                verified = self._vision.new_level_icon_seen(
                    frame[: self._config.capture_regions.extended_search_y]
                )
            else:
                frame = self._vision.capture(max_y=self._config.capture_regions.extended_search_y)
                _, verified, _ = self._vision.split_red_icons(self._vision.find_red_icons(frame))
            if not verified:
                return flow.decide_check_new_level(
                    self.context, flow.NewLevelVerificationObservation(False, None, None)
                )

        targets = self._config.click_targets
        level = self._config.level_transition
        # An Open dialog belongs to a restaurant already reached, including at startup.
        if not candidate_checked_open and self._vision.restaurant_start(self._vision.capture()):
            return State.TRANSITION_LEVEL
        button_ok = self._input.click(*targets.new_level_button_pos)
        if button_ok and not self._sleep(level.confirmation_delay):
            return State.CHECK_NEW_LEVEL
        transition_ok: bool | None = None
        if button_ok:
            transition_ok = self._input.click(*targets.level_transition_pos)
            if transition_ok:
                self._sleep(level.secondary_settle_delay)
        next_state = flow.decide_check_new_level(
            self.context,
            flow.NewLevelVerificationObservation(True, button_ok, transition_ok),
        )
        if next_state == State.CONFIRM_RESTAURANT:
            self.context.nl_route = "footer"
            self.context.transition_pending = True
            self.context.transition_departed = True  # footer verified; Open absent before action
            self.context.transition_confirmations = 0
            self.context.transition_started = self._clock()
            if self._progress is not None:
                self._progress.transition_attempt()
            logger.info("Restaurant transition attempted; awaiting visual confirmation")
        return next_state

    def _handle_transition_level(self) -> State:
        level = self._config.level_transition
        attempt = self.context.state_attempt
        # Preserve the visible dialog. Focus and forbidden-zone checks remain in the input layer.
        # v1 captures at max_search_y for this state's search loop, not extended_search_y.
        frame = self._vision.capture(max_y=self._config.capture_regions.max_search_y)
        result = self._vision.find_new_level_button(frame)
        # No forbidden-zone pre-gate: like v1, a forbidden match is handed to click(), which
        # rejects it, and the failed click routes to CHECK_NEW_LEVEL.
        if result.best is None:
            # v1 doesn't sleep before giving up on the last attempt.
            if attempt < level.search_attempts:
                self._sleep(level.search_interval)
            return flow.decide_transition_level(
                self.context, level, flow.TransitionLevelObservation(False, attempt, None)
            )
        # v1 logs this too. Here it also records where the Open button really is and how sure the
        # match was (the early probe compares a stuck screen's best match with it).
        logger.info(
            "New level button found at %s conf=%.3f on attempt %d",
            result.best.center,
            result.best.confidence,
            attempt,
        )
        fresh_restaurant = self._config.strategy.enabled and self._vision.restaurant_start(frame)
        open_layouts = self._vision.open_station_layouts(frame) if fresh_restaurant else ()
        clicked = self._input.click(*result.best.center)
        if clicked:
            if fresh_restaurant:
                self.context.reset_restaurant()
                self.context.survey.open_layouts = open_layouts
                self._strategy_top_frame = self._strategy_target_frame = None
                self.context.strategy_fresh_entry = _VIEWPORT_FRESH_ENTRY_PROBES
            self._sleep(level.settle_delay)
        next_state = flow.decide_transition_level(
            self.context, level, flow.TransitionLevelObservation(True, attempt, clicked)
        )
        if next_state == State.WAIT_FOR_UNLOCK:
            self.context.nl_route = "open"  # the Open-button route; see _end_unlock_sequence
        return next_state

    def _handle_wait_for_unlock(self) -> State:
        if self._config.strategy.enabled:
            # The opening dialog can leave a station card visible. Select FIRST at the top
            # before the normal station handler authenticates and spends on its Unlock.
            self._end_unlock_sequence(completed=False)
            return State.OPEN_BOXES
        level = self._config.level_transition
        # Only the first try of a sequence is timed: the dialog is already up on the retries.
        settle = (
            self._settle_and_time_unlock
            if self.context.wait_for_unlock_attempts == 0
            else self._sleep
        )
        if not settle(self._config.flow_timing.focus_settle_delay):
            return State.WAIT_FOR_UNLOCK
        # v1 captures the full window height here (no max_y limit) — distinct from CHECK_UNLOCK,
        # which uses the same "unlock" template against a max_search_y-limited frame.
        frame = self._vision.capture()
        result = self._vision.find_unlock_button(frame)
        if result.best is None or not self._is_clickable(result.best.center):
            # The gate found nothing. Whether that is a greyed-out button (a raw match just under
            # the gate, so more tries cannot help) decides if the retries are worth their ~1.3 s.
            # One match only: it also feeds the miss line below.
            seen = None
            if result.best is None and level.greyed_unlock_early_out:
                seen = self._vision.unlock_near_miss(frame)
            greyed = seen is not None and seen.confidence >= level.greyed_unlock_min_conf
            if not greyed:
                self._sleep(level.unlock_search_interval)
            cut_short = greyed and self.context.wait_for_unlock_attempts + 1 < (
                level.unlock_search_attempts
            )
            missed = flow.decide_wait_for_unlock(
                self.context, level, flow.WaitForUnlockObservation(False, None, greyed)
            )
            if missed != State.WAIT_FOR_UNLOCK:  # attempts exhausted: back to the economy loop
                self.context.nl_greyed_exits += cut_short
                self._note_unlock_miss(frame, seen)
                self._end_unlock_sequence(completed=False)
            return (State.OPEN_BOXES
                    if missed == State.FIND_RED_ICONS and self.context.strategy_fresh_entry
                    else missed)

        clicked = self._input.click(*result.best.center)
        next_state = flow.decide_wait_for_unlock(
            self.context, level, flow.WaitForUnlockObservation(True, clicked)
        )
        if clicked:
            self._sleep(level.unlock_settle_delay)
        if next_state != State.WAIT_FOR_UNLOCK:
            if not clicked:
                self._note_unlock_miss(frame)
            self._end_unlock_sequence(completed=False)
        return (State.OPEN_BOXES
                if next_state == State.FIND_RED_ICONS and self.context.strategy_fresh_entry
                else next_state)

    def _handle_city_arrival(self, frame: np.ndarray) -> bool:
        city = self._vision.city_arrival(frame)
        if city:
            if self._progress is not None and not self.context.city_seen:
                self._progress.city_boundary()
            result = self._vision.find_city_continue(frame)
            if result.best is not None and self._input.click(*result.best.center):
                self.context.strategy_fresh_entry = (
                    _VIEWPORT_FRESH_ENTRY_PROBES if self._config.strategy.enabled else 0
                )
                self._sleep(self._config.level_transition.settle_delay)
        self.context.city_seen = city
        return city

    def _handle_confirm_restaurant(self) -> State:
        frame = self._vision.capture()
        if self._progress is not None:
            self._progress.checkpoint(boost=self._vision.boost_level(frame))
        city = self._handle_city_arrival(frame)
        if flow.confirm_restaurant(self.context, not city and self._vision.restaurant_start(frame)):
            self._strategy_top_frame = self._strategy_target_frame = None
            if self._config.strategy.enabled:
                self.context.survey.open_layouts = self._vision.open_station_layouts(frame)
            self.context.strategy_fresh_entry = (
                _VIEWPORT_FRESH_ENTRY_PROBES if self._config.strategy.enabled else 0
            )
            if self._progress is not None:
                self._progress.confirm_transition()
            self._report_level_completion()
            self._end_unlock_sequence(completed=True)
            return State.FIND_RED_ICONS
        if self._clock() - self.context.transition_started >= (
            self._config.level_transition.confirmation_timeout
        ):
            logger.warning("Restaurant transition unconfirmed; no completion credited")
            self.context.transition_pending = False
            if self._progress is not None:
                self._progress.cancel_transition()
            self._end_unlock_sequence(completed=False)
            return State.FIND_RED_ICONS
        self._sleep(self._config.level_transition.unlock_search_interval)
        return State.CONFIRM_RESTAURANT

    def _station_scroll_dy(
        self, before: np.ndarray, landing: np.ndarray,
        intermediate: list[np.ndarray], direction: int,
    ) -> int | None:
        """Measure scenery motion, using a sampled frame if the endpoints lack overlap."""
        direct = self._vision.station_pan(before, landing)
        if direct is not None and direction * direct[1] < 0:
            return direct[1]
        for middle in intermediate:
            if np.array_equal(before, middle) or np.array_equal(middle, landing):
                continue
            first = self._vision.station_pan(before, middle)
            if first is None or direction * first[1] >= 0:
                continue
            second = self._vision.station_pan(middle, landing)
            if second is not None and direction * second[1] < 0:
                return first[1] + second[1]
        return None

    def _strategy_scroll(
        self, direction: int, before: np.ndarray,
    ) -> tuple[bool, np.ndarray, np.ndarray, list[MatchCandidate]] | None:
        """Return the still landing pair. Only an unchanged full-size drag can prove an edge."""
        if self.context.strategy_scroll_attempts >= self._config.strategy.viewport_limit:
            raise _ViewportError("Station viewport search limit reached; recalibrate localization")
        self.context.strategy_scroll_attempts += 1
        scroll = self._config.scroll
        x, y = self._config.click_targets.scroll_start_pos
        survey = self.context.survey
        camera_y = survey.camera_y
        reference = self._strategy_target_frame
        if (camera_y is not None and reference is not None
                and not self._vision.station_view_still(reference, before)):
            camera_y = None
        drag_dy = -direction * round(scroll.pixel_step * scroll.distance_ratio)
        stationary = self.context.strategy_stationary_count
        self.context.invalidate_viewport("scroll_gesture")
        self._strategy_target_frame = None
        moved = self._input.drag(x, y, x, y + drag_dy, duration=scroll.duration)
        if not moved:
            return None
        self.context.strategy_scrolls += 1
        logger.info("Station scroll %s (mouse drag %s, dy=%+d px, duration=%s s): %s/%s gestures",
                    "down" if direction > 0 else "up", "up" if direction > 0 else "down",
                    drag_dy, scroll.duration,
                    self.context.strategy_scroll_attempts, self._config.strategy.viewport_limit)
        interval = self._config.strategy.target_observation_interval
        # A frozen mirror can repeat the pre-drag view before the gesture becomes visible.
        edge_delay = (scroll.post_scroll_settle + scroll.interval_pause
                      + interval * (1 if scroll.interval_pause >= interval else 2))
        released = sampled_at = self._clock()
        previous = copy(self._vision.capture())
        intermediate: list[np.ndarray] = []
        # A second unchanged upward drag can localize this very pair at the top.
        can_localize = (camera_y is not None or
                        (direction < 0 and stationary + 1 >= _VIEWPORT_REQUIRED_STILL_SAMPLES))
        detect_arrows = self._station_arrows if can_localize else self._vision.station_arrows
        arrows = detect_arrows(previous)
        still_samples = live_samples = 0
        previous_elapsed = 0.
        edge_samples = 0
        edge_start = scroll.post_scroll_settle + (
            scroll.interval_pause if scroll.interval_pause < interval else 0.
        )
        samples = max(
            _VIEWPORT_MAX_SETTLE_SAMPLES,
            math.ceil(_VIEWPORT_MAX_SETTLE_SAMPLES * scroll.post_scroll_settle / interval),
        )
        for tick in range(1, math.ceil(edge_delay / interval) + samples + 1):
            if not self._sleep(max(0., interval - (self._clock() - sampled_at))):
                return None
            current = self._vision.capture()
            sampled_at = self._clock()
            still_samples = (still_samples + 1
                             if self._vision.viewport_still(previous, current) is True else 0)
            repeated = np.array_equal(previous, current)
            live_samples = live_samples + 1 if still_samples and not repeated else 0
            current_arrows = arrows
            if not repeated:
                if camera_y is not None:
                    intermediate.append(previous)
                current_arrows = detect_arrows(current)
            confirmed = (flow.confirmed_station_targets(arrows, current_arrows)
                         if can_localize and still_samples else [])
            elapsed = max(tick * interval, sampled_at - released)
            edge_samples = (edge_samples + 1
                            if still_samples and previous_elapsed >= edge_start else 0)
            previous_elapsed = elapsed
            calibrated = elapsed >= edge_delay and edge_samples >= _VIEWPORT_REQUIRED_STILL_SAMPLES
            early = bool(confirmed) and live_samples >= _VIEWPORT_REQUIRED_STILL_SAMPLES
            if still_samples >= _VIEWPORT_REQUIRED_STILL_SAMPLES and (calibrated or early):
                still = self._vision.viewport_still(before, current)
                shift_y = (self._station_scroll_dy(before, current, intermediate, direction)
                           if still is not True and camera_y is not None else None)
                if not calibrated and (still is not False or shift_y is None):
                    previous, arrows = copy(current), current_arrows
                    continue
                self.context.stats_from_find = True
                self.context.scan_boxes_after_scroll = True
                if still is True:
                    survey.camera_y = camera_y
                    self.context.strategy_stationary_count = stationary
                elif camera_y is not None and shift_y is not None:
                    survey.camera_y = max(0, camera_y - shift_y)
                self.context.strategy_seek = survey.camera_y is None
                return still is not True, previous, current, confirmed
            previous, arrows = copy(current), current_arrows
        raise _ViewportError("Station viewport did not settle; recalibrate scroll pauses")

    def _handle_strategy_find(self, frame: np.ndarray) -> State:
        context = self.context
        if context.survey.panel_wait_pose is not None:
            self._strategy_health_thumb = None  # a bounded wait is not a stall; restart liveness
            ready = self._wait_for_station_panel(frame, context.survey.panel_wait_pose)
            return State.FIND_RED_ICONS if self._defer_first_if_due() else ready
        thumb = _frame_thumbnail(frame)
        previous = self._strategy_health_thumb
        now = self._clock()
        changed = previous is None or float(np.abs(thumb - previous).mean()) >= (
            self._config.game_recovery.static_recent_delta
        )
        if changed:
            self._strategy_alive_at = now
            self._strategy_health_thumb = thumb
        elif (now - self._strategy_alive_at >= self._config.game_recovery.stale_after_seconds
                and self._config.game_recovery.enabled):
            return self._queue_game_recovery()
        if context.strategy_waiting_liveness:
            if changed:
                self._arm_resume("viewport activity returned; retry localization")
                self.stop()
            else:
                self._sleep(self._config.scroll.post_scroll_settle)
            return State.FIND_RED_ICONS
        try:
            return self._strategy_locate(frame)
        except _ViewportError as exc:
            if not self._config.game_recovery.enabled:
                raise
            if self._recover_stalled_mirror():
                return State.FIND_RED_ICONS
            fresh = _frame_thumbnail(self._vision.capture())
            if float(np.abs(fresh - thumb).mean()) >= (
                self._config.game_recovery.static_recent_delta
            ):
                raise
            context.strategy_waiting_liveness = True
            context.invalidate_viewport("liveness_wait")
            if self._progress is not None:
                self._progress.checkpoint("recovery")
            logger.warning("%s; suspending input while checking screen liveness", exc)
            return State.FIND_RED_ICONS

    def _wait_for_station_panel(self, frame: np.ndarray, pose: tuple[Point, int]) -> State:
        """Resume on an owned card or a newly observed position for the same world station; the
        unchanged position only once a re-tap is due, and re-survey the restaurant at the limit."""
        context = self.context
        survey = context.survey
        strategy = self._config.strategy
        if not self._sleep(strategy.target_observation_interval):
            return State.FIND_RED_ICONS
        now = self._clock()
        if survey.panel_wait_started is None:
            survey.panel_wait_started = now
        waited = now - survey.panel_wait_started
        if waited >= strategy.panel_wait_limit_seconds:
            # ponytail: a station that never opens repeats this re-survey every ~2.5 min; upgrade
            # to counting consecutive limits and relaunching the game if the log ever shows it.
            logger.warning("Station %s showed no panel for %.1f s after %d attempts; "
                           "re-surveying the restaurant", survey.selected, waited,
                           context.strategy_unknown_panels)
            context.reset_restaurant()
            self._strategy_top_frame = self._strategy_target_frame = None
            return State.FIND_RED_ICONS
        # Re-taps of the unchanged spot are spaced one dwell apart across this station's failures.
        retap = waited >= strategy.panel_retap_seconds * (context.strategy_unknown_panels - 1)
        reference = self._strategy_target_frame
        if reference is None or survey.selected is None:
            return State.FIND_RED_ICONS
        anchor, camera = pose
        shift = (0, 0) if self._vision.station_view_still(reference, frame) else (
            self._vision.station_pan(reference, frame)
        )
        if shift is None:
            return State.FIND_RED_ICONS
        projected = (anchor[0] + shift[0], anchor[1] + shift[1])
        camera -= shift[1]
        if self._vision.station_panel_bounds(frame) is not None:
            survey.camera_y = camera
            context.strategy_anchor, context.target_viewport = projected, context.viewport
            if shift != (0, 0):
                self._strategy_target_frame = frame.copy()
            read = self._read_active_station(frame, self._asset_captured_at)
            if read.state == StationPanel.MAX or survey.panel_wait_pose is None:
                return State.FIND_RED_ICONS
            if read.state == StationPanel.LOCKED:
                return self._station_income_wait()
            if (read.upgrade is not None
                    or (read.unlock is not None and not survey.cash_unlock_sent)):
                survey.panel_wait_pose = None
                logger.info("Station %s resumed from its attached card", survey.selected)
                return State.CHECK_UNLOCK
            self._strategy_target_frame = reference
            context.clear_station_target()
            return State.FIND_RED_ICONS

        tolerance = self._config.red_icon.fast_min_distance

        def changed_targets(view: np.ndarray) -> list[MatchCandidate]:
            candidates = []
            for target in self._strategy_targets(view):
                x, y = target.center
                if ((not retap and math.dist(anchor, target.center) <= _POPUP_STILL_PX)
                        or math.dist(projected, target.center) >= tolerance):
                    continue
                nearby = [world for world in survey.stations
                          if math.dist((x, y + camera), world) < tolerance]
                if nearby == [survey.selected]:
                    candidates.append(target)
            return candidates

        seen = changed_targets(frame)
        if not seen or not self._sleep(self._config.strategy.target_observation_interval):
            return State.FIND_RED_ICONS
        fresh = self._vision.capture()[:frame.shape[0]]
        if (interrupted := self._station_screen_interrupt(fresh)) is not None:
            return interrupted
        if self._vision.viewport_still(frame, fresh) is not True:
            return State.FIND_RED_ICONS
        confirmed = flow.confirmed_station_targets(seen, changed_targets(fresh))
        if len(confirmed) == 1 and not self._defer_first_if_due():
            if math.dist(anchor, confirmed[0].center) <= _POPUP_STILL_PX:
                logger.info("Station %s unchanged after %.1f s; re-tapping",
                            survey.selected, waited)
            survey.camera_y = camera
            survey.panel_wait_pose = None
            if (queued := self._queue_station(confirmed[0])) is not None:
                self._strategy_target_frame = fresh.copy()
                return queued
            survey.panel_wait_pose = pose
        return State.FIND_RED_ICONS

    def _strategy_targets(self, frame: np.ndarray) -> list[MatchCandidate]:
        targets = [target for target in self._vision.station_targets(frame)
                   if target.template_name.startswith("stationBuilt")
                   or self._is_clickable(target.center)]
        for target in self._vision.positional_station_targets(frame):
            in_event_area = any(zone.contains(*target.center) for zone in
                                self._config.forbidden_zones.event_zone_options.values())
            if (self._is_clickable(target.center) or in_event_area) and not any(
                math.dist(target.center, known.center) < self._config.red_icon.fast_min_distance
                for known in targets
            ):
                targets.append(target)
        return targets

    def _station_arrows(self, frame: np.ndarray) -> list[MatchCandidate]:
        dx, dy = self._config.red_icon.offset
        return [arrow for arrow in self._vision.station_arrows(frame)
                if self._is_clickable(arrow.center)
                and self._is_clickable((arrow.center[0] - dx, arrow.center[1] - dy))]

    def _dismiss_station_panel(self, frame: np.ndarray) -> np.ndarray | None:
        previous_panel: BoundingBox | None = None
        for _ in range(_VIEWPORT_MAX_PANEL_DISMISSALS):
            panel = self._vision.station_panel_bounds(frame)
            if panel is None:
                return frame
            # An outside tap can select a different station instead of clearing the overlay.
            persistent = (
                previous_panel is not None and previous_panel.iou(panel) >= _VIEWPORT_SAME_PANEL_IOU
            )
            if not self._click_idle(panel, alternate=persistent):
                if (self.context.state_attempt >= self._config.upgrade_station.search_attempts
                        and not self._stop_requested.is_set()
                        and self._input.is_target_foreground()):
                    raise ObservationError("No safe dismissal input before viewport localization")
                return None
            self.context.clear_station_target()
            if not self._sleep(self._config.scrcpy_recovery.action_settle_delay):
                return None
            previous_panel = panel
            frame = self._vision.capture()
            if self._vision.station_panel_bounds(frame) is None:
                if not self._sleep(self._config.scrcpy_recovery.action_settle_delay):
                    return None
                frame = self._vision.capture()
        if self._vision.station_panel_bounds(frame) is not None:
            raise _ViewportError("Station panel did not close before viewport localization")
        return frame

    def _station_screen_interrupt(self, frame: np.ndarray) -> State | None:
        if (self._vision.station_panel_bounds(frame) is not None
                or self._vision.find_close_buttons(frame)):
            return State.FIND_RED_ICONS
        if self._vision.find_new_level_button(
            frame[:self._config.capture_regions.max_search_y],
        ).found:
            return State.TRANSITION_LEVEL
        return self._candidate_renovation_footer(frame)

    def _observe_station_targets(
        self, frame: np.ndarray, initial: list[MatchCandidate] | None = None, *,
        arrows_only: bool = False, captured_at: float | None = None,
    ) -> tuple[np.ndarray, list[MatchCandidate]] | State | None:
        frame = frame.copy()
        sampled_at = self._clock() if captured_at is None else captured_at
        detect = self._station_arrows if arrows_only else self._strategy_targets
        previous = detect(frame) if initial is None else initial
        for _ in range(2):
            interval = self._config.strategy.target_observation_interval
            remaining = interval - (self._clock() - sampled_at)
            if not self._sleep(max(0.0, remaining)):
                return None
            fresh = self._vision.capture()[:frame.shape[0]]
            sampled_at = self._clock()
            if (interrupted := self._station_screen_interrupt(fresh)) is not None:
                self.context.clear_station_target()
                return interrupted
            if self._vision.viewport_still(frame, fresh) is not True:
                self.context.invalidate_viewport("observe_moved")
                return None
            current = detect(fresh)
            confirmed = flow.confirmed_station_targets(previous, current)
            if len(confirmed) == len(current):
                break
            if (confirmed and self._station_choice_pinned()
                    and (queued := self._queue_observed_station(fresh, confirmed))):
                return queued
            frame, previous = fresh.copy(), current
        return fresh, confirmed

    def _station_choice_pinned(self) -> bool:
        context = self.context
        if context.gameplay_phase == GameplayPhase.FIRST:
            return context.survey.first is not None
        return context.survey.selected is not None and context.gameplay_phase != GameplayPhase.LAST

    def _station_opportunity(
        self, frame: np.ndarray, *, survey: bool = False, previous: np.ndarray | None = None,
        confirmed: list[MatchCandidate] | None = None, captured_at: float | None = None,
    ) -> State | None:
        """Queue only a visible, eligible station. Maintenance probes never initiate a drag."""
        context = self.context
        if (not self._config.strategy.enabled or context.survey.camera_y is None
                or context.strategy_waiting_liveness):
            return None
        if captured_at is None:
            captured_at = self._clock()
        self._defer_first_if_due()
        route = context.survey
        pinned = self._station_choice_pinned()
        candidates: list[MatchCandidate] = []
        if not survey:
            if (route.income_wait is not None and route.income_wait == route.selected
                    and (pinned or self._vision.station_panel_bounds(frame) is not None)):
                return None
            candidates = self._station_arrows(frame)
            if not candidates:
                return None
            # A newly chosen endpoint can rank behind a visible arrowless station.
            survey = not pinned
        reference = self._strategy_target_frame
        if reference is None or not np.array_equal(reference, frame):
            if (interrupted := self._station_screen_interrupt(frame)) is not None:
                context.clear_station_target()
                return interrupted
            if reference is not None and not self._vision.station_view_still(reference, frame):
                context.invalidate_viewport("opportunity_moved")
                return State.FIND_RED_ICONS
        if survey:
            candidates = self._strategy_targets(frame)
            if not candidates:
                self._strategy_target_frame = frame.copy()
                return None
        if previous is not None:
            matches = (candidates if np.array_equal(previous, frame)
                       else flow.confirmed_station_targets(confirmed or [], candidates))
            if len(matches) < len(candidates):
                if (pinned and confirmed
                        and (queued := self._queue_observed_station(frame, confirmed)) is not None):
                    return queued
                matches = flow.confirmed_station_targets(
                    self._strategy_targets(previous), candidates,
                )
            if matches and (pinned or len(matches) == len(candidates)):
                queued = self._queue_observed_station(frame, matches)
                if queued is not None or len(matches) == len(candidates):
                    return queued
        observed = self._observe_station_targets(
            frame, candidates, arrows_only=not survey, captured_at=captured_at,
        )
        if observed is None:
            return State.FIND_RED_ICONS
        if isinstance(observed, State):
            return observed
        return self._queue_observed_station(*observed)

    def _queue_observed_station(
        self, frame: np.ndarray, candidates: list[MatchCandidate],
    ) -> State | None:
        selected, target = self._register_station_view(frame, candidates)
        if selected is None or selected == self.context.survey.income_wait:
            return None
        return self._queue_station(target)

    def _register_station_view(
        self, frame: np.ndarray, candidates: list[MatchCandidate],
    ) -> tuple[Point | None, MatchCandidate | None]:
        context = self.context
        self._defer_first_if_due()
        tolerance = self._config.red_icon.fast_min_distance
        visible = flow.register_station_view(context, candidates, tolerance)
        selected = flow.select_station(context, tolerance)
        self._strategy_target_frame = frame.copy()
        return selected, visible.get(selected) if selected is not None else None

    def _strategy_sweep_direction(self) -> int:
        context = self.context
        remaining = context.strategy_scrolls
        scroll = self._config.scroll
        for cycle in range(1, scroll.max_cycles + 1):
            for direction in (1, -1):
                leg_length = cycle * scroll.increment_step
                if remaining < leg_length:
                    return direction
                remaining -= leg_length
        # A final moving gesture can reach an edge without proving it stationary. Preserve
        # both original cycles, then allow one largest-leg approach plus two edge checks.
        if remaining < scroll.max_cycles * scroll.increment_step + 2:
            return -1
        raise _ViewportError("Station search exhausted the configured down/up sweep")

    def _seek_station_edge(self, visible_target: bool = False) -> State | None:
        """Establish a common top for this restaurant and reacquire it after lost overlap."""
        context = self.context
        fresh_top = (context.strategy_fresh_entry > 0 and self._strategy_top_frame is None
                     and not self._config.strategy.camera_edge_checks_first)
        if fresh_top or context.strategy_stationary_count >= _VIEWPORT_REQUIRED_STILL_SAMPLES:
            context.strategy_fresh_entry = 0
            context.survey.camera_y = 0
            context.strategy_seek = False
            if self._strategy_top_frame is None:
                context.reset_station_scrolls()
            else:
                context.strategy_stationary_count = context.strategy_scrolls = 0
            return None
        direction = (-1 if self._strategy_top_frame is not None or context.strategy_stationary_count
                     else self._strategy_sweep_direction())
        return self._move_station_camera(direction, prove_edge=direction < 0)

    def _move_station_camera(self, direction: int, *, prove_edge: bool = False) -> State:
        context = self.context
        before = copy(self._vision.capture())
        if context.survey.camera_y is not None:
            surveyed = self._strategy_target_frame
            if surveyed is None or not np.array_equal(surveyed, before):
                if (station := self._station_opportunity(
                    before, survey=True, previous=surveyed,
                )) is not None:
                    return station
                # A full survey takes longer than a mirror frame. Check again before input.
                before = copy(self._vision.capture())
            if (interrupted := self._station_screen_interrupt(before)) is not None:
                context.clear_station_target()
                return interrupted
            if (station := self._station_opportunity(before)) is not None:
                return station
        landing = self._strategy_scroll(direction, before)
        if landing is None:
            return State.FIND_RED_ICONS
        moved, previous, frame, arrows = landing
        if prove_edge and not moved and (direction < 0 or context.survey.camera_y is not None):
            context.strategy_stationary_count += 1
            if (direction > 0
                    and context.strategy_stationary_count >= _VIEWPORT_REQUIRED_STILL_SAMPLES):
                context.survey.bottom_verified = True
                context.strategy_stationary_count = 0
        else:
            context.strategy_stationary_count = 0
        if (direction < 0 and context.survey.camera_y is None
                and context.strategy_stationary_count >= _VIEWPORT_REQUIRED_STILL_SAMPLES):
            if (interrupted := self._station_screen_interrupt(frame)) is not None:
                context.invalidate_viewport("top_interrupt")
                return interrupted
            self._seek_station_edge()
            self._remember_station_top(frame)
        if (station := self._station_opportunity(
            frame, survey=True, previous=previous, confirmed=arrows,
        )) is not None:
            return station
        return State.UPGRADE_STATS

    def _remember_station_top(self, frame: np.ndarray) -> None:
        if self._strategy_top_frame is not None and not self._vision.station_view_still(
            self._strategy_top_frame, frame,
        ):
            self.context.invalidate_viewport("top_mismatch")
            raise _ViewportError("Cannot reacquire the original restaurant top")
        self._strategy_top_frame = frame.copy()

    def _strategy_locate(self, frame: np.ndarray) -> State:
        context = self.context
        self._defer_first_if_due()
        context.survey.income_wait = None
        ready = self._dismiss_station_panel(frame)
        if ready is None:
            return State.FIND_RED_ICONS
        if ready is not frame and (renovation := self._candidate_renovation_footer(ready)):
            return renovation
        survey = context.survey
        reference = self._strategy_target_frame
        if (survey.camera_y is not None and reference is not None
                and not self._vision.station_view_still(reference, ready)):
            context.invalidate_viewport("locate_moved")
        if survey.camera_y is None:
            seek = self._seek_station_edge()
            if seek is not None:
                return seek
            self._remember_station_top(ready)

        observed = self._observe_station_targets(ready)
        if observed is None:
            return State.FIND_RED_ICONS
        if isinstance(observed, State):
            return observed
        selected, target = self._register_station_view(*observed)
        if selected is None:
            if not survey.bottom_verified:
                return self._move_station_camera(1, prove_edge=True)
            if not survey.stations:
                raise _ViewportError("No station confirmed between camera edges")
            if (context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE
                    and not survey.reverse_refresh_used):
                survey.reverse_refresh_used = True
                survey.bottom_verified = False
                context.invalidate_viewport("reverse_refresh")
                context.reset_station_scrolls()
                return State.FIND_RED_ICONS
            context.stats_from_find = True
            return State.UPGRADE_STATS

        return self._locate_selected_station(selected, target)

    def _locate_selected_station(self, selected: Point, target: MatchCandidate | None) -> State:
        context = self.context
        survey = context.survey
        if (target is None and selected in survey.authenticated
                and context.target_viewport == context.viewport and context.red_icons):
            # The same unmoved station may lose its arrow when cash runs out.
            target = context.red_icons[0]
        if target is None and survey.camera_y is not None:
            # A surveyed footprint can lose its arrow before its first visit.
            x, y = selected[0], selected[1] - survey.camera_y
            if 100 <= y < self._config.capture_regions.max_search_y and self._is_clickable((x, y)):
                target = MatchCandidate("registeredStation", 1.0, (x, y),
                                        BoundingBox(x, y, x + 1, y + 1))
        if (queued := self._queue_station(target)) is not None:
            return queued
        if target is not None and survey.camera_y and target.center[1] < _MIN_STATION_TARGET_Y:
            # A full Level panel needs room above its station, outside the HUD.
            return self._move_station_camera(-1)
        if survey.camera_y is None:
            return State.FIND_RED_ICONS
        projected_y = selected[1] - survey.camera_y
        direction = 1 if projected_y > self._config.window.height // 2 else -1
        return self._move_station_camera(direction)

    def _queue_station(self, target: MatchCandidate | None) -> State | None:
        context = self.context
        if (context.survey.panel_wait_pose is not None
                or target is None or not self._is_clickable(target.center)
                or (context.survey.camera_y and target.center[1] < _MIN_STATION_TARGET_Y)):
            return None
        context.strategy_anchor = target.center
        context.target_viewport = context.viewport
        context.red_icons = [target]
        context.current_red_icon_index = 0
        context.station_tapped = False
        context.stats_from_find = context.scan_boxes_after_scroll = False
        context.reset_station_scrolls()
        logger.info("Selected %s station %s at screen %s (tap queued)",
                    context.gameplay_phase.value, context.survey.selected, target.center)
        return State.CLICK_RED_ICON

    def _end_unlock_sequence(self, *, completed: bool) -> None:
        """One New Level attempt is over, completed or given up: tally it against the way it was
        entered (footer badge or Open button, set by the handler that sent it to WAIT_FOR_UNLOCK).
        """
        context = self.context
        route = context.nl_route or "other"
        context.nl_route = None
        context.nl_attempts[route] = context.nl_attempts.get(route, 0) + 1
        if completed:
            context.nl_done[route] = context.nl_done.get(route, 0) + 1

    def _note_unlock_miss(
        self, frame: np.ndarray, best: TemplateExplanation | None = None
    ) -> None:
        self.context.nl_unlock_miss += 1
        # best_conf = the raw best `unlock` match, threshold not applied: low = nothing like the
        # button on screen, 0.85-0.90 = the button there but greyed out (cash or a requirement is
        # short). via = the way in (footer badge or Open button). Diagnostics only.
        if best is None:
            best = self._vision.unlock_near_miss(frame)
        logger.info(
            "New level: unlock button not found (miss %d, levels=%d, best_conf=%s) via=%s",
            self.context.nl_unlock_miss,
            self.context.total_levels_completed,
            "-" if best is None else f"{best.confidence:.3f}",
            self.context.nl_route or "-",
        )
