"""Screen observations and guarded actions for each bot state."""

import logging
import math
import time
from collections import deque
from collections.abc import Callable
from threading import Event
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np

from eatventure_autobot.domain.config import BotConfig
from eatventure_autobot.domain.errors import ObservationError
from eatventure_autobot.domain.protocols import InputController
from eatventure_autobot.domain.state import CashDetour, GameplayPhase, State, StationPanel
from eatventure_autobot.domain.types import BoundingBox, CrateLidCandidate, MatchCandidate, Point
from eatventure_autobot.runtime.progress import BOOST_SAMPLE_INTERVAL_S, ProgressLedger
from eatventure_autobot.runtime.vision import GameVision, StationPanelRead
from eatventure_autobot.state import transitions as flow
from eatventure_autobot.state.context import ROW_DEDUPE_DISTANCE, FlowContext, LevelMark

logger = logging.getLogger("eatventure_autobot.runtime.bot")

# Two consecutive scans of the station popup this close (px) count as "has stopped moving"
# (ScrcpyRecoveryConfig.popup_early_exit). The matcher reports whole-pixel positions, so a settled
# panel reads 0; 2 only absorbs a single sub-pixel rounding flip.
_POPUP_STILL_PX = 2.0
# Poll only during station opening. Equal mirror images skip template scoring.
_OPENING_PANEL_POLL_SECONDS = 1.0 / 120
# Full-size Level panels in the 360x780 recordings put the blue control at y=130..132.
# Opening animations reached y=134..135; cropped panels take the ordinary settle path.
_LEVEL_PANEL_SIZE = (149, 169)
_LEVEL_CONTROL_Y = range(130, 133)
_VIEWPORT_MAX_SETTLE_SAMPLES = 12
_VIEWPORT_SETTLE_WAIT_BUDGET = 3.6  # Seconds of observation waits available to a moving camera.
_VIEWPORT_REQUIRED_STILL_SAMPLES = 2
_VIEWPORT_MAX_PANEL_DISMISSALS = 2
_VIEWPORT_FRESH_ENTRY_PROBES = 3
_VIEWPORT_SAME_PANEL_IOU = 0.5
_MIN_STATION_TARGET_Y = 300


def _opening_control(
    frame: np.ndarray, read: StationPanelRead,
) -> tuple[BoundingBox, str, Point] | None:
    bounds = read.bounds
    control = read.unlock or read.upgrade
    if (bounds is None or control is None or bounds.x_min <= 0 or bounds.y_min <= 0
            or bounds.x_max >= frame.shape[1] or bounds.y_max >= frame.shape[0]):
        return None
    return bounds, control.template_name, control.center


def _full_size_level_control(control: tuple[BoundingBox, str, Point]) -> bool:
    bounds, _, point = control
    size = bounds.x_max - bounds.x_min, bounds.y_max - bounds.y_min
    return size == _LEVEL_PANEL_SIZE and point[1] - bounds.y_min in _LEVEL_CONTROL_Y


def _station_name_ink(frame: np.ndarray, panel: BoundingBox) -> np.ndarray | None:
    """Read the name line of the calibrated Level panel, excluding the level and stars."""
    width, height = _LEVEL_PANEL_SIZE
    if panel.y_max - panel.y_min != height:
        return None  # Unlock dialogs have a different layout.
    left = panel.x_max - width if panel.x_min == 0 else panel.x_min
    # The right of the header sometimes contains effects from a MAX celebration.
    name = frame[panel.y_min + 25:panel.y_min + 35,
                 max(0, left + width // 10):min(panel.x_max, left + width * 4 // 5)]
    ink: np.ndarray = name.max(axis=2) < 220
    rows, cols = np.nonzero(ink)
    if len(rows) < 12 or len(np.unique(rows)) < 5 or ink.all():
        return None
    return ink[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _same_name(first: np.ndarray | None, second: np.ndarray | None) -> bool:
    if first is None or second is None:
        return False
    if any(abs(a - b) > 2 for a, b in zip(first.shape, second.shape, strict=True)):
        return False
    # Compression and subpixel placement can shift the edge of a glyph by one pixel.
    search = np.pad(first.astype(np.uint8), 2)
    score = cv2.matchTemplate(search, second.astype(np.uint8), cv2.TM_CCORR_NORMED)
    return float(score.max()) >= 0.92


class _ViewportError(ObservationError):
    """Bounded viewport readiness failure, separate from unrelated detector failures."""


class _StationSearchSpent(_ViewportError):
    """A search pass ended without a verified station."""


class _StationArrow(NamedTuple):
    target: MatchCandidate
    check_name: bool = False


class _StationLanding(NamedTuple):
    viewport: int
    frame: np.ndarray
    targets: list[MatchCandidate]
    arrow: _StationArrow | None = None
    shift: Point | None = None


class _SettlingControl(NamedTuple):
    point: Point
    panel: BoundingBox
    name_ink: np.ndarray

    def same_panel(self, other: "_SettlingControl") -> bool:
        return (self.panel.iou(other.panel) >= _VIEWPORT_SAME_PANEL_IOU
                and bool(np.array_equal(self.name_ink, other.name_ink)))


class _HandlersMixin:
    # What this mixin reaches on self. EatventureBot.__init__ (bot.py) creates the attributes;
    # the methods live in bot.py or another mixin.
    _clock: Callable[[], float]
    _config: BotConfig
    _asset_frame: np.ndarray | None
    _asset_frame_at: float | None
    _early_probe_pending: bool
    _input: InputController
    _recent_box_clicks: deque[tuple[int, int, float]]
    _stall_probe_pending: bool
    _vision: GameVision
    context: FlowContext
    _progress: ProgressLedger | None
    _next_boost_sample: float = 0.0
    _strategy_target_frame: np.ndarray | None
    _survey_frame: np.ndarray | None = None
    _timed_first_name: np.ndarray | None = None
    _strategy_endpoint_frame: np.ndarray | None = None
    _station_landing: _StationLanding | None = None
    _queued_station_arrow: MatchCandidate | None = None
    _checking_last_name = False
    _last_probe: tuple[np.ndarray, tuple[Point, ...]] | None = None
    _locked_last_tap: tuple[int, Point] | None = None
    _station_tap: tuple[int, Point] | None = None
    _station_name: np.ndarray | None = None
    _measured_station_names: list[np.ndarray]
    _first_max_name: np.ndarray | None = None
    _strategy_edge_frame: np.ndarray | None = None
    _station_watch_target: MatchCandidate | None = None
    _station_watch_frame: np.ndarray | None = None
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
            observed: tuple[np.ndarray, StationPanelRead] | None = None,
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

        def _level_mark(self) -> LevelMark:
            ...

        def _report_level_completion(self) -> None:
            ...

        def _device_available(self, *, force: bool = False) -> bool: ...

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
        return self._vision.capture(max_y=max_y) if frame is None else frame[:max_y]

    def _handle_find_red_icons(self) -> State:
        if not self._config.strategy.enabled and not self._click_idle():
            return State.FIND_RED_ICONS
        regions = self._config.capture_regions
        frame = self._capture_first_asset_frame(regions.extended_search_y)
        self._sample_boost(frame, detailed=True)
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

    def _sample_boost(self, frame: np.ndarray, *, detailed: bool = False) -> None:
        if self._progress is not None and (
            (detailed and self._config.measurement.detailed) or
            (self._config.strategy.order_mode == "compare"
             and self._clock() >= self._next_boost_sample)
        ):
            self._progress.checkpoint(boost=self._vision.boost_level(frame))
            self._next_boost_sample = self._clock() + BOOST_SAMPLE_INTERVAL_S

    def _handle_click_red_icon(self) -> State:
        target = flow.current_red_icon_target(self.context)
        queued, self._queued_station_arrow = self._queued_station_arrow, None
        if target is None:
            return State.OPEN_BOXES
        priority = target is queued
        checked_frame = None
        if self._config.strategy.enabled and self.context.target_viewport != self.context.viewport:
            if priority:
                return self._discard_arrow()
            return State.FIND_RED_ICONS
        if self._config.strategy.enabled:
            self._station_tap = None
            popup_checked = self._asset_frame is not None
            world = self._capture_first_asset_frame(self._config.window.height)
            reference = self._strategy_target_frame
            unchanged = priority and reference is not None and np.array_equal(reference, world)
            if (target.center != self.context.strategy_anchor
                    or (not unchanged and (not self._same_station_view(reference, world)
                                           or self._localization_panel_bounds(world) is not None))):
                if priority:
                    return self._discard_arrow()
                return State.FIND_RED_ICONS
            if priority:
                if not popup_checked and self._vision.find_close_buttons(world):
                    return self._discard_arrow()
                if not unchanged and (self._vision.city_arrival(world)
                                      or self._economy_level_transition(world) is not None):
                    return self._discard_arrow()
                current = self._vision.station_arrow_near(world, target.center)
                if (current is None or math.dist(current.center, target.center) > 6
                        or current.center[1] < _MIN_STATION_TARGET_Y
                        or not self._is_clickable(current.center)):
                    return self._discard_arrow()
                target = current
                self.context.strategy_anchor = target.center
                self.context.red_icons = [target]
                checked_frame = world
            if self._timed_order():
                current = flow.station_at_projection(self._vision.survey_station_rows(world),
                                                     target.center)
                if (current is None or math.dist(current.center, target.center) > 6
                        or self._last_reframe_direction(current.center)
                        or self._vision.find_close_buttons(world)
                        or self._vision.city_arrival(world)
                        or self._economy_level_transition(world) is not None
                        or self._expire_first()):
                    return self._discard_arrow()
                target = current
                self.context.strategy_anchor = current.center
                self.context.red_icons = [current]
                checked_frame = world
            self._strategy_target_frame = world.copy()
        if isinstance(self._vision, GameVision) and not self._vision.confirm_faint_red_icon(
            target, shifted=self._config.strategy.enabled, frame=checked_frame,
        ):
            if self._config.strategy.enabled:
                return self._discard_arrow()
            return flow.decide_click_red_icon(self.context, False)
        offset_x, offset_y = (
            (0, 0) if self._config.strategy.enabled else self._config.red_icon.offset
        )
        x, y = target.center[0] + offset_x, target.center[1] + offset_y
        # Verified v1 behavior: a plain click() (with its post-click delay), not precise_click();
        # CHECK_UNLOCK already does the scrcpy settle when it opens.
        clicked = self._input.click(x, y)
        if not clicked and priority:
            return self._discard_arrow()
        if clicked and self._config.strategy.enabled:
            self._station_tap = self.context.viewport, target.center
            if self.context.gameplay_phase == GameplayPhase.LAST:
                logger.info("Pressed LAST station at %s", target.center)
                if self._checking_last_name and self._strategy_target_frame is not None:
                    previous = self._last_probe[1] if self._last_probe is not None else ()
                    self._last_probe = self._strategy_target_frame, (*previous, target.center)
        return flow.decide_click_red_icon(self.context, clicked)

    def _discard_arrow(self) -> State:
        self._checking_last_name = False
        self.context.red_icons.clear()
        self.context.strategy_anchor = self.context.target_viewport = None
        self._strategy_target_frame = None
        if self.context.strategy_endpoint is None:
            self.context.strategy_seek = True
        return State.FIND_RED_ICONS

    def _opening_station_panel(self, duration: float) -> tuple[np.ndarray, StationPanelRead] | None:
        """Confirm a newly opened station, then reuse the pixels that established readiness."""
        deadline = self._clock() + duration
        limit = self._config.capture_regions.max_search_y
        observation = self._capture_first_asset_frame(self._config.window.height)
        shape = observation.shape
        previous: np.ndarray | None = None
        signature: tuple[BoundingBox, str, Point] | None = None
        moving = False
        opened_here = False
        settling_level = False
        while not self._stop_requested.is_set():
            sampled = self._clock()
            frame = observation[:limit]
            if observation.shape != shape:
                return None
            if sampled >= deadline:
                if settling_level:
                    return None
                read = self._vision.read_station_panel(frame, prefer_unlock=True)
                current = _opening_control(frame, read)
                oversized = (opened_here and current is not None and read.upgrade is not None
                             and not _full_size_level_control(current))
                unsettled = (signature is not None and read.state == StationPanel.AFFORDABLE
                             and (oversized or signature != current or (
                                 moving and previous is not None and np.array_equal(previous, frame)
                             )))
                if not unsettled:
                    break
                if not opened_here or current is None or read.upgrade is None:
                    return None
                if signature != current and _full_size_level_control(current):
                    # This fresh, full-size control gets the same pre-hold pair as one that
                    # settled just before the deadline.
                    break
                # A late Level animation can cross the ordinary settle boundary. Keep its
                # observations for one bounded confirmation instead of starting a new settle.
                settling_level = True
                deadline = sampled + 2 * self._config.strategy.target_observation_interval
                previous, signature = frame.copy(), current
                moving = True
            wake = min(deadline, sampled + _OPENING_PANEL_POLL_SECONDS)
            if previous is None or not np.array_equal(previous, frame):
                if previous is not None and signature is not None:
                    old = signature[0]
                    region = np.s_[old.y_min - 1:old.y_max + 1, old.x_min - 1:old.x_max + 1]
                    if (np.array_equal(previous[region], frame[region])
                            and (not settling_level or _full_size_level_control(signature))):
                        break  # Same complete panel and blur halo on a newly rendered view.
                near = None if previous is None else self.context.strategy_anchor
                read = self._vision.read_station_panel(
                    frame, held_position=near, prefer_unlock=True,
                )
                if settling_level and read.upgrade is None:
                    return None
                if previous is None:
                    opened_here = read.bounds is None
                    if not opened_here:
                        # The panel could predate our click. Keep the full settle.
                        wake = deadline
                current = _opening_control(frame, read)
                if (previous is not None and read.upgrade is not None
                        and current is not None and _full_size_level_control(current)):
                    # HOLD verifies two positions before pressing. It can start now.
                    break
                if (current is not None and current == signature
                        and (not settling_level or _full_size_level_control(current))):
                    break
                # Capture backends can reuse their buffers.
                moving = signature is not None and current is not None and signature != current
                previous, signature = frame.copy(), current
            if not self._sleep(max(0.0, wake - self._clock())):
                return None
            observation = self._vision.capture()
        else:
            return None
        if self._config.close_button.enabled and self._vision.find_close_buttons(observation):
            return None
        return frame, read

    def _check_unlock_frame(self) -> tuple[np.ndarray, StationPanelRead | None] | None:
        recovery = self._config.scrcpy_recovery
        if (self._config.strategy.enabled and self._asset_frame is not None
                and isinstance(self._vision, GameVision) and recovery.popup_early_exit
                and recovery.popup_probe_interval == 0 and recovery.action_settle_delay > 0):
            return self._opening_station_panel(recovery.action_settle_delay)
        if not self._settle_and_watch(recovery.action_settle_delay):
            return None
        frame = self._vision.capture(max_y=self._config.capture_regions.max_search_y)
        read = (self._vision.read_station_panel(frame, prefer_unlock=True)
                if self._config.strategy.enabled else None)
        return frame, read

    def _handle_check_unlock(self) -> State:
        observation = self._check_unlock_frame()
        if observation is None or self._stop_requested.is_set():
            return State.CHECK_UNLOCK
        frame, read = observation
        if read is not None:
            if read.state == StationPanel.UNKNOWN:
                if not self._sleep(self._config.strategy.target_observation_interval):
                    return State.CHECK_UNLOCK
                frame = self._vision.capture()
                transition = self._economy_level_transition(
                    frame, button_max_y=self._config.capture_regions.max_search_y,
                )
                if transition is not None:
                    return transition
                read = self._vision.read_station_panel(frame, prefer_unlock=True)
            checking_name = self._checking_last_name
            last_tap = (self._station_tap if self.context.gameplay_phase == GameplayPhase.LAST
                        else None)
            panel = self._observe_strategy_panel(frame, read)
            if last_tap is not None:
                logger.info("LAST station panel at %s read %s", last_tap[1], panel.value)
            if panel == StationPanel.UNKNOWN:
                if checking_name:
                    return State.FIND_RED_ICONS
                if read.bounds is None:
                    # The tap never established a panel. Re-select without losing known MAX rows.
                    self.context.strategy_anchor = self.context.target_viewport = None
                    self.context.red_icons.clear()
                    self.context.upgrade_station_pos = None
                    self._strategy_target_frame = None
                    if self.context.gameplay_phase in (GameplayPhase.FIRST, GameplayPhase.LAST):
                        self.context.strategy_seek = True
                return State.FIND_RED_ICONS
            if panel == StationPanel.MAX:
                return State.UPGRADE_STATS
            if panel == StationPanel.LOCKED:
                if self.context.cash_detour == CashDetour.DUE:
                    return State.FIND_RED_ICONS
                self.context.stats_from_find = True
                return State.UPGRADE_STATS
            unlock = read.unlock
            if unlock is None and read.bounds is not None:
                position = self._clickable_upgrade(
                    frame, self._config.thresholds.upgrade_station, read.upgrade,
                )
                if position is not None:
                    return flow.decide_search_upgrade_station(
                        self.context, self._config.upgrade_station,
                        flow.UpgradeStationSearchObservation(True, position, 1),
                    )
        else:
            unlock = self._vision.find_unlock_button(frame).best
        if unlock is None or not self._is_clickable(unlock.center):
            return flow.decide_check_unlock(False, None)
        if self._timed_order():
            anchor = self.context.strategy_anchor
            if (anchor is None or self._cash_unlock(frame, anchor) is None or self._expire_first()):
                return State.FIND_RED_ICONS
        clicked = self._input.click(*unlock.center)
        if clicked:
            self.context.check_unlock_clicks += 1
            self._sleep(self._config.level_transition.unlock_settle_delay)
        return flow.decide_check_unlock(True, clicked)

    def _handle_search_upgrade_station(self) -> State:
        station = self._config.upgrade_station
        attempt = self.context.state_attempt
        threshold = self._config.thresholds.upgrade_station
        if attempt > 2:
            threshold -= station.threshold_relaxation
        frame = self._capture_first_asset_frame(
            self._config.capture_regions.upgrade_station_search_y
        )
        upgrade = None
        if self._config.strategy.enabled:
            read = self._vision.read_station_panel(frame)
            panel = self._observe_strategy_panel(frame, read)
            if panel == StationPanel.UNKNOWN and self.context.strategy_anchor is not None:
                return State.FIND_RED_ICONS
            if panel != StationPanel.AFFORDABLE:
                self.context.stats_from_find = True
                return State.UPGRADE_STATS
            upgrade = read.upgrade
        position = self._clickable_upgrade(frame, threshold, upgrade)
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

    def _clickable_upgrade(
        self, frame: np.ndarray, threshold: float, best: MatchCandidate | None = None,
    ) -> Point | None:
        if best is not None and best.confidence >= threshold and self._is_clickable(best.center):
            return best.center
        candidates = self._vision.find_upgrade_station_candidates(frame, threshold)
        return next((c.center for c in candidates if self._is_clickable(c.center)), None)

    def _handle_hold_upgrade_station(self) -> State:
        station = self._config.upgrade_station
        position = self.context.upgrade_station_pos
        if position is None or not self._is_clickable(position):
            return flow.decide_hold_upgrade_station(
                self.context,
                self._config.flow_timing,
                flow.UpgradeHoldObservation(False, False, False),
            )

        verified = self._verify_upgrade_station()
        if verified is None:
            return flow.decide_hold_upgrade_station(
                self.context,
                self._config.flow_timing,
                flow.UpgradeHoldObservation(True, False, False),
            )

        target, relaxed_threshold = verified
        check_interval = max(
            station.hold_check_interval_min,
            min(station.hold_check_interval_max, station.verify_search_interval),
        )
        duration = station.click_hold_max_duration
        if self.context.survey.deadline is not None:
            duration = min(duration, self.context.survey.deadline - self._clock())
            if duration <= 0:
                self._expire_first()
                return State.FIND_RED_ICONS
        hold_started = time.monotonic() if self._config.measurement.detailed else None
        held = self._input.hold_at(
            target[0],
            target[1],
            duration,
            check_interval,
            self._make_disappearance_check(
                relaxed_threshold,
                target,
                station.disappear_confirmation_count,
            ),
        )
        panel_observation = None
        reacquire = False
        transition = None
        if held:
            if hold_started is not None:
                self._record_hold(time.monotonic() - hold_started)
            if self._config.strategy.enabled and not self._stop_requested.is_set():
                frame = self._vision.capture()
                transition = self._economy_level_transition(
                    frame, button_max_y=self._config.capture_regions.max_search_y,
                )
                read = self._vision.read_station_panel(frame)
                if transition is None:
                    observed = self._observe_strategy_panel(frame, read)
                    reacquire = (observed == StationPanel.UNKNOWN
                                 and self.context.strategy_anchor is not None)
                    if observed == StationPanel.LOCKED and self._station_tap is not None:
                        self.context.station_progress(self._clock())
                panel_observation = (frame, read)
        post_ok = (
            held
            and (transition is not None or (
                self._click_idle(observed=panel_observation)
                and self._sleep(self._config.flow_timing.state_delay)
            ))
        )
        next_state = flow.decide_hold_upgrade_station(
            self.context,
            self._config.flow_timing,
            flow.UpgradeHoldObservation(True, True, held, post_ok, verified_position=target),
        )
        return transition or (State.FIND_RED_ICONS if reacquire else next_state)

    def _observe_strategy_panel(
        self, frame: np.ndarray, read: StationPanelRead | None = None,
    ) -> StationPanel:
        if read is None:
            read = self._vision.read_station_panel(frame)
        panel, bounds = read.state, read.bounds
        context = self.context
        anchor = context.strategy_anchor
        tapped = (anchor is not None and context.target_viewport == context.viewport
                  and self._station_tap == (context.viewport, anchor))
        if self._timed_order() and not tapped:
            return StationPanel.UNKNOWN
        if tapped or panel == StationPanel.MAX or context.strategy_endpoint is not None:
            # A cash Unlock is shorter than the Level panel and sits up to 36 px above a slot.
            slot_panel = (self._timed_order() and bounds is not None and anchor is not None
                          and bounds.x_max - bounds.x_min == 147
                          and bounds.y_max - bounds.y_min == 88
                          and abs(anchor[0] - (bounds.x_min + 73)) <= 16
                          and 0 <= anchor[1] - bounds.y_max <= 36)
            attached = (tapped and bounds is not None and anchor is not None
                        and bounds.x_min <= anchor[0] <= bounds.x_max
                        and (slot_panel or abs(anchor[1] - bounds.y_max)
                             <= self._config.red_icon.fast_min_distance)
                        and self._same_station_view(self._strategy_target_frame, frame))
            name = _station_name_ink(frame, bounds) if attached and bounds is not None else None
            invalid_probe = self._checking_last_name and (
                self._station_name is None or read.unlock is not None
            )
            if (not attached or invalid_probe
                    or (self._station_name is not None and not _same_name(self._station_name, name))
                    or (panel == StationPanel.MAX and name is None)):
                panel = StationPanel.UNKNOWN
            elif panel != StationPanel.UNKNOWN:
                if context.gameplay_phase != GameplayPhase.REVERSE_MIDDLE:
                    context.strategy_endpoint = anchor
                    self._strategy_endpoint_frame = self._strategy_target_frame
                if (panel == StationPanel.MAX and self._station_name is None
                        and context.gameplay_phase != GameplayPhase.REVERSE_MIDDLE
                        and not _same_name(self._first_max_name, name)):
                    # Another clear world and successful tap must independently reopen it.
                    self._first_max_name = name
                    panel = StationPanel.UNKNOWN
                else:
                    if name is not None:
                        self._station_name = name
                    context.strategy_failed_passes = 0

        if panel == StationPanel.UNKNOWN:
            self._station_tap = None
            if self._checking_last_name:
                self._discard_arrow()
                context.upgrade_station_pos = None
                return panel
            context.strategy_unknown_panels += 1
            if context.strategy_unknown_panels >= self._config.upgrade_station.search_attempts:
                raise ObservationError("Station panel remained UNKNOWN; retry localization")
            return panel

        if self._checking_last_name:
            context.strategy_scrolls = context.strategy_stationary_count = 0
            context.strategy_seek = context.strategy_watching = context.strategy_reacquiring = False
            self._checking_last_name = False
        self._last_probe = None
        self._locked_last_tap = (self._station_tap if panel == StationPanel.LOCKED
                                 and context.gameplay_phase == GameplayPhase.LAST else None)
        context.strategy_unknown_panels = 0
        if (tapped and self._station_name is not None
                and context.gameplay_phase == GameplayPhase.FIRST
                and context.cash_detour != CashDetour.INACTIVE
                and (self._config.strategy.order_mode == "cash-relief" or
                     (self._config.strategy.order_mode == "compare" and self._progress is not None
                      and self._progress.station_order == "cash-relief"))):
            if panel == StationPanel.LOCKED:
                if context.cash_detour == CashDetour.READY:
                    context.cash_detour = CashDetour.FIRST_LOCK
                elif context.cash_detour == CashDetour.ECONOMY_CHECKED:
                    context.cash_detour = CashDetour.DUE
            elif panel == StationPanel.AFFORDABLE:
                context.cash_detour = CashDetour.READY
        if self._timed_order() and tapped:
            survey = context.survey
            if survey.best is None:
                return StationPanel.UNKNOWN
            if context.gameplay_phase == GameplayPhase.FIRST:
                if survey.first is None or self._station_name is not None:
                    self._timed_first_name = self._station_name
                survey.first = survey.best, survey.best_row
                if panel != StationPanel.MAX and survey.deadline is None and not survey.timed_out:
                    timeout = self._config.strategy.first_station_max_timeout_seconds
                    survey.deadline = self._clock() + timeout
                if self._expire_first():
                    return StationPanel.UNKNOWN
            if (context.gameplay_phase == GameplayPhase.HELPER
                    and _same_name(self._timed_first_name, self._station_name)):
                # A changed landmark can shift the inferred slot. The named panel settles identity.
                survey.first = survey.best, survey.best_row
                survey.helper_started = False
                survey.next_station()
                self._clear_timed_target()
                return StationPanel.UNKNOWN
            if context.gameplay_phase == GameplayPhase.HELPER and panel != StationPanel.MAX:
                survey.helper_started = True
            if panel == StationPanel.MAX:
                if not any(survey.same_station(survey.best, p)
                           for p, _ in survey.completed_rows):
                    survey.completed_rows.append((survey.best, survey.best_row))
                survey.deadline = None
                survey.next_station()
        if panel == StationPanel.MAX:
            new_station = anchor is not None and anchor not in context.maxed_positions
            flow.observe_station(context, panel)
            if new_station and anchor in context.maxed_positions:
                context.station_progress(self._clock())
            name = self._station_name
            if (new_station and anchor in context.maxed_positions and self._progress is not None
                    and name is not None
                    and not any(_same_name(name, seen) for seen in self._measured_station_names)):
                self._measured_station_names.append(name)
                self._progress.station_maxed()
            self._station_tap = self._station_name = self._first_max_name = None
        return panel

    def _same_station_view(self, before: np.ndarray | None, after: np.ndarray) -> bool:
        if before is None:
            return False
        height = min(before.shape[0], after.shape[0])
        return self._vision.viewport_still(before[:height], after[:height]) is True

    def _verify_upgrade_station_round(
        self, *, frame: np.ndarray | None = None, near: Point | None = None,
        observed_at: float | None = None,
    ) -> tuple[Point, float, np.ndarray, bool, float] | None:
        """Look near the previous position first, then widen the search if it is lost.

        Each retry uses a fresh capture and the configured relaxed threshold.
        """
        station = self._config.upgrade_station
        base = self._config.thresholds.upgrade_station
        relaxed = base - station.threshold_relaxation
        attempts = max(1, station.verify_search_attempts)
        region = self._upgrade_search_region(near) if near is not None else None
        for attempt in range(attempts):
            threshold = base if attempt == 0 else relaxed
            if frame is None:
                frame = self._vision.capture(
                    max_y=self._config.capture_regions.upgrade_station_search_y
                )
            if observed_at is None:
                observed_at = self._clock()
            result = self._vision.find_upgrade_station(frame, threshold, search_region=region)
            if region is not None and (
                result.best is None or not self._is_clickable(result.best.center)
            ):
                region = None  # The panel may have moved. Relocate on this frame.
                result = self._vision.find_upgrade_station(frame, threshold)
            if result.best is not None and self._is_clickable(result.best.center):
                uninterrupted = attempt == 0 and (near is None or region is not None)
                return result.best.center, relaxed, frame, uninterrupted, observed_at
            frame = None  # Every retry must observe the screen again.
            observed_at = None
            # v1 doesn't sleep before giving up on the last attempt.
            if attempt < attempts - 1 and not self._sleep(station.verify_search_interval):
                return None
        return None

    def _settling_upgrade_control(
        self, frame: np.ndarray, near: Point, threshold: float,
    ) -> _SettlingControl | None:
        """Identify a single affordable control and its station name on this observation."""
        read = self._vision.read_station_panel(frame, held_position=near, prefer_unlock=True)
        if read.upgrade is None or read.bounds is None or read.state != StationPanel.AFFORDABLE:
            return None
        point, panel = read.upgrade.center, read.bounds
        if math.dist(point, near) > _POPUP_STILL_PX or not self._is_clickable(point):
            return None
        controls = self._vision.find_upgrade_station_candidates(frame, threshold, panel=panel)
        if len(controls) != 1 or math.dist(controls[0].center, point) > _POPUP_STILL_PX:
            return None
        # The calibrated popup has the station name below Level and above the stars.
        # Comparing its ink excludes the changing price, progress bar and game behind it.
        w, h = panel.x_max - panel.x_min, panel.y_max - panel.y_min
        name = frame[panel.y_min + h // 8:panel.y_min + h // 5 + 1,
                     panel.x_min + w // 10:panel.x_max - w // 5]
        ink = name.max(axis=2) < 220
        return _SettlingControl(point, panel, ink) if ink.any() and not ink.all() else None

    def _verification_cursor(self) -> Point | None:
        try:
            return self._input.get_cursor_position()
        except Exception as exc:
            logger.debug("Cursor unavailable for optional settling check: %s", exc)
            return None

    def _verify_upgrade_station(self) -> tuple[Point, float] | None:
        """Require a stable pair before holding. Legacy mode primes with its usual click."""
        station = self._config.upgrade_station
        if not self._sleep(station.verify_settle_delay):
            return None

        candidate = self._config.strategy.enabled
        frame = None
        observed_at = None
        if candidate and station.verify_settle_delay == 0:
            if self._asset_frame is not None:
                observed_at = self._asset_frame_at
            frame = self._capture_first_asset_frame(
                self._config.capture_regions.upgrade_station_search_y
            )
        first = self._verify_upgrade_station_round(
            frame=frame, near=self.context.upgrade_station_pos if candidate else None,
            observed_at=observed_at,
        )
        if first is None:
            logger.info("Upgrade station was not visible during verification")
            return None

        target, _, first_frame, uninterrupted, first_at = first
        context = self.context
        station_identity = (context.viewport, context.strategy_anchor, context.upgrade_station_pos)
        can_settle = (candidate and uninterrupted and context.strategy_anchor is not None
                      and context.target_viewport == context.viewport
                      and context.upgrade_station_pos is not None
                      and math.dist(target, context.upgrade_station_pos)
                      <= station.disappear_position_tolerance_px)
        cursor = self._verification_cursor() if can_settle else None
        if cursor is not None:
            first_frame = first_frame.copy()  # A later capture may overwrite its buffer.
        if not candidate and not self._input.precise_click(*target):
            logger.info("Upgrade station verification click failed at (%s, %s)", *target)
            return None
        interval = (self._config.strategy.target_observation_interval if candidate
                    else station.verify_settle_delay)
        delay = max(0.0, first_at + interval - self._clock()) if candidate else interval
        if not self._sleep(delay):
            return None

        second = self._verify_upgrade_station_round(near=target if candidate else None)
        if second is None:
            logger.info("Upgrade station was not visible during verification")
            return None
        point, threshold, current_frame, uninterrupted, second_at = second
        if not candidate or math.dist(target, point) <= _POPUP_STILL_PX:
            return point, threshold
        if (cursor is None or not uninterrupted
                or math.dist(target, point) > station.disappear_position_tolerance_px):
            return None

        def same_station() -> bool:
            return (context.target_viewport == context.viewport
                    and station_identity == (context.viewport, context.strategy_anchor,
                                             context.upgrade_station_pos)
                    and not self._stop_requested.is_set() and self._input.is_target_foreground()
                    and self._verification_cursor() == cursor)

        if (not same_station()
                or self._vision.viewport_still(first_frame, current_frame) is not True):
            return None
        previous = self._settling_upgrade_control(first_frame, target, threshold)
        current = self._settling_upgrade_control(current_frame, point, threshold)
        if previous is None or current is None or not previous.same_panel(current):
            return None
        # Only one additional fresh capture. No input, fallback search, or retry loop.
        current_frame = current_frame.copy()
        if not self._sleep(max(0.0, second_at + interval - self._clock())) or not same_station():
            return None
        fresh = self._vision.capture(max_y=self._config.capture_regions.upgrade_station_search_y)
        if self._vision.viewport_still(current_frame, fresh) is not True:
            return None
        final = self._settling_upgrade_control(fresh, point, threshold)
        if (final is None or not current.same_panel(final)
                or math.dist(current.point, final.point) > _POPUP_STILL_PX or not same_station()):
            return None
        return final.point, threshold

    def _upgrade_search_region(self, position: Point) -> BoundingBox:
        tolerance = self._config.upgrade_station.disappear_position_tolerance_px
        return BoundingBox(
            position[0] - tolerance, position[1] - tolerance,
            position[0] + tolerance + 1, position[1] + tolerance + 1,
        )

    def _held_station_view(
        self, frame: np.ndarray, threshold: float, position: Point,
    ) -> StationPanelRead:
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
        region = self._upgrade_search_region(position)
        result = self._vision.find_upgrade_station(frame, threshold, search_region=region)
        if result.found and result.best is not None:
            dx = abs(result.best.center[0] - position[0])
            dy = abs(result.best.center[1] - position[1])
            box = result.best.bounding_box
            if dx <= tolerance and dy <= tolerance and (
                not self._config.strategy.enabled or
                (box.x_min <= position[0] < box.x_max and box.y_min <= position[1] < box.y_max)
            ):
                return StationPanelRead(StationPanel.AFFORDABLE, None, upgrade=result.best)
            return StationPanelRead(StationPanel.UNKNOWN, None)
        # A held upgrade resumes when income arrives; grey is not a vanished control.
        if self._config.strategy.enabled:
            read = self._vision.read_station_panel(frame, held_position=position)
            if read.state == StationPanel.LOCKED and not self._vision.stats_icon_seen(frame):
                return read
        return StationPanelRead(StationPanel.UNKNOWN, None)

    def _station_seen_near(self, frame: np.ndarray, threshold: float, position: Point) -> bool:
        return self._held_station_view(frame, threshold, position).state != StationPanel.UNKNOWN

    def _make_disappearance_check(
        self, threshold: float, position: Point, required_misses: int
    ) -> Callable[[], bool]:
        """Requires `required_misses` CONSECUTIVE misses before treating the station as gone —
        debounces a single flaky/transient miss so a real hold isn't cut short by one bad frame."""
        misses = 0
        visible_view: tuple[np.ndarray, bool, StationPanelRead] | None = None
        next_crate_check = -math.inf
        regions = self._config.capture_regions

        def station_seen() -> bool | None:
            """None requests release for visible work; ordinary misses still need confirmation."""
            nonlocal visible_view, next_crate_check
            if not self._config.strategy.enabled:
                frame = self._vision.capture(max_y=regions.upgrade_station_search_y)
                return self._station_seen_near(frame, threshold, position)
            frame = self._vision.capture(max_y=max(
                regions.upgrade_station_search_y, regions.extended_search_y, regions.box_search_y,
            ))
            self._sample_boost(frame)
            fast_mode = self._vision.fast_red_icon_mode
            if (visible_view is not None and visible_view[1] == fast_mode
                    and visible_view[0].dtype == frame.dtype
                    and np.array_equal(visible_view[0], frame)):
                read = visible_view[2]
            else:
                if self._vision.new_level_icon_seen(frame[:regions.extended_search_y]):
                    return None
                read = self._held_station_view(frame[:regions.upgrade_station_search_y],
                                               threshold, position)
                if read.state == StationPanel.UNKNOWN:
                    visible_view = None
                    return False
                # The capture backend may reuse its buffer during the next poll.
                visible_view = (frame.copy(), fast_mode, read)
            if (read.state == StationPanel.LOCKED and read.bounds is not None
                    and self._clock() >= next_crate_check):
                next_crate_check = self._clock() + 1.0
                boxes = [box for box in self._vision.find_boxes(frame[:regions.box_search_y])
                         if self._is_clickable(box.center)]
                cap = self._config.box.max_clicks_per_pass
                if (not cap or len(boxes) <= cap) and any(
                    box.bounding_box.iou(read.bounds) == 0 for box in boxes
                ):
                    return None
            return True

        def check() -> bool:
            nonlocal misses
            if not self._device_available():
                return True
            seen = station_seen()
            if seen is False and self._scrcpy_recovery(self._config.scrcpy_recovery.upgrade_delay):
                seen = station_seen()
            if seen is None:
                return True
            misses = 0 if seen else misses + 1
            return misses >= max(1, required_misses)

        return check

    def _economy_level_transition(
        self, frame: np.ndarray, *, button_max_y: int | None = None,
    ) -> State | None:
        if self._vision.find_new_level_button(frame[:button_max_y]).found:
            return State.TRANSITION_LEVEL
        return self._candidate_renovation_footer(frame)

    def _economy_priority(
        self, frame: np.ndarray, *, button_max_y: int | None = None,
    ) -> State | None:
        transition = self._economy_level_transition(frame, button_max_y=button_max_y)
        return transition or self._select_visible_arrow(frame)

    def _economy_pass_frame(
        self, frame: np.ndarray, stage: CashDetour, *, button_max_y: int | None = None,
    ) -> tuple[np.ndarray, State | None]:
        transition = self._economy_priority(frame, button_max_y=button_max_y)
        if transition is not None or self.context.cash_detour != stage:
            return frame, transition
        if self._vision.city_arrival(frame) or self._vision.find_close_buttons(frame):
            return frame, State.FIND_RED_ICONS
        world = self._dismiss_station_panel(frame)
        if world is None:
            return frame, State.FIND_RED_ICONS
        if world is not frame:
            if self._vision.city_arrival(world) or self._vision.find_close_buttons(world):
                return world, State.FIND_RED_ICONS
            return world, self._economy_priority(world, button_max_y=button_max_y)
        return world, None

    def _handle_upgrade_stats(self) -> State:
        # Consumed on every entry, even through the idle-click bail-out below, so it can't go stale.
        from_find = self.context.stats_from_find
        self.context.stats_from_find = False
        # An idle-click failure leaves this state immediately.
        if not self._click_idle():
            return State.OPEN_BOXES
        frame = self._capture_first_asset_frame(self._config.capture_regions.extended_search_y)
        self._sample_boost(frame)
        frame, transition = self._economy_pass_frame(
            frame, CashDetour.FIRST_LOCK, button_max_y=self._config.capture_regions.max_search_y,
        )
        if transition is not None:
            return transition

        badge = self._vision.read_stats_badge(frame)
        stats_seen = badge != "absent"
        if badge == "pulse":
            fresh = self._vision.capture()
            transition = self._economy_priority(
                fresh, button_max_y=self._config.capture_regions.max_search_y,
            )
            if transition is not None:
                return transition
            if self._vision.find_close_buttons(fresh):
                return State.OPEN_BOXES
            stats_seen = (not self._stop_requested.is_set() and self._input.is_target_foreground()
                          and self._vision.stats_icon_seen(fresh, pulse=True))
        if not stats_seen:
            if (self.context.cash_detour == CashDetour.FIRST_LOCK
                    and not self._stop_requested.is_set() and self._input.is_target_foreground()):
                self.context.cash_detour = CashDetour.STATS_CHECKED
            next_state = flow.decide_upgrade_stats(
                self.context, flow.StatsIconObservation(False, False, from_find)
            )
            if next_state == State.SCROLL and self._config.strategy.enabled:
                return State.OPEN_BOXES
            return next_state

        targets = self._config.click_targets
        button_clicked = self._input.click(*targets.stats_upgrade_button_pos)
        if (button_clicked and self._sleep(self._config.flow_timing.state_delay)
                and self._wait_for_stats_panel()):
            # stats_upgrade_pos (290, 310) sits inside the 2-/3-event forbidden zones
            # (ForbiddenZoneConfig.event_zone_options) meant to protect the event banner from
            # stray clicks elsewhere in the flow. By the time we click here the stats panel is
            # already open and covers that banner, so the protection is a false positive for
            # this one call — bypass it rather than shrinking the zones or moving this
            # confirmed-correct click target.
            if self._input.spam_click_at(
                *targets.stats_upgrade_pos,
                self._config.stats_upgrade.click_duration,
                self._config.stats_upgrade.click_delay,
                down_duration=self._config.stats_upgrade.mouse_down_duration,
                up_duration=self._config.stats_upgrade.mouse_up_duration,
                check_forbidden=False,
            ):
                dismissed = self._click_idle()
                if dismissed and self.context.cash_detour == CashDetour.FIRST_LOCK:
                    self.context.cash_detour = CashDetour.STATS_CHECKED
            else:
                logger.warning("Stats upgrade spam-click failed at %s", targets.stats_upgrade_pos)
        return flow.decide_upgrade_stats(
            self.context, flow.StatsIconObservation(False, True, from_find)
        )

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
        config = self._config
        if config.measurement.detailed:
            self._record_box_scan()
        fast_mode = self._vision.fast_red_icon_mode if config.strategy.enabled else None
        self._sample_boost(frame)
        frame, transition = self._economy_pass_frame(frame, CashDetour.STATS_CHECKED)
        if transition is not None:
            return transition
        boxes = self._boxes_to_open(frame)
        if not boxes and not after_scroll and config.scrcpy_recovery.enabled:
            # The retry capture may overwrite the first buffer. Remember only this pass's miss.
            empty = frame.copy() if config.strategy.enabled else None
            if self._scrcpy_recovery(config.scrcpy_recovery.box_delay):
                frame = self._vision.capture(max_y=box_search_y)
                if (empty is None or self._config is not config
                        or self._vision.fast_red_icon_mode != fast_mode
                        or frame.dtype != empty.dtype or not np.array_equal(frame, empty)):
                    frame, transition = self._economy_pass_frame(frame, CashDetour.STATS_CHECKED)
                    if transition is not None:
                        return transition
                    boxes = self._boxes_to_open(frame)

        if self._early_probe_pending:
            self._early_probe_pending = False
            self._log_early_probe(frame, len(boxes))
        if self._stall_probe_pending:
            self._stall_probe_pending = False
            self._log_box_near_misses(frame, len(boxes))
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
        if (self.context.cash_detour == CashDetour.STATS_CHECKED and (not boxes or opened)
                and not self._stop_requested.is_set() and self._input.is_target_foreground()):
            self.context.cash_detour = CashDetour.ECONOMY_CHECKED
        if self.context.box_guard_trips != trips:
            logger.warning(
                "Box loop guard: %s box passes without a scroll or upgrade; %s. "
                "Last clicked positions: %s",
                self._config.upgrade_station.max_box_only_passes,
                "resuming station search" if self._config.strategy.enabled else "forcing a scroll",
                [(x, y, round(conf, 3)) for x, y, conf in self._recent_box_clicks],
            )
        if next_state == State.SCROLL and self._config.strategy.enabled:
            # Strategy localization owns camera movement. This view already had its crate pass.
            return State.FIND_RED_ICONS
        return next_state

    def _boxes_to_open(
        self, frame: np.ndarray, overlapping: BoundingBox | None = None,
    ) -> list[MatchCandidate]:
        if type(self._vision) is GameVision:
            return self._vision.find_boxes(frame, overlapping=overlapping, include_lids=True)
        return self._vision.find_boxes(frame)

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
            lid = isinstance(box, CrateLidCandidate)
            if index or lid:
                frame = self._vision.capture(max_y=box_search_y)
                if (lid and self._config.close_button.enabled
                        and self._vision.find_close_buttons(frame)):
                    return opened, None
                if (lid or self._config.strategy.enabled) and (
                    transition := self._economy_priority(frame)
                ) is not None:
                    return opened, transition
                fresh = self._boxes_to_open(frame, overlapping=box.bounding_box)
                refreshed = next((item for item in fresh
                                  if item.bounding_box.iou(box.bounding_box) > 0.2
                                  and (not lid or math.dist(box.center, item.center) <= 5)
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
            self.context.invalidate_viewport()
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
        if not self._input.drag(
            start_x, start_y, start_x, target_y, duration=level.verification_scroll_duration
        ):
            return False
        self.context.invalidate_viewport()
        if not self._sleep(level.verification_scroll_settle_delay):
            return False
        return self._sleep(level.verification_scroll_interval_pause)

    def _handle_check_new_level(self) -> State:
        # Verified v1 behavior: no attempt caps and no scrcpy-recovery here — a verify miss resets
        # immediately (single-shot), and the click-retry tail is an unbounded, watchdog-only loop.
        if self._config.measurement.detailed and self.context.nl_first_mark is None:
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
        clicked = self._input.click(*result.best.center)
        if clicked:
            if fresh_restaurant:
                if self._progress is not None:
                    self._progress.restaurant_entered()
                self._measured_station_names.clear()
                self.context.reset_station_strategy(observed_arrival=True)
                self.context.strategy_fresh_entry = _VIEWPORT_FRESH_ENTRY_PROBES
            self._sleep(level.settle_delay)
        next_state = flow.decide_transition_level(
            self.context, level, flow.TransitionLevelObservation(True, attempt, clicked)
        )
        if next_state == State.WAIT_FOR_UNLOCK:
            self.context.nl_route = "open"  # the Open-button route; see _end_unlock_sequence
        return next_state

    def _transition_unlock_match(
        self, frame: np.ndarray,
    ) -> tuple[MatchCandidate | None, float | None]:
        if type(self._vision) is GameVision:
            raw = self._vision.raw_unlock_match(frame)
            if raw is None:
                return None, None
            best = raw if raw.confidence >= self._config.thresholds.unlock else None
            return best, raw.confidence
        best = self._vision.find_unlock_button(frame).best
        if best is not None:
            return best, best.confidence
        level = self._config.level_transition
        final_attempt = self.context.wait_for_unlock_attempts + 1 >= level.unlock_search_attempts
        if level.greyed_unlock_early_out or (final_attempt and self._config.measurement.detailed):
            seen = self._vision.unlock_near_miss(frame)
            if seen is not None:
                return None, seen.confidence
        return None, None

    def _handle_wait_for_unlock(self) -> State:
        level = self._config.level_transition
        # Only the first try of a sequence is timed: the dialog is already up on the retries.
        settle = (
            self._settle_and_time_unlock
            if self._config.measurement.detailed and self.context.wait_for_unlock_attempts == 0
            else self._sleep
        )
        if not settle(self._config.flow_timing.focus_settle_delay):
            return State.WAIT_FOR_UNLOCK
        # v1 captures the full window height here (no max_y limit) — distinct from CHECK_UNLOCK,
        # which uses the same "unlock" template against a max_search_y-limited frame.
        frame = self._vision.capture()
        best, confidence = self._transition_unlock_match(frame)
        report_score = self._config.measurement.detailed
        if best is None or not self._is_clickable(best.center):
            inspect_grey = best is None and level.greyed_unlock_early_out
            greyed = inspect_grey and confidence is not None and (
                confidence >= level.greyed_unlock_min_conf
            )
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
                self._note_unlock_miss(confidence if report_score or inspect_grey else None)
                self._end_unlock_sequence(completed=False)
            return (State.OPEN_BOXES
                    if missed == State.FIND_RED_ICONS and self.context.strategy_fresh_entry
                    else missed)

        clicked = self._input.click(*best.center)
        next_state = flow.decide_wait_for_unlock(
            self.context, level, flow.WaitForUnlockObservation(True, clicked)
        )
        if clicked:
            self._sleep(level.unlock_settle_delay)
        if next_state != State.WAIT_FOR_UNLOCK:
            if not clicked:
                self._note_unlock_miss(confidence if report_score else None)
            self._end_unlock_sequence(completed=False)
        return (State.OPEN_BOXES
                if next_state == State.FIND_RED_ICONS and self.context.strategy_fresh_entry
                else next_state)

    def _handle_city_arrival(self, frame: np.ndarray) -> bool:
        if self._vision.city_arrival(frame):
            self._continue_city(frame)
            return True
        return False

    def _continue_city(self, frame: np.ndarray) -> bool:
        result = self._vision.find_city_continue(frame)
        if result.best is None:
            return False
        if self._progress is not None:
            self._progress.city_boundary(verified=True)
        if not self._input.click(*result.best.center):
            return False
        if self._progress is not None:
            self._progress.city_continued()
        if self._config.strategy.enabled:
            self.context.reset_station_strategy(observed_arrival=True)
            self.context.strategy_fresh_entry = _VIEWPORT_FRESH_ENTRY_PROBES
        self._sleep(self._config.level_transition.settle_delay)
        return True

    def _handle_confirm_restaurant(self) -> State:
        probe_started = self._clock()
        frame = self._vision.capture()
        self._sample_boost(frame, detailed=True)
        city = self._handle_city_arrival(frame)
        start_visible = not city and self._vision.restaurant_start(frame)
        if start_visible and self._progress is not None:
            self._progress.restaurant_entered()
        if flow.confirm_restaurant(self.context, start_visible):
            self._measured_station_names.clear()
            self.context.station_progress(self._clock())
            self.context.strategy_fresh_entry = (
                _VIEWPORT_FRESH_ENTRY_PROBES if self._config.strategy.enabled else 0
            )
            if self._progress is not None:
                self._progress.confirm_transition()
            self._report_level_completion()
            self._end_unlock_sequence(completed=True)
            if self._config.strategy.enabled and self._vision.find_new_level_button(
                frame[: self._config.capture_regions.max_search_y]
            ).found:
                # The transition handler verifies the button again before clicking.
                return flow.decide_find_red_icons(
                    self.context, flow.RedIconScanObservation(True, False, ())
                )
            return State.FIND_RED_ICONS
        deadline = (
            self.context.transition_started + self._config.level_transition.confirmation_timeout
        )
        now = self._clock()
        if now >= deadline:
            logger.warning("Restaurant transition unconfirmed; no completion credited")
            self.context.transition_pending = False
            if self._progress is not None:
                self._progress.cancel_transition()
            self._end_unlock_sequence(completed=False)
            return State.FIND_RED_ICONS
        next_probe = min(probe_started + 0.2, deadline)
        if next_probe > now:
            self._sleep(next_probe - now)
        return State.CONFIRM_RESTAURANT

    def _strategy_scroll(
        self, direction: int, before: np.ndarray | None = None, *, shorter: bool = False,
    ) -> bool | None:
        """False means unchanged views; True means changed/uncertain; None cancels the attempt."""
        context = self.context
        if context.strategy_scrolls >= self._config.strategy.viewport_limit:
            raise _StationSearchSpent("Station viewport gesture budget spent")
        if before is None:
            before = self._vision.capture()
            if self._localization_panel_bounds(before) is not None:
                return None
        # Localization already checked this observation for a station panel.
        if (self._vision.find_close_buttons(before) or self._vision.city_arrival(before)
                or self._vision.restaurant_start(before)
                or not self._vision.restaurant_world_visible(before)):
            self._sleep(self._config.strategy.target_observation_interval)
            return None
        endpoint = (context.strategy_endpoint if not self._timed_order()
                    and context.gameplay_phase == GameplayPhase.LAST
                    else None)
        same_reference = endpoint is not None and self._same_station_view(
            self._strategy_endpoint_frame, before,
        )
        if endpoint is not None:
            before = before.copy()
        context.strategy_scrolls += 1
        context.strategy_stationary_count = 0
        scroll = self._config.scroll
        x, y = self._config.click_targets.scroll_start_pos
        distance = round(scroll.pixel_step * scroll.distance_ratio)
        if shorter:
            distance = max(1, distance // 2)
        destination = y - direction * distance
        moved = self._input.drag(x, y, x, destination, duration=scroll.duration)
        if not moved:
            return None
        logger.info("Station scroll %s (mouse drag %s): %s/%s gestures",
                    "down" if direction > 0 else "up", "up" if direction > 0 else "down",
                    self.context.strategy_scrolls, self._config.strategy.viewport_limit)
        self.context.invalidate_viewport()
        if not self._sleep(scroll.post_scroll_settle):
            return None
        interval = self._config.strategy.target_observation_interval
        # Use the mandatory pause to separate the first pair of camera observations.
        def sample() -> np.ndarray:
            frame = self._vision.capture()
            # Native capture adapters may refill their previous array on the next read.
            return frame.copy() if type(self._vision) is GameVision else frame

        settled = sample() if scroll.interval_pause >= interval else None
        if not self._sleep(scroll.interval_pause):
            return None
        previous = sample()
        observed_at = self._clock()
        still_samples = int(settled is not None and
                            self._vision.viewport_still(settled, previous) is True)
        samples = max(
            _VIEWPORT_MAX_SETTLE_SAMPLES,
            math.ceil(_VIEWPORT_SETTLE_WAIT_BUDGET / interval),
            math.ceil(_VIEWPORT_MAX_SETTLE_SAMPLES * scroll.post_scroll_settle / interval),
        )
        for _ in range(samples):
            if not self._sleep(max(0.0, observed_at + interval - self._clock())):
                return None
            current = sample()
            observed_at = self._clock()
            still_samples = (still_samples + 1
                             if self._vision.viewport_still(previous, current) is True else 0)
            if still_samples >= _VIEWPORT_REQUIRED_STILL_SAMPLES:
                self.context.stats_from_find = True
                self.context.scan_boxes_after_scroll = True
                context.strategy_pan_after_miss = False
                current = current.copy()
                if self._timed_order():
                    survey = context.survey
                    shift = self._register_survey_view(
                        current, direction=0 if survey.recover_direction else direction,
                    )
                    if shift is not None:
                        survey.recover_direction = 0
                    elif not survey.recover_direction:
                        survey.recover_direction = -direction
                    self._station_landing = _StationLanding(
                        context.viewport, current, [], shift=shift,
                    )
                    return shift != (0, 0)
                shift = None
                if endpoint is not None:
                    shift = self._station_shift(before, current, pan_first=-direction)
                    if shift is None or direction * shift[1] <= 0:
                        # An unverified intervening view cannot serve as the next origin.
                        projected = ((endpoint[0] + shift[0], endpoint[1] + shift[1])
                                     if same_reference and shift is not None
                                     else self._project_saved_endpoint(current))
                        if projected is not None:
                            context.strategy_endpoint = projected
                            self._strategy_endpoint_frame = current
                arrow = self._visible_arrow_target(current)
                self._station_landing = _StationLanding(
                    context.viewport, current,
                    [arrow.target] if arrow is not None else self._strategy_targets(current),
                    arrow, shift,
                )
                if shift is not None and abs(shift[1]) >= ROW_DEDUPE_DISTANCE:
                    return True
                return self._vision.viewport_still(before, current) is not True
            previous = current
        raise _ViewportError("Station viewport did not settle; recalibrate scroll pauses")

    def _handle_strategy_find(self, frame: np.ndarray) -> State:
        viewport = self.context.viewport
        try:
            state = self._strategy_locate(frame)
        except _StationSearchSpent as exc:
            return self._retry_station_pass(str(exc), frame)
        landing = self._station_landing
        if (state == State.UPGRADE_STATS and landing is not None and landing.arrow is not None
                and viewport != self.context.viewport == landing.viewport):
            return self._economy_priority(landing.frame) or state
        return state

    def _retry_station_pass(self, reason: str, frame: np.ndarray | None = None) -> State:
        context = self.context
        if context.strategy_watching:
            return State.UPGRADE_STATS
        if self._timed_order():
            survey = context.survey
            survey.stationary = survey.clear_landings = 0
            survey.advanced = survey.searching_back = False
        context.strategy_failed_passes += 1
        context.strategy_watching = context.strategy_failed_passes >= 2
        if context.strategy_watching and self._config.resume.enabled:
            context.station_retry_at = self._clock() + context.station_retry_delay
        if context.strategy_watching and context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE:
            if frame is None:
                frame = self._strategy_target_frame
            self._station_watch_frame = None if frame is None else frame.copy()
            target = flow.current_red_icon_target(context)
            landing = self._station_landing
            if target is None and landing is not None and landing.viewport == context.viewport:
                target = flow.strategy_target(context, landing.targets)
            self._station_watch_target = self._watch_candidate(target)
        else:
            self._station_watch_frame = self._station_watch_target = None
        logger.info("Station search %s phase=%s gestures=%d station_progress_age_s=%.1f "
                    "reason=%s next_retry_s=%s after edge positioning",
                    "watch" if context.strategy_watching else "retry", context.gameplay_phase.value,
                    context.strategy_scrolls, self._clock() - context.station_progress_at, reason,
                    ("disabled" if context.strategy_watching and context.station_retry_at is None
                     else max(0., (context.station_retry_at or 0.) - self._clock())))
        context.invalidate_viewport()
        context.strategy_seek = context.strategy_reacquiring = True
        context.strategy_pan_after_miss = False
        context.strategy_scrolls = context.strategy_stationary_count = 0
        if self._progress is not None:
            self._progress.checkpoint("active")
        return State.FIND_RED_ICONS

    def _strategy_sweep_direction(self) -> int:
        context = self.context
        if context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE:
            return 1 if context.strategy_seek else -1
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
            return -1 if context.gameplay_phase == GameplayPhase.FIRST else 1
        raise _StationSearchSpent("Station search exhausted the configured down/up sweep")

    def _strategy_targets(self, frame: np.ndarray) -> list[MatchCandidate]:
        if self.context.gameplay_phase not in (GameplayPhase.FIRST, GameplayPhase.LAST):
            return [target for target in self._vision.station_targets(frame)
                    if self._is_clickable(target.center)]
        matched, positional = self._vision.endpoint_station_targets(frame)
        targets = [target for target in matched if self._is_clickable(target.center)]
        for target in positional:
            protected_last = (self.context.gameplay_phase == GameplayPhase.LAST
                              and any(zone.contains(*target.center) for zone in
                                      self._config.forbidden_zones.event_zone_options.values()))
            if (self._is_clickable(target.center) or protected_last) and not any(
                math.dist(target.center, known.center) < self._config.red_icon.fast_min_distance
                for known in targets
            ):
                targets.append(target)
        return self._at_saved_endpoint(frame, targets)

    def _at_saved_endpoint(
        self, frame: np.ndarray, targets: list[MatchCandidate],
    ) -> list[MatchCandidate]:
        if self.context.strategy_endpoint is None or not targets:
            return targets
        projected = self._project_saved_endpoint(frame)
        match = flow.station_at_projection(targets, projected) if projected is not None else None
        return [match] if match is not None else []

    def _project_saved_endpoint(self, frame: np.ndarray, *, pan_first: int = 0) -> Point | None:
        endpoint = self.context.strategy_endpoint
        reference = self._strategy_endpoint_frame
        if endpoint is None or reference is None:
            return None
        shift = self._station_shift(reference, frame, pan_first=pan_first)
        return None if shift is None else (endpoint[0] + shift[0], endpoint[1] + shift[1])

    def _station_shift(
        self, before: np.ndarray, after: np.ndarray, *, pan_first: int = 0,
    ) -> Point | None:
        if before.dtype != after.dtype or before.shape[1:] != after.shape[1:]:
            return None
        height = min(before.shape[0], after.shape[0])
        before, after = before[:height], after[:height]
        last = self._timed_order() or self.context.gameplay_phase == GameplayPhase.LAST
        if pan_first and np.array_equal(before, after):
            pan_first = 0
        shift = (self._overlap_translation(before, after, (pan_first,))
                 if last and pan_first else None)
        if shift is None:
            if self._vision.viewport_still(before, after) is True:
                return 0, 0
            shift = self._vision.viewport_translation(before, after)
            if shift is None and last:
                directions = (-pan_first,) if pan_first else (-1, 1)
                shift = self._overlap_translation(before, after, directions)
        if shift is None or abs(shift[0]) >= ROW_DEDUPE_DISTANCE:
            return None
        return shift

    def _visible_arrow_target(self, frame: np.ndarray) -> _StationArrow | None:
        context = self.context
        endpoint = context.strategy_endpoint
        bound_last = context.gameplay_phase == GameplayPhase.LAST and endpoint is not None
        check_first_edge = (context.gameplay_phase == GameplayPhase.FIRST and context.strategy_seek
                            and self._config.strategy.camera_edge_checks_first
                            and not context.strategy_edge_verified)
        if (not self._config.strategy.enabled or self._timed_order() or check_first_edge
                or (context.strategy_pan_after_miss and
                    (not bound_last or context.strategy_unknown_panels))
                or context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE
                or (context.strategy_anchor is not None and not bound_last)):
            return None
        landing = self._station_landing
        cached = (landing.arrow if landing is not None and landing.viewport == context.viewport
                  and frame is landing.frame else None)
        if context.gameplay_phase == GameplayPhase.LAST and endpoint is not None:
            return self._saved_last_arrow(frame, endpoint, cached)
        rows: dict[MatchCandidate, tuple[int, int]] = {}
        arrows = ([cached.target] if cached is not None else
                  self._full_visible_arrows(frame, rows))
        clickable = [t for t in arrows if self._is_clickable(t.center)]
        target = flow.strategy_target(context, self._at_saved_endpoint(frame, clickable),
                                      y_ranges=rows or None)
        return _StationArrow(target) if target is not None else None

    def _full_visible_arrows(
        self, frame: np.ndarray, rows: dict[MatchCandidate, tuple[int, int]],
    ) -> list[MatchCandidate]:
        if self.context.gameplay_phase == GameplayPhase.LAST and type(self._vision) is GameVision:
            return self._vision.visible_station_arrows(frame, _MIN_STATION_TARGET_Y, y_ranges=rows)
        return self._vision.visible_station_arrows(frame, _MIN_STATION_TARGET_Y)

    def _saved_last_arrow(
        self, frame: np.ndarray, endpoint: Point, cached: _StationArrow | None,
    ) -> _StationArrow | None:
        context = self.context
        columns = None
        rows: dict[MatchCandidate, tuple[int, int]] = {}
        if cached is not None:
            arrows = [cached.target]
        elif self._strategy_endpoint_frame is not None and type(self._vision) is GameVision:
            # Allow both the accepted horizontal camera drift and the projection tolerance.
            width = 2 * ROW_DEDUPE_DISTANCE
            columns = (endpoint[0] - width, endpoint[0] + width)
            arrows = self._vision.visible_station_arrows(frame, _MIN_STATION_TARGET_Y,
                                                        columns=columns)
        else:
            arrows = self._full_visible_arrows(frame, rows)
        if not arrows and (columns is None or self._station_name is None):
            return None
        # An arrow suggests which overlap to measure first. The world pixels prove the motion.
        hint = next((t.center[1] - endpoint[1] for t in arrows
                     if abs(t.center[0] - endpoint[0]) < ROW_DEDUPE_DISTANCE
                     and abs(t.center[1] - endpoint[1]) >= frame.shape[0] // 4), 0)
        projected = self._project_saved_endpoint(frame, pan_first=(hint > 0) - (hint < 0))
        if projected is not None:
            if (not 0 <= projected[0] < self._config.window.width
                    or self._last_reframe_direction(projected)):
                return None
            match = flow.station_at_projection(arrows, projected)
            arrows = [match] if match is not None else []
        else:
            if (self._station_name is None or context.strategy_expected_last is not None
                    or context.strategy_pan_after_miss):
                return None
            if columns is not None:
                arrows = self._full_visible_arrows(frame, rows)
            if self._last_probe is not None:
                previous, tried = self._last_probe
                if self._watch_camera_still(previous, frame) is False:
                    self._last_probe = None
                else:
                    arrows = [t for t in arrows if all(
                        math.dist(t.center, p) >= ROW_DEDUPE_DISTANCE for p in tried
                    )]
        clickable = [t for t in arrows if self._is_clickable(t.center)]
        target = flow.strategy_target(context, clickable, y_ranges=rows or None)
        if target is None:
            return None
        anchor = context.strategy_anchor
        if (anchor is not None and math.dist(target.center, anchor) < ROW_DEDUPE_DISTANCE
                and (context.strategy_unknown_panels
                     or self._locked_last_tap == (context.viewport, anchor))):
            return None
        return _StationArrow(target, check_name=projected is None)

    def _last_reframe_direction(self, point: Point) -> int:
        """Return the drag direction that brings LAST back into the tappable world."""
        zones = self._config.red_icon_zones
        bottom = min(self._config.window.height, zones.new_level_zone.y_min,
                     zones.upgrade_zone.y_min)
        if point[1] >= bottom or (self._timed_order()
                                  and self._config.forbidden_zones.click_zone.contains(*point)):
            return 1
        if point[1] < _MIN_STATION_TARGET_Y or not self._is_clickable(point):
            return -1
        return 0

    def _select_visible_arrow(
        self, frame: np.ndarray, *, world_checked: bool = False,
    ) -> State | None:
        arrow = self._visible_arrow_target(frame)
        if arrow is None:
            return None
        if not world_checked and (self._localization_panel_bounds(frame) is not None
                                  or self._vision.city_arrival(frame)):
            return None
        context = self.context
        if not arrow.check_name:
            context.strategy_watching = context.strategy_seek = False
            context.strategy_pan_after_miss = False
            context.strategy_fresh_entry = 0
        return self._select_station(frame, arrow.target, visible_arrow=True,
                                    check_name=arrow.check_name)

    def _localization_panel_bounds(self, frame: np.ndarray) -> BoundingBox | None:
        # The native classifier derives every panel state from these same bounds. An
        # independent observer can recognize a panel even when it cannot locate it.
        if type(self._vision) is GameVision:
            return self._vision.station_panel_bounds(frame)
        read = self._vision.read_station_panel(frame)
        if read.bounds is None and read.state != StationPanel.UNKNOWN:
            raise ObservationError("Station panel bounds unavailable before localization")
        return read.bounds

    def _dismiss_station_panel(self, frame: np.ndarray) -> np.ndarray | None:
        previous_panel: BoundingBox | None = None
        panel = self._localization_panel_bounds(frame)
        for _ in range(_VIEWPORT_MAX_PANEL_DISMISSALS):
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
            previous_panel = panel
            deadline = self._clock() + self._config.scrcpy_recovery.action_settle_delay
            interval = self._config.strategy.target_observation_interval
            clear = 0
            while True:
                if not self._sleep(interval):
                    return None
                frame = self._vision.capture()
                panel = self._localization_panel_bounds(frame)
                if panel is None:
                    clear += 1
                    if clear == 2:
                        return frame
                else:
                    clear = 0
                    if self._clock() >= deadline:
                        break
        if panel is not None:
            raise _ViewportError("Station panel did not close before viewport localization")
        return frame

    def _reuse_station_anchor(self, frame: np.ndarray, anchor: Point) -> State:
        context = self.context
        reference = self._strategy_target_frame
        still = self._vision.viewport_still(reference, frame) if reference is not None else None
        tolerance = self._config.red_icon.fast_min_distance
        if (still is True and anchor[1] >= _MIN_STATION_TARGET_Y + tolerance
                and self._is_clickable(anchor)):
            context.current_red_icon_index = 0
            return State.CLICK_RED_ICON
        current_target = next(
            (target for target in self._strategy_targets(frame)
             if math.dist(target.center, anchor) < tolerance),
            None,
        )
        if current_target is None:
            if still is False:
                context.invalidate_viewport()
                context.strategy_seek = True
                context.strategy_scrolls = context.strategy_stationary_count = 0
            elif still is True and self._is_clickable(anchor):
                context.current_red_icon_index = 0
                return State.CLICK_RED_ICON
            elif context.state_attempt >= self._config.upgrade_station.search_attempts:
                raise _ViewportError(
                    "Selected station remained unobservable; recalibrate localization"
                )
            else:
                self._sleep(self._config.scroll.post_scroll_settle)
            return State.FIND_RED_ICONS
        if (current_target.center[1] < _MIN_STATION_TARGET_Y
                or not self._is_clickable(current_target.center)):
            return self._reframe_strategy_target(frame, current_target.center)
        self._strategy_target_frame = frame.copy()
        context.strategy_anchor = current_target.center
        context.red_icons = [current_target]
        context.current_red_icon_index = 0
        return State.CLICK_RED_ICON

    def _observe_station_targets(
        self, frame: np.ndarray, *, fresh_entry: bool, prefer_visible: bool,
    ) -> tuple[np.ndarray, MatchCandidate | None] | State | None:
        context = self.context
        self._station_landing = None
        can_confirm = (
            not context.strategy_seek or fresh_entry or context.strategy_stationary_count >= 2
            or context.strategy_endpoint is not None
        )
        if not can_confirm and not prefer_visible:
            return frame, None

        observed_at = self._clock()
        config = self._config
        mode = self._vision.fast_red_icon_mode
        selection = (context.viewport, context.gameplay_phase, context.strategy_endpoint)
        native = type(self._vision) is GameVision
        views = [self._strategy_targets(frame)]
        if not can_confirm and not views[0]:
            return frame, None

        def confirmed_target() -> MatchCandidate | None:
            y_ranges: dict[MatchCandidate, tuple[int, int]] = {}
            targets = flow.confirmed_station_targets(
                views, self._config.red_icon.fast_min_distance, y_ranges=y_ranges,
            )
            return flow.strategy_target(context, targets, y_ranges=y_ranges)

        # Two of three views reject transient effects while allowing one occluded observation.
        fresh = frame
        for _ in range(2):
            # Capture adapters may refill the very array they returned on the last read.
            pixels = fresh.copy() if native else None
            remaining = self._config.strategy.target_observation_interval - (
                self._clock() - observed_at)
            if not self._sleep(max(0.0, remaining)):
                return None
            fresh = self._vision.capture()
            observed_at = self._clock()
            if (renovation := self._candidate_renovation_footer(fresh)) is not None:
                return renovation
            if self._localization_panel_bounds(fresh) is not None:
                return None
            if (self._config is not config or self._vision.fast_red_icon_mode != mode
                    or (context.viewport, context.gameplay_phase, context.strategy_endpoint)
                    != selection):
                return None
            if len(views) == 2 and not any(views):
                return fresh, None  # A third view alone cannot confirm a station.
            if pixels is not None and pixels.dtype == fresh.dtype and np.array_equal(pixels, fresh):
                views.append(views[-1])
            else:
                views.append(self._strategy_targets(fresh))
            if len(views) != 2 or not views[0]:
                continue
            if sorted(
                (candidate.template_name, candidate.center) for candidate in views[0]
            ) == sorted((candidate.template_name, candidate.center) for candidate in views[1]):
                break
            if context.gameplay_phase == GameplayPhase.LAST:
                # Changes in other stations need no extra scan if LAST itself agrees in both.
                earlier, latest = (flow.strategy_target(context, view) for view in views)
                if (earlier is not None and latest is not None
                        and (earlier.center, earlier.template_name)
                        == (latest.center, latest.template_name)):
                    target = confirmed_target()
                    if target == latest:
                        return fresh, target
        target = confirmed_target()
        if context.strategy_watching and target not in views[-1]:
            return fresh, None  # A returning station must still be visible.
        return fresh, target

    def _cash_unlock(
        self, frame: np.ndarray, footprint: Point,
    ) -> tuple[BoundingBox, Point] | None:
        read = self._vision.read_station_panel(frame, prefer_unlock=True)
        control = _opening_control(frame, read)
        if read.state != StationPanel.AFFORDABLE or read.unlock is None or control is None:
            return None
        panel, _, point = control
        # Full native cash Unlock. The blue Level button is also a strong template match.
        if ((panel.x_max - panel.x_min, panel.y_max - panel.y_min) != (147, 88)
                or abs(point[0] - (panel.x_min + 73)) > 2
                or not 40 <= point[1] - panel.y_min <= 43
                or abs(footprint[0] - point[0]) > 16
                or not 0 <= footprint[1] - panel.y_max <= 36):
            return None
        if not self._is_clickable(point) or not self._vision.cash_coin_visible(frame, panel):
            return None
        return panel, point

    def _try_cash_detour(self, frame: np.ndarray) -> None:
        context = self.context
        origin = context.strategy_endpoint
        # Consume even a failed attempt. Preserve FIRST's saved world projection and name.
        context.cash_detour = CashDetour.INACTIVE
        context.strategy_anchor = context.target_viewport = None
        context.red_icons.clear()
        context.upgrade_station_pos = None
        self._strategy_target_frame = self._station_tap = self._queued_station_arrow = None
        if (origin is None or self._station_name is None
                or context.gameplay_phase != GameplayPhase.FIRST
                or not self._same_station_view(self._strategy_endpoint_frame, frame)):
            return

        def clear_to_act(view: np.ndarray) -> bool:
            return (not self._stop_requested.is_set() and self._input.is_target_foreground()
                    and not self._vision.city_arrival(view)
                    and self._economy_level_transition(view) is None
                    and not self._vision.find_close_buttons(view))

        def nearest(view: np.ndarray) -> Point | None:
            targets = self._vision.unbuilt_station_targets(view)
            margin = self._config.red_icon.fast_min_distance
            points = (t.center for t in targets if t.center[1] >= _MIN_STATION_TARGET_Y
                      and self._is_clickable(t.center)
                      and math.dist(t.center, origin_point) >= margin)
            return min(points, key=lambda p: (math.dist(p, origin_point), p[1], p[0]), default=None)

        origin_point = origin
        interval = self._config.strategy.target_observation_interval
        world = frame.copy()  # The backend may reuse its capture buffer.
        if not clear_to_act(world) or (first := nearest(world)) is None:
            return
        if not self._sleep(interval) or not self._device_available(force=True):
            return
        fresh = self._vision.capture()
        if (not clear_to_act(fresh) or not self._same_station_view(world, fresh)
                or self._localization_panel_bounds(fresh) is not None):
            return
        second = nearest(fresh)
        if second is None or math.dist(first, second) > _POPUP_STILL_PX:
            return
        if self._stop_requested.is_set() or not self._input.click(*second) or not self._sleep(
            self._config.scrcpy_recovery.action_settle_delay
        ):
            return
        panel = self._vision.capture()
        if not clear_to_act(panel) or not self._same_station_view(world, panel):
            return
        offer = self._cash_unlock(panel, second)
        if offer is None:
            return
        bounds, point = offer
        # Keep the opaque title, coin and price. The transparent corners can show moving workers.
        card = np.s_[bounds.y_min + 5:bounds.y_max - 12, bounds.x_min + 12:bounds.x_max - 12]
        first_card = panel[card].copy()
        if not self._sleep(interval) or not self._device_available(force=True):
            return
        latest = self._vision.capture()
        if (clear_to_act(latest) and self._same_station_view(world, latest)
                and self._cash_unlock(latest, second) == offer
                and np.array_equal(first_card, latest[card])
                and not self._stop_requested.is_set() and self._input.click(*point)):
            logger.info("Used one cash Unlock at %s while FIRST at %s was locked", second, origin)

    def _timed_order(self) -> bool:
        return self._config.strategy.enabled and self._config.strategy.order_mode == "timed"

    def _expire_first(self) -> bool:
        context = self.context
        survey = context.survey
        if survey.deadline is None or self._clock() < survey.deadline:
            return False
        survey.deadline = None
        survey.timed_out = True
        survey.next_station()
        context.gameplay_phase = GameplayPhase.HELPER
        self._clear_timed_target()
        logger.info("FIRST timeout reached; selecting another station to finish")
        return True

    def _clear_timed_target(self) -> None:
        context = self.context
        context.strategy_endpoint = None
        context.invalidate_viewport()
        context.strategy_scrolls = context.strategy_unknown_panels = 0
        context.strategy_failed_passes = 0
        context.strategy_watching = False
        self._station_tap = self._station_name = self._first_max_name = None
        self._queued_station_arrow = None

    def _register_survey_view(self, frame: np.ndarray, *, direction: int = 0) -> Point | None:
        survey = self.context.survey
        shift: Point | None = (0, 0)
        if survey.registered and self._survey_frame is not None:
            shift = self._station_shift(self._survey_frame, frame, pan_first=-direction)
        if shift is not None and direction * shift[1] > 0:
            return None
        if shift is not None:
            survey.offset = (survey.offset[0] + shift[0], survey.offset[1] + shift[1])
            self._survey_frame = frame.copy()
            survey.registered = True
        return shift

    def _survey_observation(
        self, frame: np.ndarray,
    ) -> tuple[np.ndarray, dict[MatchCandidate, int]] | State:
        interval = self._config.strategy.target_observation_interval
        before = frame.copy()
        rows = self._vision.survey_station_rows(before)
        views = [rows]
        mode = self._vision.fast_red_icon_mode
        for attempt in (1, 2):
            if not self._sleep(interval):
                return State.FIND_RED_ICONS
            fresh = self._vision.capture()
            if (state := self._economy_level_transition(fresh)) is not None:
                return state
            if (self._vision.fast_red_icon_mode != mode or self._vision.find_close_buttons(fresh)
                    or self._vision.city_arrival(fresh)
                    or self._localization_panel_bounds(fresh) is not None
                    or not self._same_station_view(before, fresh)):
                return State.FIND_RED_ICONS
            latest = (rows if np.array_equal(before, fresh)
                      else self._vision.survey_station_rows(fresh))
            if latest == rows or attempt == 2:
                break
            before, rows = fresh.copy(), latest
            views.append(rows)
        if not self._vision.restaurant_world_visible(fresh):
            return State.FIND_RED_ICONS
        confirmed = {t: row for t, row in latest.items()
                     if any(abs(row - old_row) <= 6 and math.dist(t.center, old.center) < 12
                            for view in views for old, old_row in view.items())}
        return fresh, confirmed

    def _timed_station_search(self, frame: np.ndarray) -> State:
        context = self.context
        survey = context.survey
        self._expire_first()
        waiting = context.strategy_watching and (
            context.station_retry_at is None or self._clock() < context.station_retry_at
        )
        observation = self._survey_observation(frame)
        if isinstance(observation, State):
            return observation
        fresh, rows = observation
        if self._register_survey_view(fresh) is None:
            # Undo an unmeasured pan until the last known world is recognizable again.
            if waiting:
                context.stats_from_find = True
                return State.UPGRADE_STATS
            direction = survey.recover_direction or (
                -1 if context.gameplay_phase == GameplayPhase.FIRST else 1
            )
            survey.recover_direction = direction
            reference = fresh.copy()
            moved = self._strategy_scroll(direction, reference, shorter=True)
            landing = self._station_landing
            if moved is None or landing is None:
                return State.FIND_RED_ICONS
            if landing.shift is None and self._same_station_view(reference, landing.frame):
                survey.recover_direction = -direction
            return State.UPGRADE_STATS
        survey.recover_direction = 0
        ox, oy = survey.offset
        phase = context.gameplay_phase
        first = phase == GameplayPhase.FIRST
        previous_best = survey.best
        if not survey.returning:
            survey.consider(rows, phase)
        if context.strategy_watching:
            expected = ((survey.best[0] + ox, survey.best[1] + oy)
                        if survey.best is not None else None)
            observed = (expected is not None and
                        flow.station_at_projection(rows, expected) is not None)
            if waiting and not (observed and (survey.returning or survey.best != previous_best)):
                context.stats_from_find = True
                return State.UPGRADE_STATS
            context.strategy_watching = False
            context.strategy_failed_passes = 1
            context.station_retry_delay = min(300., 2 * context.station_retry_delay)
        if not survey.returning:
            short = ((first and not self._config.strategy.camera_edge_checks_first)
                     or (phase == GameplayPhase.LAST and survey.timed_out))
            if survey.best is not None:
                survey.returning = (phase in (GameplayPhase.HELPER, GameplayPhase.REVERSE_MIDDLE)
                                    or survey.stationary >= 2
                                    or (short and survey.clear_landings >= 2))
                if survey.returning:
                    survey.stationary = 0  # The return leg can run in the opposite direction.
            elif survey.stationary >= 2:
                if survey.searching_back:
                    if phase != GameplayPhase.HELPER or survey.first is None:
                        raise _StationSearchSpent("No unfinished station in surveyed world")
                    context.gameplay_phase = GameplayPhase.FIRST
                    survey.best, survey.best_row = survey.first
                    survey.returning = True
                    logger.info("No other unfinished station found; continuing FIRST")
                else:
                    survey.searching_back = True
                survey.stationary = 0

        direction = -1 if first or phase == GameplayPhase.REVERSE_MIDDLE else 1
        if survey.searching_back:
            direction *= -1
        if survey.returning and survey.best is not None:
            if phase == GameplayPhase.LAST and any(
                survey.same_station(survey.best, p) for p, _ in survey.completed_rows
            ):
                context.gameplay_phase = GameplayPhase.REVERSE_MIDDLE
                survey.next_station()
                self._clear_timed_target()
                return State.FIND_RED_ICONS
            expected = (survey.best[0] + ox, survey.best[1] + oy)
            target = flow.station_at_projection(rows, expected)
            if target is None:
                aligned = [t for t, row in rows.items() if abs(row - oy - survey.best_row) <= 6
                           and abs(t.center[0] - expected[0]) < ROW_DEDUPE_DISTANCE]
                if len(aligned) == 1:
                    target = aligned[0]
            if target is not None:
                expected = target.center
            direction = self._last_reframe_direction(expected)
            if direction == 0 and target is not None:
                return self._select_station(fresh, target)
            if direction == 0:
                raise _StationSearchSpent("Surveyed station missing at projected position")
            if survey.stationary >= 2:
                raise _StationSearchSpent("Surveyed station remains outside safe tap area")
        count = survey.stationary
        moved = self._strategy_scroll(direction, fresh, shorter=survey.returning)
        landing = self._station_landing
        if moved is None or landing is None:
            return State.FIND_RED_ICONS
        shift = landing.shift
        if shift is None or shift[1] * direction > 0:
            raise _StationSearchSpent("Station pan has no verified directional overlap")
        survey.advanced = abs(shift[1]) >= ROW_DEDUPE_DISTANCE
        survey.stationary = count + 1 if shift == (0, 0) else 0
        return State.UPGRADE_STATS

    def _strategy_locate(self, frame: np.ndarray) -> State:
        ready_frame = self._dismiss_station_panel(frame)
        if ready_frame is None:
            return State.FIND_RED_ICONS
        if ready_frame is not frame:
            if self._handle_city_arrival(ready_frame):
                return State.FIND_RED_ICONS
            if (transition := self._economy_level_transition(ready_frame)) is not None:
                return transition
        context = self.context
        # A confirmed unaffordable panel gets its economy pass before trying the same arrow.
        self._station_tap = self._locked_last_tap = None
        if self._timed_order():
            return self._timed_station_search(ready_frame)
        if context.cash_detour == CashDetour.DUE:
            self._try_cash_detour(ready_frame)
            return State.FIND_RED_ICONS
        if (visible := self._select_visible_arrow(ready_frame, world_checked=True)) is not None:
            return visible
        if (context.gameplay_phase == GameplayPhase.LAST and context.strategy_endpoint is not None
                and not context.strategy_reacquiring and context.strategy_failed_passes < 2):
            projected = self._project_saved_endpoint(ready_frame)
            if projected is not None and self._last_reframe_direction(projected):
                return self._reframe_strategy_target(ready_frame, projected)
        if context.strategy_watching:
            if (context.station_retry_at is None or self._clock() < context.station_retry_at
                    or not self._config.resume.enabled
                    or self._vision.find_close_buttons(ready_frame)
                    or not self._vision.restaurant_world_visible(ready_frame)):
                gestures = context.strategy_scrolls
                state = self._watch_station(ready_frame)
                if context.station_retry_at is not None and context.strategy_scrolls > gestures:
                    # The existing return to the phase edge belongs to the unfinished pass.
                    context.station_retry_at = self._clock() + context.station_retry_delay
                return state
            # Keep the proven phase and its endpoint. Grant one ordinary, bounded pass.
            context.station_retry_at = None
            context.station_retry_delay = min(300., 2 * context.station_retry_delay)
            context.strategy_watching = context.strategy_edge_verified = False
            context.strategy_seek = context.strategy_reacquiring = True
            context.strategy_failed_passes = 1
            context.strategy_scrolls = context.strategy_stationary_count = 0
            self._station_watch_frame = self._station_watch_target = self._station_landing = None
            logger.info("Retrying bounded station search phase=%s reason=exhausted search",
                        context.gameplay_phase.value)
        if (context.strategy_unknown_panels and context.strategy_anchor is not None
                and context.strategy_endpoint is not None):
            # Keep the tap point excluded during dismissal. Now require fresh endpoint markers.
            context.strategy_anchor = context.target_viewport = None
            context.red_icons.clear()
            context.upgrade_station_pos = None
            context.strategy_seek = True
        if context.strategy_pan_after_miss:
            direction = -1 if context.gameplay_phase == GameplayPhase.FIRST else 1
            moved = self._strategy_scroll(direction, ready_frame)
            if moved is None:
                return State.FIND_RED_ICONS
            return State.UPGRADE_STATS
        if (context.strategy_anchor is not None and context.target_viewport == context.viewport
                and context.red_icons):
            return self._reuse_station_anchor(ready_frame, context.strategy_anchor)

        # Confirmed arrivals allow bounded probes while starter crates are being built.
        fresh_entry = (context.strategy_fresh_entry > 0
                       and context.gameplay_phase == GameplayPhase.FIRST)
        context.strategy_fresh_entry = context.strategy_fresh_entry - 1 if fresh_entry else 0
        observation = self._observe_station_targets(
            ready_frame, fresh_entry=fresh_entry, prefer_visible=False,
        )
        if observation is None:
            return State.FIND_RED_ICONS
        if isinstance(observation, State):
            return observation
        fresh, target = observation
        if (target is not None and context.gameplay_phase == GameplayPhase.FIRST
                and context.strategy_seek and context.strategy_endpoint is None
                and not self._config.strategy.camera_edge_checks_first
                and not self._same_station_view(ready_frame, fresh)):
            target = None
            context.strategy_stationary_count = 0
        if context.strategy_seek and context.strategy_stationary_count >= 2:
            context.strategy_edge_verified = True
            self._strategy_edge_frame = fresh.copy()
        if (target is not None and context.strategy_endpoint is not None
                and not context.strategy_reacquiring):
            context.strategy_seek = False
        if fresh_entry:
            if target is None:
                context.stats_from_find = True
                return State.UPGRADE_STATS  # Recheck starter crates before the next bounded probe.
            context.strategy_fresh_entry = 0
            if not self._config.strategy.camera_edge_checks_first:
                context.strategy_seek = False
                logger.info("Fresh FIRST verified across observations; skipping camera sweep")
        if context.strategy_seek:
            next_state = self._seek_station_edge(fresh)
            if next_state is not None:
                return next_state
        if target is None:
            if context.strategy_expected_last is not None:
                if context.state_attempt >= self._config.upgrade_station.search_attempts:
                    return self._retry_last_reframe("projected target remained unobservable", fresh)
                return State.FIND_RED_ICONS
            return self._scroll_for_missing_station(fresh)
        return self._select_station(fresh, target)

    def _watch_candidate(self, target: MatchCandidate | None) -> MatchCandidate | None:
        if (target is None or target.center[1] < _MIN_STATION_TARGET_Y
                or not self._is_clickable(target.center)):
            return None
        return target

    def _position_at_watch_edge(self, frame: np.ndarray) -> bool:
        """Verify the phase edge or take one step toward it within the watch return budget."""
        context = self.context
        if (context.strategy_edge_verified
                and self._same_station_view(self._strategy_edge_frame, frame)):
            return True
        if not context.strategy_seek or context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE:
            return False
        landing = self._station_landing
        if context.strategy_stationary_count and (
            landing is None or landing.viewport != context.viewport
            or not self._same_station_view(landing.frame, frame)
        ):
            context.strategy_stationary_count = 0
        if context.strategy_stationary_count >= 2:
            context.strategy_edge_verified = True
            self._strategy_edge_frame = frame.copy()
            return True
        if context.strategy_scrolls < self._config.strategy.viewport_limit:
            self._seek_station_edge(frame)
        return False

    def _watch_camera_still(self, before: np.ndarray, after: np.ndarray) -> bool | None:
        if before.dtype != after.dtype or before.shape[1:] != after.shape[1:]:
            return None
        height = min(before.shape[0], after.shape[0])
        still = self._vision.viewport_still(before[:height], after[:height])
        if still is not None:
            return still
        return False if self._overlap_translation(before, after, (-1, 1)) is not None else None

    def _overlap_translation(
        self, before: np.ndarray, after: np.ndarray, directions: tuple[int, ...],
    ) -> Point | None:
        if type(self._vision) is not GameVision:
            return None
        # On a large vertical pan the common world may cover under half the screen. Require
        # two different overlaps to agree on the same displacement relative to the full view.
        height = min(before.shape[0], after.shape[0], self._config.capture_regions.max_search_y)
        for direction in directions:
            estimate = None
            for offset in (height // 2, height * 2 // 5):
                if direction < 0:
                    first, second = before[offset:height], after[:height - offset]
                else:
                    first, second = before[:height - offset], after[offset:height]
                shift = self._vision.viewport_translation(first, second)
                if shift is None or abs(shift[0]) > 2 or abs(shift[1]) > offset // 2:
                    break
                dx, dy = shift[0], direction * offset + shift[1]
                if estimate is not None and math.dist(estimate, (dx, dy)) <= 2:
                    # Identical footprint markers recur in different restaurants. Check the
                    # aligned world itself, excluding the HUD and allowing mirror color noise.
                    left, right = before.shape[1] // 6, before.shape[1] * 5 // 6
                    top, bottom = height // 6 + max(0, -dy), height - max(0, dy)
                    world = before[top:bottom, left:right]
                    moved = after[top + dy:bottom + dy, left + dx:right + dx]
                    fixed = after[top:bottom, left:right]
                    matches = cv2.inRange(cv2.absdiff(world, moved), (0, 0, 0), (12, 12, 12))
                    stationary = cv2.inRange(cv2.absdiff(world, fixed), (0, 0, 0), (12, 12, 12))
                    if cv2.countNonZero(matches) - cv2.countNonZero(stationary) <= matches.size / 8:
                        break
                    quadrants = (tile for row in np.array_split(matches, 2)
                                 for tile in np.array_split(row, 2, axis=1))
                    if all(cv2.countNonZero(tile) * 2 > tile.size for tile in quadrants):
                        return dx, dy
                estimate = dx, dy
        return None

    def _watch_station(self, frame: np.ndarray) -> State:
        context = self.context
        context.stats_from_find = True
        previous = self._station_watch_frame
        if previous is not None and np.array_equal(previous, frame):
            return State.UPGRADE_STATS
        middle = context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE
        if middle and previous is None:
            self._station_watch_frame = frame.copy()
            return State.UPGRADE_STATS
        reference = previous if middle else None
        if not middle and context.strategy_endpoint is None and not context.strategy_seek:
            reference = self._strategy_edge_frame if context.strategy_edge_verified else previous
        if reference is not None:
            still = self._watch_camera_still(reference, frame)
            if still is None:
                return State.UPGRADE_STATS
            if still is False:
                if not middle and context.strategy_scrolls >= self._config.strategy.viewport_limit:
                    return State.UPGRADE_STATS
                before = frame.copy()
                if not self._sleep(self._config.strategy.target_observation_interval):
                    return State.UPGRADE_STATS
                frame = self._vision.capture()
                if (not self._same_station_view(before, frame)
                        or self._localization_panel_bounds(frame) is not None
                        or self._vision.find_close_buttons(frame)
                        or self._vision.city_arrival(frame)
                        or self._vision.restaurant_start(frame)):
                    return State.UPGRADE_STATS
                if (transition := self._economy_level_transition(
                    frame, button_max_y=self._config.capture_regions.max_search_y,
                )) is not None:
                    return transition
                if not self._vision.restaurant_world_visible(frame):
                    return State.UPGRADE_STATS
                context.invalidate_viewport()
                context.strategy_edge_verified = False
                context.strategy_stationary_count = 0
                self._strategy_edge_frame = None
                self._station_landing = None
                self._station_watch_target = None
                if not middle:
                    # Return to the proper edge using only the remaining watch gestures.
                    self._station_watch_frame = None
                    context.strategy_seek = context.strategy_reacquiring = True
                    return State.UPGRADE_STATS
                context.strategy_seek = False
        if context.strategy_endpoint is None:
            needs_edge = context.strategy_seek if middle else (
                reference is None or not context.strategy_edge_verified
            )
            if needs_edge and not self._position_at_watch_edge(frame):
                if not context.strategy_seek and previous is None:
                    self._station_watch_frame = frame.copy()
                return State.UPGRADE_STATS
        context.strategy_seek = False
        frame = frame.copy()
        observation = self._observe_station_targets(frame, fresh_entry=False, prefer_visible=True)
        if isinstance(observation, State):
            return observation
        if observation is None:
            return State.FIND_RED_ICONS
        fresh, target = observation
        if not self._same_station_view(frame, fresh):
            return State.UPGRADE_STATS
        # During an animated scene a later observation can reveal a target missed in this pair.
        self._station_watch_frame = frame if middle or np.array_equal(frame, fresh) else None
        target = self._watch_candidate(target)
        last, self._station_watch_target = self._station_watch_target, target
        if (target is None or (last is not None
                and target.template_name == last.template_name
                and math.dist(target.center, last.center) < ROW_DEDUPE_DISTANCE)):
            return State.UPGRADE_STATS
        context.strategy_watching = context.strategy_seek = False
        return self._select_station(fresh, target)

    def _select_station(
        self, fresh: np.ndarray, target: MatchCandidate, *, visible_arrow: bool = False,
        check_name: bool = False,
    ) -> State:
        context = self.context
        if context.strategy_endpoint is None:
            self._station_name = self._first_max_name = None
            self._last_probe = None
        if context.gameplay_phase != GameplayPhase.REVERSE_MIDDLE and not visible_arrow:
            # Keep the most recent confirmed projection as the next displacement reference.
            context.strategy_endpoint = target.center
            self._strategy_endpoint_frame = fresh.copy()
        if target.center[1] < _MIN_STATION_TARGET_Y or not self._is_clickable(target.center):
            # Leave room above the station for a complete Level/MAX panel below the HUD.
            return self._reframe_strategy_target(fresh, target.center)
        self._checking_last_name = check_name
        if not check_name:
            if context.strategy_reacquiring:
                logger.info("Station search reacquired phase=%s gestures=%d",
                            context.gameplay_phase.value, context.strategy_scrolls)
                context.strategy_reacquiring = False
            context.strategy_scrolls = context.strategy_stationary_count = 0
            context.strategy_expected_last = None
        context.strategy_anchor = target.center
        context.target_viewport = context.viewport
        context.red_icons = [target]
        self._strategy_target_frame = fresh.copy()
        self._queued_station_arrow = target if visible_arrow else None
        context.current_red_icon_index = 0
        if context.gameplay_phase == GameplayPhase.LAST:
            logger.info("Selected LAST station at %s (%s)", target.center, target.template_name)
        elif target.template_name == "stationPosition":
            logger.info("Positional %s station fallback at %s; panel verification required",
                        context.gameplay_phase.value, target.center)
        return State.CLICK_RED_ICON

    def _reframe_strategy_target(self, frame: np.ndarray, point: Point) -> State:
        context = self.context
        endpoint = context.gameplay_phase != GameplayPhase.REVERSE_MIDDLE
        if endpoint and context.strategy_scrolls >= self._config.strategy.viewport_limit:
            return self._retry_last_reframe("reframe gesture limit reached", frame)
        frame = frame.copy()
        direction = -1
        if context.gameplay_phase == GameplayPhase.LAST:
            direction = self._last_reframe_direction(point) or -1
        moved = self._strategy_scroll(
            direction, frame, shorter=endpoint and context.strategy_short_last_reframe,
        )
        if moved is None:
            if (endpoint and not self._stop_requested.is_set()
                    and self._input.is_target_foreground()):
                return self._retry_last_reframe("repositioning did not complete", frame)
            return State.FIND_RED_ICONS
        if endpoint:
            if not moved:
                return self._retry_last_reframe("camera did not move", frame)
            landing = self._station_landing
            if (context.gameplay_phase == GameplayPhase.LAST and landing is not None
                    and landing.viewport == context.viewport):
                after, shift = landing.frame, landing.shift
            else:
                after = self._vision.capture(max_y=frame.shape[0])
                shift = self._vision.viewport_translation(frame, after)
            if shift is None or abs(shift[0]) >= ROW_DEDUPE_DISTANCE or direction * shift[1] >= 0:
                return self._retry_last_reframe("camera displacement could not be verified", after)
            context.strategy_expected_last = (point[0] + shift[0], point[1] + shift[1])
            context.strategy_endpoint = context.strategy_expected_last
            self._strategy_endpoint_frame = after.copy()
            context.strategy_seek = False
        return State.UPGRADE_STATS

    def _retry_last_reframe(self, reason: str, frame: np.ndarray) -> State:
        self.context.strategy_short_last_reframe = True
        self._retry_station_pass(reason, frame)
        self.context.stats_from_find = self.context.scan_boxes_after_scroll = True
        return State.UPGRADE_STATS

    def _seek_station_edge(self, frame: np.ndarray) -> State | None:
        context = self.context
        if context.strategy_stationary_count >= 2:
            context.strategy_seek = False
            context.strategy_scrolls = context.strategy_stationary_count = 0
            return None
        edge_direction = -1 if context.gameplay_phase == GameplayPhase.FIRST else 1
        # Verify a possible endpoint before the sweep reverses away from it.
        approach_edge = context.strategy_reacquiring or context.strategy_stationary_count in (1, -2)
        direction = edge_direction if approach_edge else self._strategy_sweep_direction()
        count = context.strategy_stationary_count
        moved = self._strategy_scroll(direction, frame)
        if moved is not None:
            if direction == edge_direction:
                # -2 remembers the opposite edge until we reach the required endpoint.
                if not moved:
                    context.strategy_stationary_count = max(0, count) + 1
                else:
                    context.strategy_stationary_count = -2 if count == -2 else 0
            else:
                context.strategy_stationary_count = 0 if moved else max(-2, min(0, count) - 1)
        return State.UPGRADE_STATS if moved is not None else State.FIND_RED_ICONS

    def _scroll_for_missing_station(self, frame: np.ndarray | None = None) -> State:
        context = self.context
        if context.strategy_stationary_count >= 2:
            raise _StationSearchSpent("Verified empty end of the inward station search")
        direction = 1 if context.gameplay_phase == GameplayPhase.FIRST else -1
        count = context.strategy_stationary_count
        moved = self._strategy_scroll(direction, frame)
        if moved is None:
            return State.FIND_RED_ICONS
        context.strategy_stationary_count = 0 if moved else count + 1
        if (context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE
                and context.strategy_stationary_count >= 2
                and not context.strategy_reanchored):
            context.strategy_reanchored = True
            context.strategy_seek = True
            context.strategy_scrolls = context.strategy_stationary_count = 0
        return State.UPGRADE_STATS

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

    def _note_unlock_miss(self, confidence: float | None) -> None:
        self.context.nl_unlock_miss += 1
        # best_conf = the raw best `unlock` match, threshold not applied: low = nothing like the
        # button on screen, 0.85-0.90 = the button there but greyed out (cash or a requirement is
        # short). via = the way in (footer badge or Open button). Diagnostics only.
        logger.info(
            "New level: unlock button not found (miss %d, levels=%d, best_conf=%s) via=%s",
            self.context.nl_unlock_miss,
            self.context.total_levels_completed,
            "-" if confidence is None else f"{confidence:.3f}",
            self.context.nl_route or "-",
        )
