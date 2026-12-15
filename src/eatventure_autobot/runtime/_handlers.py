"""Screen observations and guarded actions for each bot state."""

import logging
import math
import time
from collections import deque
from collections.abc import Callable
from threading import Event
from typing import TYPE_CHECKING, Literal

import numpy as np

from eatventure_autobot.domain.config import BotConfig, ScrollConfig
from eatventure_autobot.domain.errors import ObservationError
from eatventure_autobot.domain.protocols import InputController
from eatventure_autobot.domain.state import (
    DetourRole,
    GameplayPhase,
    NewLevelRoute,
    State,
    StationPanel,
)
from eatventure_autobot.domain.types import (
    BoundingBox,
    MatchCandidate,
    MatchResult,
    Point,
)
from eatventure_autobot.runtime._telemetry import frame_thumbnail
from eatventure_autobot.runtime.progress import ProgressLedger
from eatventure_autobot.runtime.vision import GameVision, shifted_candidate
from eatventure_autobot.state import transitions as flow
from eatventure_autobot.state.context import FlowContext, LevelMark

logger = logging.getLogger("eatventure_autobot.runtime.bot")

# Two verification reads of the upgrade control this close (px) count as "has not moved"
# (_verify_upgrade_station). The matcher reports whole-pixel positions, so a settled panel reads 0;
# 2 only absorbs a single sub-pixel rounding flip.
_POPUP_STILL_PX = 2.0
# This rig's longest measured gap between changed scrcpy frames was 123 ms (domain/config.py).
_NEW_FRAME_INTERVAL = 0.124
_VIEWPORT_MAX_SETTLE_SAMPLES = 12
_VIEWPORT_REQUIRED_STILL_SAMPLES = 2
_VIEWPORT_MAX_PANEL_DISMISSALS = 2
_VIEWPORT_FRESH_ENTRY_PROBES = 3
_VIEWPORT_SAME_PANEL_IOU = 0.5
_MIN_STATION_TARGET_Y = 300
# SEARCH_UPGRADE_STATION relaxes its threshold after this many attempts at the base one.
_STRICT_SEARCH_ATTEMPTS = 2
# The stats burst ends after this many not-affordable reads in a row (one odd frame never does).
_STATS_EARLY_STOP_MISSES = 2
_STATS_UNKNOWN_STOP_READS = 5  # owner ruling 2026-12-06: ~0.5 s of reads that are neither
# A re-detected box is the same crate when it overlaps the first detection by more than this.
_BOX_REFRESH_MIN_IOU = 0.2
# Still gestures toward an edge that prove the camera is at it.
_EDGE_STILL_CHECKS = 2
# _strategy_scroll directions: camera down the route (cursor drag up) and back up.
_CAMERA_DOWN = 1
_CAMERA_UP = -1
# Owner rule: when an alternation station's camera offset cannot be measured, this many extra
# gestures toward it look for a view that can be, before leaving for LAST.
_DETOUR_SEARCH_SCROLLS = 2
# Owner rule: this many turns in a row that end without a visit (no red icon on the station whose
# turn it was) end the alternation for LAST. It also bounds a station that went MAX unseen, which
# shows no icon ever again.
_DETOUR_IDLE_TURNS = 2
# Candidate search region for the Open button's centre (all 1,174 logged sightings were at
# (185, 455) or (185, 485)). Diagnostics only for now: the nl_hits tally says whether a later pass
# may restrict the search to it.
_OPEN_BUTTON_CENTERS = BoundingBox(60, 360, 311, 581)
# A waiting panel is re-read in place only while its bounds overlap the stored ones this much: the
# panel is pinned to its station, so a camera move or a neighbour's panel (~60 px away, IoU ~0.48)
# fails it.
_WAITING_PANEL_MIN_IOU = 0.9
# The per-tap log line's words for what the tapped station's panel showed.
_TAP_VERDICTS = {
    StationPanel.AFFORDABLE: "affordable", StationPanel.LOCKED: "greyed",
    StationPanel.MAX: "MAX", StationPanel.UNKNOWN: "no panel",
}


def _tally(counts: dict[StationPanel, int], panel: StationPanel) -> None:
    counts[panel] = counts.get(panel, 0) + 1


def _sweep_gestures(scroll: ScrollConfig) -> int:
    """A station search's whole gesture budget, from the scroll config alone: the cycle legs
    (cycle x increment_step down, then as many up, for each cycle) plus the end pass (the largest
    leg and _EDGE_STILL_CHECKS edge checks). 3 cycles x 2: 24 + 8 = 32."""
    largest_leg = scroll.max_cycles * scroll.increment_step
    return largest_leg * (scroll.max_cycles + 1) + largest_leg + _EDGE_STILL_CHECKS


class _ViewportError(ObservationError):
    """Bounded viewport readiness failure, separate from unrelated detector failures."""


class _StationSearchReset(ObservationError):
    """A station panel stayed UNKNOWN, or camera localization failed:
    _run_state_handler resets the search without stopping. If it ever escapes that handler, step()
    treats it as the plain ObservationError it subclasses."""


class _HoldDeviceUnavailable(ObservationError):
    """Abort the physical hold before confirming the device connection."""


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
    _scan_delta: float | None
    _stall_probe_pending: bool
    _streak_anchor_pending: bool
    _streak_thumb: np.ndarray | None
    _vision: GameVision
    context: FlowContext
    _progress: ProgressLedger | None
    _strategy_target_frame: np.ndarray | None
    # Each alternation station's own view, as it was locked: the reference its camera offset is
    # re-measured against.
    _detour_frames: dict[DetourRole, np.ndarray]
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
            frame: np.ndarray | None = None,
        ) -> bool:
            ...

        def _tap_close_button(self, target: MatchCandidate) -> bool:
            ...

        def _scrcpy_recovery(self, delay: float) -> bool:
            ...

        def _record_box_scan(self) -> None:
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

        def _device_gone_during_hold(self) -> bool: ...

    def _capture_first_asset_frame(self, max_y: int) -> np.ndarray:
        """Reuse the popup scan only on a handler's first read before input or a wait."""
        frame = self._asset_frame
        self._asset_frame = None
        return self._vision.capture(max_y=max_y) if frame is None else frame[:max_y]

    def _find_new_level(self, frame: np.ndarray) -> MatchResult:
        """The Open-button search every handler uses, tallying where each sighting was."""
        result = self._vision.find_new_level_button(frame)
        best = result.best if result.found else None
        if not isinstance(best, MatchCandidate):  # diagnostics never act on a non-match
            return result
        if _OPEN_BUTTON_CENTERS.covers(best.center):
            self.context.nl_hits_inside += 1
        else:
            self.context.nl_hits_outside += 1
        return result

    def _handle_find_red_icons(self) -> State:
        if not self._config.strategy.enabled and not self._click_idle():
            return State.FIND_RED_ICONS
        regions = self._config.capture_regions
        frame = self._capture_first_asset_frame(regions.extended_search_y)
        if self._progress is not None:
            self._progress.checkpoint(boost=self._vision.boost_level(frame))
        if self._handle_city_arrival(frame):
            return State.FIND_RED_ICONS
        # v1 checks the newLevel button against a frame limited to max_search_y, distinct from the
        # full extended_search_y frame used for the red-icon scan below.
        if self._find_new_level(frame[: regions.max_search_y]).found:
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
            if self._find_new_level(frame[: regions.max_search_y]).found:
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
            return State.OPEN_BOXES
        if self._config.strategy.enabled and self.context.target_viewport != self.context.viewport:
            return State.FIND_RED_ICONS
        offset_x, offset_y = (
            (0, 0) if self._config.strategy.enabled else self._config.red_icon.offset
        )
        x, y = target.center[0] + offset_x, target.center[1] + offset_y
        # Verified v1 behavior: a plain click() (with its post-click delay), not precise_click();
        # CHECK_UNLOCK already does the scrcpy settle when it opens.
        return flow.decide_click_red_icon(self.context, self._input.click(x, y))

    def _handle_check_unlock(self) -> State:
        if not self._sleep(self._config.scrcpy_recovery.action_settle_delay):
            return State.CHECK_UNLOCK
        # Only a station tap enters CHECK_UNLOCK, and a repeat (an unlock-click retry) is attempt 2.
        return self._check_unlock_on(
            self._vision.capture(max_y=self._config.capture_regions.max_search_y),
            tapped=self.context.state_attempt == 1,
        )

    def _check_unlock_on(
        self, frame: np.ndarray, panel: StationPanel | None = None, *, tapped: bool = False,
    ) -> State:
        """CHECK_UNLOCK's read of a settled station panel: the one a tap just opened (tapped), or
        a waiting panel re-read in place (_reread_waiting_panel, which passes the verdict it
        already has)."""
        observed_at = self._clock()
        context = self.context
        context.waiting_panel = None
        region = None
        if self._config.strategy.enabled:
            if tapped:  # logged before the read is booked: a 5th UNKNOWN raises the reset there
                panel = self._vision.station_panel(frame) if panel is None else panel
                self._log_station_tap(panel)
            panel = self._observe_strategy_panel(frame, panel)
            _tally(context.panel_reads, panel)
            if (context.gameplay_phase == GameplayPhase.ALTERNATE
                    and panel != StationPanel.UNKNOWN and tapped):
                # A visit: the panel opened, not an ignored tap.
                flow.count_detour_visit(context, self._clock())
            if panel in (StationPanel.MAX, StationPanel.UNKNOWN):
                return State.UPGRADE_STATS
            region = self._vision.station_panel_bounds(frame)
            if panel == StationPanel.LOCKED:
                self._keep_waiting_panel(region)
                context.stats_from_find = True
                return State.UPGRADE_STATS
        result = (self._vision.find_unlock_button(frame, search_region=region)
                  if self._config.strategy.enabled else self._vision.find_unlock_button(frame))
        if result.best is None and region is not None:
            position = self._clickable_upgrade(frame, self._config.thresholds.upgrade_station)
            if position is not None:
                context.upgrade_read = (position, observed_at, context.viewport)
                return flow.decide_search_upgrade_station(
                    self.context,
                    self._config.upgrade_station,
                    flow.UpgradeStationSearchObservation(True, position, 1),
                )
        if result.best is None or not self._is_clickable(result.best.center):
            return flow.decide_check_unlock(False, None)
        clicked = self._input.click(*result.best.center)
        if clicked:
            self.context.check_unlock_clicks += 1
            self.context.unlock_tapped = True
            self._sleep(self._config.level_transition.unlock_settle_delay)
        return flow.decide_check_unlock(True, clicked)

    def _handle_search_upgrade_station(self) -> State:
        station = self._config.upgrade_station
        attempt = self.context.state_attempt
        threshold = self._config.thresholds.upgrade_station
        if attempt > _STRICT_SEARCH_ATTEMPTS:
            threshold -= station.threshold_relaxation
        frame = self._capture_first_asset_frame(
            self._config.capture_regions.upgrade_station_search_y
        )
        observed_at = self._clock()
        if self._config.strategy.enabled:
            panel = self._observe_strategy_panel(frame)
            if self.context.unlock_tapped:
                self.context.unlock_tapped = False
                _tally(self.context.post_unlock_reads, panel)
            if panel != StationPanel.AFFORDABLE:
                self.context.stats_from_find = True
                return State.UPGRADE_STATS
        position = self._clickable_upgrade(frame, threshold)
        found = position is not None
        if position is not None and self._config.strategy.enabled:
            self.context.upgrade_read = (position, observed_at, self.context.viewport)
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
        hold_started = time.monotonic()
        check = self._make_disappearance_check(
            relaxed_threshold, target, station.disappear_confirmation_count
        )
        try:
            held = self._input.hold_at(
                *target, station.click_hold_max_duration, check_interval, check
            )
        except _HoldDeviceUnavailable:
            # hold_at has released the button. A transient disconnect still invalidates this target.
            if not self._stop_requested.is_set() and self._device_available(force=True):
                return State.SEARCH_UPGRADE_STATION
            return State.FIND_RED_ICONS
        panel_region = None
        frame: np.ndarray | None = None  # the post-hold read, reused by the idle tap
        if held:
            self._record_hold(time.monotonic() - hold_started)
            if self._config.strategy.enabled:
                frame = self._vision.capture()
                self._observe_strategy_panel(frame)
                panel_region = self._vision.station_panel_bounds(frame)
        post_ok = (
            held
            and self._click_idle(panel_region, frame=frame)
            and self._sleep(self._config.flow_timing.state_delay)
        )
        return flow.decide_hold_upgrade_station(
            self.context,
            self._config.flow_timing,
            flow.UpgradeHoldObservation(True, True, held, post_ok, verified_position=target),
        )

    def _observe_strategy_panel(
        self, frame: np.ndarray, panel: StationPanel | None = None,
    ) -> StationPanel:
        """Book a panel verdict (read now, or `panel` if this frame was already read)."""
        if panel is None:
            panel = self._vision.station_panel(frame)
        context = self.context
        context.strategy_unknown_panels = (
            context.strategy_unknown_panels + 1 if panel == StationPanel.UNKNOWN else 0
        )
        if context.strategy_unknown_panels >= self._config.upgrade_station.search_attempts:
            # Always in-flow, never a self-stop: the next FIND scrolls to the station again (and in
            # ALTERNATE re-measures its camera offset), bounded there by the station time limits.
            context.invalidate_viewport()
            raise _StationSearchReset("Station panel remained UNKNOWN")
        before, role = context.gameplay_phase, context.detour_role
        flow.observe_station(context, panel)
        if context.gameplay_phase != before:
            self._log_phase_change(before, "station MAX")
        elif (before == GameplayPhase.ALTERNATE and panel == StationPanel.MAX
                and role < len(context.detour_stations) and context.detour_stations[role] is None):
            logger.info("Alternation: %s station MAX; the other one is worked alone",
                        role.name.lower())
        return panel

    def _wait_for_next_frame(
        self, observed_at: float, pause: float = 0.0, *, interval: float = 0.0,
    ) -> bool:
        """Keep the calibrated pause and count detector work toward a distinct-frame interval."""
        remaining = max(_NEW_FRAME_INTERVAL, interval) - (self._clock() - observed_at)
        return self._sleep(max(pause, remaining))

    def _verify_upgrade_station_round(self) -> tuple[Point, float] | None:
        """Return the verified control and capture time of the successful attempt."""
        station = self._config.upgrade_station
        base = self._config.thresholds.upgrade_station
        relaxed = base - station.threshold_relaxation
        attempts = max(1, station.verify_search_attempts)
        for attempt in range(attempts):
            threshold = base if attempt == 0 else relaxed
            frame = self._vision.capture(
                max_y=self._config.capture_regions.upgrade_station_search_y
            )
            observed_at = self._clock()
            result = self._vision.find_upgrade_station(frame, threshold)
            if result.best is not None and self._is_clickable(result.best.center):
                return result.best.center, observed_at
            # v1 doesn't sleep before giving up on the last attempt.
            if attempt < attempts - 1 and not self._sleep(station.verify_search_interval):
                return None
        return None

    def _verify_upgrade_station(self) -> tuple[Point, float] | None:
        """Two checks before holding, spaced by target_observation_interval. Candidate checks
        cannot spend the available cash; legacy mode retains its priming click between rounds. In
        strategy mode the first check is the read CHECK_UNLOCK / SEARCH just made of the same point
        in the same view, when there is one (only the second is taken fresh)."""
        station = self._config.upgrade_station
        prior = self._prior_upgrade_read()
        if not self._sleep(station.verify_settle_delay):
            return None

        first = self._verify_upgrade_station_round() if prior is None else prior
        if first is None:
            logger.info("Upgrade station was not visible during verification")
            return None

        target, observed_at = first
        candidate = self._config.strategy.enabled
        if not candidate and not self._input.precise_click(*target):
            logger.info("Upgrade station verification click failed at (%s, %s)", *target)
            return None
        interval = (self._config.strategy.target_observation_interval if candidate
                    else station.verify_settle_delay)
        if not self._wait_for_next_frame(observed_at, interval if prior is None else 0.0,
                                         interval=interval):
            return None

        second = self._verify_upgrade_station_round()
        if second is None:
            logger.info("Upgrade station was not visible during verification")
            return None
        if candidate and math.dist(target, second[0]) > _POPUP_STILL_PX:
            logger.info("Upgrade control moved between verification frames; retrying")
            return None
        return second[0], self._config.thresholds.upgrade_station - station.threshold_relaxation

    def _prior_upgrade_read(self) -> tuple[Point, float] | None:
        """The control's last CHECK_UNLOCK / SEARCH read (consumed here), when it is of the point
        about to be held, in the same view, in strategy mode: (point, monotonic read time)."""
        read, self.context.upgrade_read = self.context.upgrade_read, None
        if read is None or not self._config.strategy.enabled:
            return None
        point, read_at, viewport = read
        if viewport != self.context.viewport or point != self.context.upgrade_station_pos:
            return None
        return point, read_at

    def _station_seen_near(
        self, frame: np.ndarray, threshold: float, position: Point,
    ) -> Literal["match", "grey"] | None:
        """Check the current frame at the relaxed verification threshold. Truthy while the hold
        should go on: "match" (the control is there) or "grey" (LOCKED, waiting for income).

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
        region = BoundingBox.around(position, tolerance)
        result = self._vision.find_upgrade_station(frame, threshold, search_region=region)
        if result.found and result.best is not None:
            dx = abs(result.best.center[0] - position[0])
            dy = abs(result.best.center[1] - position[1])
            box = result.best.bounding_box
            near = (dx <= tolerance and dy <= tolerance and (
                not self._config.strategy.enabled or (
                    box.x_min <= position[0] < box.x_max and box.y_min <= position[1] < box.y_max
                )
            ))
            return "match" if near else None
        # A held upgrade resumes when income arrives; grey is not a vanished control.
        if (
            not self._config.strategy.enabled
            or self._vision.station_panel(frame, held_position=position) != StationPanel.LOCKED
        ):
            return None
        # Release before the next stats action; the existing flow opens free worker crates too.
        return None if self._vision.stats_icon_seen(frame) else "grey"

    def _make_disappearance_check(
        self, threshold: float, position: Point, required_misses: int
    ) -> Callable[[], bool]:
        """Requires `required_misses` CONSECUTIVE misses before treating the station as gone —
        debounces a single flaky/transient miss so a real hold isn't cut short by one bad frame.
        Also adds the time between checks spent on a greyed (LOCKED) station to
        context.hold_grey_seconds (hold_grey_s in the metrics line): the hold waiting for income."""
        misses = 0
        visible_view: tuple[np.ndarray, bool, bool] | None = None  # frame, fast mode, grey
        grey = False  # the latest verdict was "grey"
        last_check: float | None = None

        def station_seen() -> bool:
            nonlocal visible_view, grey
            frame = self._vision.capture(
                max_y=self._config.capture_regions.upgrade_station_search_y,
            )
            if not self._config.strategy.enabled:
                verdict = self._station_seen_near(frame, threshold, position)
                grey = verdict == "grey"
                return verdict is not None
            fast_mode = self._vision.fast_red_icon_mode
            if (visible_view is not None and visible_view[1] == fast_mode
                    and visible_view[0].dtype == frame.dtype
                    and np.array_equal(visible_view[0], frame)):
                grey = visible_view[2]
                return True
            verdict = self._station_seen_near(frame, threshold, position)
            grey = verdict == "grey"
            # Keep one verified view per hold. Copy it because captures can reuse their buffer.
            visible_view = (frame.copy(), fast_mode, grey) if verdict is not None else None
            return verdict is not None

        def check() -> bool:
            nonlocal misses, last_check
            now = self._clock()
            if grey and last_check is not None:
                self.context.hold_grey_seconds += now - last_check
            last_check = now
            if self._device_gone_during_hold():
                raise _HoldDeviceUnavailable("Device unavailable during upgrade hold")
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
        if self._find_new_level(frame[: self._config.capture_regions.max_search_y]).found:
            return flow.decide_upgrade_stats(
                self.context, flow.StatsIconObservation(True, False, from_find)
            )
        if (renovation := self._candidate_renovation_footer(frame)) is not None:
            return renovation

        stats_seen = self._vision.stats_icon_seen(frame)
        if not stats_seen:
            return flow.decide_upgrade_stats(
                self.context, flow.StatsIconObservation(False, False, from_find)
            )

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
            burst_started = self._clock()
            if self._input.spam_click_at(
                *targets.stats_upgrade_pos,
                self._config.stats_upgrade.click_duration,
                self._config.stats_upgrade.click_delay,
                down_duration=self._config.stats_upgrade.mouse_down_duration,
                up_duration=self._config.stats_upgrade.mouse_up_duration,
                check_forbidden=False,
                stop_when=self._stats_burst_stop(),
            ):
                self.context.stats_burst_ms.append(round(1000 * (self._clock() - burst_started)))
                self._close_stats_panel()
            else:
                logger.warning("Stats upgrade spam-click failed at %s", targets.stats_upgrade_pos)
        return flow.decide_upgrade_stats(
            self.context, flow.StatsIconObservation(False, True, from_find)
        )

    def _close_stats_panel(self) -> None:
        """After a burst. Legacy: the idle tap. Strategy mode: tap the stats panel's own X when it
        is where the open panel shows it (stats_upgrade_close_pos, as stats_panel_ready checks),
        instead of leaving the panel to the next step's red-X pre-check; any other X is still that
        pre-check's to judge."""
        if not self._config.strategy.enabled:
            self._click_idle()
            return
        close_point = self._config.click_targets.stats_upgrade_close_pos
        target = next((button for button in self._vision.find_close_buttons(self._vision.capture())
                       if button.center == close_point), None)
        if target is not None:
            self._tap_close_button(target)

    def _stats_burst_stop(self) -> Callable[[], bool] | None:
        """The burst's early stop (StatsUpgradeConfig.early_stop): at most one partial capture per
        early_stop_check_interval. True once the upgrade button has read spent (grey or white) on
        two checks with no affordable read between, or has read neither affordable nor spent on
        _STATS_UNKNOWN_STOP_READS checks in a row. A pressed, fading or sliding blue button reads
        neither, so it no longer ends a burst that still has something to buy."""
        config = self._config.stats_upgrade
        if not config.early_stop:
            return None
        max_y = (config.affordable_zone.y_max or 0) + 1
        next_check = self._clock()
        spent = not_blue = 0

        def stop() -> bool:
            nonlocal next_check, spent, not_blue
            now = self._clock()
            if now < next_check:
                return False
            next_check = now + config.early_stop_check_interval
            frame = self._vision.capture(max_y=max_y)
            if self._vision.stats_upgrade_affordable(frame):
                # The pre-2026-12-06 rule ended the burst on any 2 non-affordable reads in a row.
                self.context.stats_rescued += int(not_blue >= _STATS_EARLY_STOP_MISSES)
                spent = not_blue = 0
                return False
            not_blue += 1
            if self._vision.stats_upgrade_spent(frame):
                spent += 1
            else:
                self.context.stats_unk_reads += 1
            if spent < _STATS_EARLY_STOP_MISSES and not_blue < _STATS_UNKNOWN_STOP_READS:
                return False
            self.context.stats_early += 1
            self.context.stats_unk_stops += int(spent < _STATS_EARLY_STOP_MISSES)
            return True

        return stop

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
        new_level = self._find_new_level(frame).found
        if new_level:
            logger.info("New level found while opening boxes")
        elif (renovation := self._candidate_renovation_footer(frame)) is not None:
            return renovation

        # These crates come from purchases already made. Station spending is gated earlier.
        boxes = [] if new_level else self._vision.find_boxes(frame)
        if (not new_level and not boxes and self._config.scrcpy_recovery.box_rescan
                and self._scrcpy_recovery(self._config.scrcpy_recovery.box_delay)):
            frame = self._vision.capture(max_y=box_search_y)
            new_level = self._find_new_level(frame).found
            if not new_level:
                if (renovation := self._candidate_renovation_footer(frame)) is not None:
                    return renovation
                boxes = self._vision.find_boxes(frame)
        if new_level:
            return flow.decide_open_boxes(
                self.context,
                self._config.upgrade_station,
                self._config.scroll.max_idle_pass_attempts,
                flow.BoxCycleObservation(True),
            )

        self._log_scan_probes(frame, len(boxes))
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
        thumb = frame_thumbnail(frame)
        previous = self._latest_thumb
        self._scan_delta = None if previous is None else float(np.abs(thumb - previous).mean())
        self._latest_thumb = thumb
        if self._streak_anchor_pending:
            self._streak_anchor_pending = False
            self._streak_thumb = thumb

    def _log_scan_probes(self, frame: np.ndarray, detected: int) -> None:
        """The armed early probe and stall probe log what this scan saw. Log-only."""
        if self._early_probe_pending:
            self._early_probe_pending = False
            self._log_early_probe(frame, detected)
        if self._stall_probe_pending:
            self._stall_probe_pending = False
            self._log_box_near_misses(frame, detected)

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
        for index, candidate in enumerate(clickable):
            box: MatchCandidate | None = candidate
            if index:  # later crates may have moved since the first scan: find each one again
                frame = self._vision.capture(max_y=box_search_y)
                if (renovation := self._candidate_renovation_footer(frame)) is not None:
                    return opened, renovation
                box = next((item for item in self._vision.find_boxes(frame)
                            if item.bounding_box.iou(candidate.bounding_box) > _BOX_REFRESH_MIN_IOU
                            and self._is_clickable(item.center)), None)
            if box is None:
                continue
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
        return self._attempt_footer_transition(open_checked=candidate_checked_open)

    def _attempt_footer_transition(self, *, open_checked: bool) -> State:
        """The verified footer New Level badge: tap it and the dialog's transition point, then arm
        the visual restaurant confirmation. open_checked: this step's frame already showed no Open
        dialog."""
        targets = self._config.click_targets
        level = self._config.level_transition
        # An Open dialog belongs to a restaurant already reached, including at startup.
        if not open_checked and self._vision.restaurant_start(self._vision.capture()):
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
            self.context.nl_route = NewLevelRoute.FOOTER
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
        observed_at = self._clock()
        result = self._find_new_level(frame)
        # No forbidden-zone pre-gate: like v1, a forbidden match is handed to click(), which
        # rejects it, and the failed click routes to CHECK_NEW_LEVEL.
        if result.best is None:
            # v1 doesn't sleep before giving up on the last attempt.
            if attempt < level.search_attempts:
                self._wait_for_next_frame(observed_at, level.search_interval)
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
                self.context.strategy_fresh_entry = _VIEWPORT_FRESH_ENTRY_PROBES
            self._sleep(level.settle_delay)
        next_state = flow.decide_transition_level(
            self.context, level, flow.TransitionLevelObservation(True, attempt, clicked)
        )
        if next_state == State.WAIT_FOR_UNLOCK:
            self.context.nl_route = NewLevelRoute.OPEN  # see _end_unlock_sequence
        return next_state

    def _handle_wait_for_unlock(self) -> State:
        level = self._config.level_transition
        if not self._sleep(self._config.flow_timing.focus_settle_delay):
            return State.WAIT_FOR_UNLOCK
        # v1 captures the full window height here (no max_y limit) — distinct from CHECK_UNLOCK,
        # which uses the same "unlock" template against a max_search_y-limited frame.
        frame = self._vision.capture()
        observed_at = self._clock()
        best = self._vision.find_unlock_button(frame, raw=True).best
        threshold = self._config.thresholds.unlock
        if best is None or best.confidence < threshold or not self._is_clickable(best.center):
            # An above-threshold match in a forbidden zone still takes the ordinary retries.
            greyed = (level.greyed_unlock_early_out and best is not None
                      and level.greyed_unlock_min_conf <= best.confidence < threshold)
            if not greyed:
                self._wait_for_next_frame(observed_at, level.unlock_search_interval)
            cut_short = greyed and self.context.wait_for_unlock_attempts + 1 < (
                level.unlock_search_attempts
            )
            missed = flow.decide_wait_for_unlock(
                self.context, level, flow.WaitForUnlockObservation(False, None, greyed)
            )
            if missed != State.WAIT_FOR_UNLOCK:  # attempts exhausted: back to the economy loop
                self.context.nl_greyed_exits += int(cut_short)
                self._note_unlock_miss(best)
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
                self._note_unlock_miss(best)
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
        observed_at = self._clock()
        if self._progress is not None:
            self._progress.checkpoint(boost=self._vision.boost_level(frame))
        city = self._handle_city_arrival(frame)
        if flow.confirm_restaurant(self.context, not city and self._vision.restaurant_start(frame)):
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
        self._wait_for_next_frame(observed_at, self._config.level_transition.unlock_search_interval)
        return State.CONFIRM_RESTAURANT

    def _strategy_scroll(self, direction: int) -> bool | None:
        """False means unchanged views; True means changed/uncertain; None cancels the attempt."""
        scroll = self._config.scroll
        budget = _sweep_gestures(scroll)
        if self.context.strategy_sweep_moves >= budget:
            raise _ViewportError(
                f"Station search exhausted the configured scroll sweep ({budget} gestures)")
        before = self._vision.capture()
        x, y = self._config.click_targets.scroll_start_pos
        distance = round(scroll.pixel_step * scroll.distance_ratio)
        destination = y - direction * distance
        moved = self._input.drag(x, y, x, destination, duration=scroll.duration)
        if not moved:
            return None
        self.context.strategy_sweep_moves += 1
        logger.info("Station scroll %s (mouse drag %s): %s/%s sweep gestures",
                    "down" if direction > 0 else "up", "up" if direction > 0 else "down",
                    self.context.strategy_sweep_moves, budget)
        self.context.invalidate_viewport()
        if not self._sleep(scroll.post_scroll_settle):
            return None
        interval = self._config.strategy.target_observation_interval
        # Use the mandatory pause to separate the first pair of camera observations.
        settled = self._vision.capture() if scroll.interval_pause >= interval else None
        older_at = self._clock()
        if not self._sleep(scroll.interval_pause):
            return None
        previous = self._vision.capture()
        previous_at = self._clock()
        still_samples = int(settled is not None and
                            self._vision.viewport_still(settled, previous) is True)
        samples = max(
            _VIEWPORT_MAX_SETTLE_SAMPLES,
            math.ceil(_VIEWPORT_MAX_SETTLE_SAMPLES * scroll.post_scroll_settle / interval),
        )
        for _ in range(samples):
            # Two consecutive still pairs must span a complete scrcpy frame gap.
            waited = (self._wait_for_next_frame(older_at, interval) if still_samples
                      else self._sleep(interval))
            if not waited:
                return None
            current = self._vision.capture()
            older_at, previous_at = previous_at, self._clock()
            still_samples = (still_samples + 1
                             if self._vision.viewport_still(previous, current) is True else 0)
            if still_samples >= _VIEWPORT_REQUIRED_STILL_SAMPLES:
                # Finish the ordinary asset cycle before another camera gesture.
                self.context.stats_from_find = True
                self.context.scan_boxes_after_scroll = True
                moved = self._vision.viewport_still(before, current) is not True
                self.context.still_gestures += int(not moved)
                return moved
            previous = current
        raise _ViewportError("Station viewport did not settle; recalibrate scroll pauses")

    def _handle_strategy_find(self, frame: np.ndarray) -> State:
        try:
            return self._strategy_locate(frame)
        except _ViewportError as exc:
            # Reset the station search in-flow, as an UNKNOWN panel does; off, step() self-stops
            # and the auto-resume takes over.
            if self._config.strategy.viewport_error_reset:
                self.context.invalidate_viewport()  # as stop() would
                raise _StationSearchReset(str(exc)) from exc
            raise

    def _strategy_sweep_direction(self) -> int:
        context = self.context
        remaining = context.strategy_sweep_moves
        scroll = self._config.scroll
        for cycle in range(1, scroll.max_cycles + 1):
            for direction in (1, -1):
                leg_length = cycle * scroll.increment_step
                if remaining < leg_length:
                    return direction
                remaining -= leg_length
        # The end pass: a final moving gesture can reach an edge without proving it stationary,
        # so the largest leg plus the edge checks go toward the phase's edge. _strategy_scroll
        # ends the search once the whole sweep (_sweep_gestures) is spent.
        return -1 if context.gameplay_phase == GameplayPhase.FIRST else 1

    def _strategy_targets(self, frame: np.ndarray) -> list[MatchCandidate]:
        """The stations this phase may tap: only those showing a red icon (owner rulings
        2026-12-04 for the alternation, 2026-12-07 for every phase)."""
        phase = self.context.gameplay_phase
        if phase in (GameplayPhase.FIRST, GameplayPhase.LAST):
            found, positional = self._vision.station_target_groups(frame, affordable=True)
        else:
            found = self._vision.station_targets(frame, affordable=True)
            positional = []
        targets = [target for target in found if self._is_clickable(target.center)]
        for target in positional:
            protected_last = (phase == GameplayPhase.LAST
                              and any(zone.contains(*target.center) for zone in
                                      self._config.forbidden_zones.event_zone_options.values()))
            if (self._is_clickable(target.center) or protected_last) and not any(
                math.dist(target.center, known.center) < self._config.red_icon.fast_min_distance
                for known in targets
            ):
                targets.append(target)
        return targets

    def _dismiss_station_panel(self, frame: np.ndarray) -> np.ndarray | None:
        previous_panel: BoundingBox | None = None
        for _ in range(_VIEWPORT_MAX_PANEL_DISMISSALS):
            if self._vision.station_panel(frame) == StationPanel.UNKNOWN:
                return frame
            panel = self._vision.station_panel_bounds(frame)
            if panel is None:
                raise ObservationError("Station panel bounds unavailable before localization")
            # An outside tap can select a different station instead of clearing the overlay.
            persistent = (
                previous_panel is not None and previous_panel.iou(panel) >= _VIEWPORT_SAME_PANEL_IOU
            )
            if not self._click_idle(panel, alternate=persistent, frame=frame):
                if (self.context.state_attempt >= self._config.upgrade_station.search_attempts
                        and not self._stop_requested.is_set()
                        and self._input.is_target_foreground()):
                    raise ObservationError("No safe dismissal input before viewport localization")
                return None
            self.context.dismissals += 1
            if not self._sleep(self._config.scrcpy_recovery.action_settle_delay):
                return None
            previous_panel = panel
            frame = self._vision.capture()
            if self._vision.station_panel(frame) == StationPanel.UNKNOWN:
                if not self._sleep(self._config.scrcpy_recovery.action_settle_delay):
                    return None
                frame = self._vision.capture()
                if self._vision.station_panel(frame) != StationPanel.UNKNOWN:
                    self.context.dismiss_reopens += 1
        if self._vision.station_panel(frame) != StationPanel.UNKNOWN:
            raise _ViewportError("Station panel did not close before viewport localization")
        return frame

    def _reuse_station_anchor(
        self, frame: np.ndarray, anchor: Point, targets: list[MatchCandidate] | None = None,
    ) -> State:
        context = self.context
        reference = self._strategy_target_frame
        still = self._vision.viewport_still(reference, frame) if reference is not None else None
        tolerance = self._config.red_icon.fast_min_distance
        if (still is True and anchor[1] >= _MIN_STATION_TARGET_Y + tolerance
                and self._is_clickable(anchor)):
            context.current_red_icon_index = 0
            return State.CLICK_RED_ICON
        # ALTERNATE keeps its re-measured point: a near target above the panel room is not
        # snapped to, since reaching it would take a room scroll.
        alternating = context.gameplay_phase == GameplayPhase.ALTERNATE
        if targets is None:
            targets = self._strategy_targets(frame)
        current_target = next(
            (target for target in targets
             if math.dist(target.center, anchor) < tolerance
             and not (alternating and target.center[1] < _MIN_STATION_TARGET_Y)),
            None,
        )
        if current_target is None:
            if still is False:
                context.invalidate_viewport()
                context.strategy_seek = True
                context.restart_camera_search()
            elif (still is True and anchor[1] >= _MIN_STATION_TARGET_Y
                  and self._is_clickable(anchor)):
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
            return self._scroll_station_into_view(current_target, frame)
        self._strategy_target_frame = frame
        context.strategy_anchor = current_target.center
        context.red_icons = [current_target]
        context.current_red_icon_index = 0
        return State.CLICK_RED_ICON

    def _scroll_station_into_view(self, target: MatchCandidate, before: np.ndarray) -> State:
        """Scroll the camera up so a station above the panel band (or in a forbidden zone)
        slides down to a tappable point. _EDGE_STILL_CHECKS still gestures in a row: it is stuck
        at the route's top edge, so the station search resets in-flow."""
        context = self.context
        moved = self._strategy_scroll(_CAMERA_UP)
        if moved is None:
            return State.FIND_RED_ICONS
        if not moved:
            context.strategy_stationary_count += 1
            if context.strategy_stationary_count >= _EDGE_STILL_CHECKS:
                raise _ViewportError(
                    "Station cannot be scrolled clear of the HUD or a forbidden zone")
            return State.UPGRADE_STATS
        context.strategy_stationary_count = 0
        observation = self._observe_station_targets(
            self._vision.capture(), fresh_entry=False, prefer_visible=True,
        )
        if isinstance(observation, State):
            return observation
        if observation is None:
            return State.UPGRADE_STATS
        after, candidates = observation
        shift = self._vision.viewport_shift(before, after)
        if shift is None:
            return State.UPGRADE_STATS
        x, y = target.center[0] + shift[0], target.center[1] + shift[1]
        bottom = self._vision.world_bottom(after)
        if not (0 <= x < after.shape[1] and _MIN_STATION_TARGET_Y <= y < bottom
                and self._is_clickable((x, y))):
            return State.UPGRADE_STATS
        nearby = [
            candidate for candidate in candidates
            if _MIN_STATION_TARGET_Y <= candidate.center[1] < bottom
            and self._is_clickable(candidate.center)
            and math.dist(candidate.center, (x, y)) < self._config.red_icon.fast_min_distance
        ]
        if len(nearby) == 1:
            self._lock_station_target(nearby[0], after)
        return State.UPGRADE_STATS

    def _observe_station_targets(
        self, frame: np.ndarray, *, fresh_entry: bool, prefer_visible: bool,
    ) -> tuple[np.ndarray, list[MatchCandidate]] | State | None:
        context = self.context
        can_confirm = (
            not context.strategy_seek or fresh_entry
            or context.strategy_stationary_count >= _EDGE_STILL_CHECKS
        )
        if not can_confirm and not prefer_visible:
            return frame, []

        observed_at = self._clock()
        views = [self._strategy_targets(frame)]
        if not can_confirm and not views[0]:
            return frame, []

        # Two of three views reject transient effects while allowing one occluded observation.
        fresh = frame
        for _ in range(2):
            if not self._wait_for_next_frame(
                observed_at, interval=self._config.strategy.target_observation_interval,
            ):
                return None
            fresh = self._vision.capture()
            observed_at = self._clock()
            if (renovation := self._candidate_renovation_footer(fresh)) is not None:
                return renovation
            if self._vision.station_panel(fresh) != StationPanel.UNKNOWN:
                return None
            views.append(self._strategy_targets(fresh))
            if len(views) != 2 or not views[0]:
                continue
            if sorted(
                (candidate.template_name, candidate.center) for candidate in views[0]
            ) == sorted((candidate.template_name, candidate.center) for candidate in views[1]):
                break
            if context.gameplay_phase == GameplayPhase.LAST:
                # Changes in other stations need no extra scan if LAST itself agrees in both.
                width = frame.shape[1]
                earlier, latest = (
                    flow.strategy_target(context, view, viewport_width=width) for view in views
                )
                if (earlier is not None and latest is not None
                        and (earlier.center, earlier.template_name)
                        == (latest.center, latest.template_name)):
                    confirmed = flow.confirmed_station_targets(
                        views, self._config.red_icon.fast_min_distance,
                    )
                    if flow.strategy_target(context, confirmed, viewport_width=width) == latest:
                        return fresh, confirmed
        return fresh, flow.confirmed_station_targets(views, self._config.red_icon.fast_min_distance)

    def _keep_waiting_panel(self, bounds: BoundingBox | None) -> None:
        """A LOCKED read on the tracked station: leave its panel open for FIND to re-read."""
        context = self.context
        if (bounds is not None and context.strategy_anchor is not None
                and context.target_viewport == context.viewport):
            context.waiting_panel = (context.strategy_anchor, context.viewport, bounds)

    def _reread_waiting_panel(self, frame: np.ndarray) -> State | None:
        """The tracked station's panel was left open on a LOCKED (grey) read: read it again where
        it is, as CHECK_UNLOCK does after a tap, instead of dismissing it and tapping the station
        again (owner ruling 2026-12-06). None: take the usual dismiss-and-tap path."""
        context = self.context
        waiting, context.waiting_panel = context.waiting_panel, None
        if waiting is None or not self._waiting_panel_current(waiting[0], waiting[1]):
            return None
        view = frame[: self._config.capture_regions.max_search_y]  # CHECK_UNLOCK's frame height
        bounds = self._vision.station_panel_bounds(view)
        if bounds is None or bounds.iou(waiting[2]) < _WAITING_PANEL_MIN_IOU:
            return None
        panel = self._vision.station_panel(view)
        if panel == StationPanel.UNKNOWN:
            return None
        context.rereads += 1
        return self._check_unlock_on(view, panel)

    def _waiting_panel_current(self, anchor: Point, viewport: int) -> bool:
        """Still the same tracked station and view, outside ALTERNATE (its own turn rules gate
        every tap), and the first station's time limit not due (that must still start the
        detour)."""
        context = self.context
        return (context.gameplay_phase != GameplayPhase.ALTERNATE
                and anchor == context.strategy_anchor
                and viewport == context.viewport == context.target_viewport
                and not flow.detour_due(context, self._clock(),
                                        self._config.strategy.first_station_timeout_seconds))

    def _strategy_locate(self, frame: np.ndarray) -> State:
        if (reread := self._reread_waiting_panel(frame)) is not None:
            return reread
        ready_frame = self._dismiss_station_panel(frame)
        if ready_frame is None:
            return State.FIND_RED_ICONS
        if (ready_frame is not frame
                and (renovation := self._candidate_renovation_footer(ready_frame)) is not None):
            return renovation
        if (tracked_state := self._continue_tracked_station(ready_frame)) is not None:
            return tracked_state
        context = self.context

        # ponytail: only confirmed arrivals reset the camera; manual resumes retain the sweep.
        fresh_entry = (context.strategy_fresh_entry > 0
                       and context.gameplay_phase == GameplayPhase.FIRST)
        context.strategy_fresh_entry = context.strategy_fresh_entry - 1 if fresh_entry else 0
        prefer_visible = (not self._config.strategy.camera_edge_checks_first
                          and context.gameplay_phase == GameplayPhase.FIRST)
        observation = self._observe_station_targets(
            ready_frame, fresh_entry=fresh_entry, prefer_visible=prefer_visible,
        )
        if observation is None:
            return State.FIND_RED_ICONS
        if isinstance(observation, State):
            return observation
        fresh, targets = observation
        if context.gameplay_phase == GameplayPhase.ALTERNATE:
            target = self._pick_detour_station(targets)
            if target is None:  # left for LAST, or nothing affordable on this turn yet
                return (self._detour_wait(DetourRole.SECOND)
                        if context.gameplay_phase == GameplayPhase.ALTERNATE
                        else State.FIND_RED_ICONS)
        else:
            target = flow.strategy_target(context, targets, viewport_width=ready_frame.shape[1])
        if fresh_entry:
            if target is None:
                context.stats_from_find = True
                return State.UPGRADE_STATS  # Recheck starter crates before the next bounded probe.
            context.strategy_fresh_entry = 0
            context.strategy_seek = False
            logger.info("Fresh FIRST verified across observations; skipping camera sweep")
        if (prefer_visible and context.strategy_seek and not fresh_entry and target is not None
                and self._vision.viewport_still(ready_frame, fresh) is not True):
            target = None
            context.strategy_stationary_count = 0
            logger.info("Visible station camera not yet stable; continuing bounded sweep")
        if context.strategy_seek and not fresh_entry:
            next_state = self._seek_station_edge(prefer_visible and target is not None)
            if next_state is not None:
                return next_state
        if target is None:
            return self._scroll_for_missing_station()
        if target.center[1] < _MIN_STATION_TARGET_Y or not self._is_clickable(target.center):
            # Leave room above the station for a complete Level/MAX panel below the HUD.
            return self._scroll_station_into_view(target, fresh)
        return self._lock_station_target(target, fresh)

    def _continue_tracked_station(self, ready_frame: np.ndarray) -> State | None:
        """What comes before any new station search: start the detour once FIRST ran out of time,
        keep ALTERNATE on its two stations, and re-tap the locked station only while it shows a red
        icon. None: nothing is tracked, so the search runs."""
        context = self.context
        if flow.start_detour(context, self._clock(),
                             self._config.strategy.first_station_timeout_seconds):
            # The first station's own view: its camera offset is measured against this frame.
            reference = self._strategy_target_frame
            self._detour_frames = {} if reference is None else {DetourRole.FIRST: reference}
            return self._scroll_into_detour()
        if (context.gameplay_phase == GameplayPhase.ALTERNATE
                and (switched := self._steady_detour(ready_frame)) is not None):
            return switched
        anchor = context.strategy_anchor
        if anchor is None or context.target_viewport != context.viewport or not context.red_icons:
            return None
        # The local look costs a few ms; the full scan (~150 ms) runs only when it sees no icon,
        # since only the full one also knows template-free arrows. None: the icon is there.
        targets = (None if self._vision.red_icon_near(ready_frame, anchor)
                   else self._strategy_targets(ready_frame))
        if (gated := self._gate_station_tap(ready_frame, targets)) is not None:
            return gated
        if context.strategy_anchor is None:
            return None  # The station lost its icon; re-pick from fresh observations.
        return self._reuse_station_anchor(ready_frame, anchor, targets)

    def _lock_station_target(self, target: MatchCandidate, frame: np.ndarray) -> State:
        context = self.context
        context.restart_camera_search()
        context.strategy_anchor = target.center
        context.target_viewport = context.viewport
        context.red_icons = [target]
        self._strategy_target_frame = frame
        context.current_red_icon_index = 0
        if target.template_name == "stationPosition":
            logger.info("Positional %s station fallback at %s; panel verification required",
                        context.gameplay_phase.value, target.center)
        if (context.gameplay_phase == GameplayPhase.ALTERNATE
                and len(context.detour_stations) < len(DetourRole)):
            context.detour_stations.append(target)
            self._detour_frames[DetourRole.SECOND] = frame
            context.detour_turn_at = self._clock()
            logger.info("Second station selected at %s; alternating with the first", target.center)
        elif (context.gameplay_phase == GameplayPhase.ALTERNATE
                and context.detour_role == DetourRole.SECOND):
            # Re-picked on this turn: its view, frame and clock stay those of the first pick.
            context.detour_stations[DetourRole.SECOND] = target
            logger.info("Second station re-picked at %s", target.center)
        elif context.gameplay_phase == GameplayPhase.FIRST and context.first_started_at is None:
            context.first_started_at = self._clock()  # the first-station timeout counts from here
        return State.CLICK_RED_ICON

    def _scroll_into_detour(self) -> State:
        """FIRST timed out (flow.start_detour): scroll down to the second station's view; it is
        picked on the next FIND, after the usual asset cycle that follows a scroll."""
        gestures = self._config.strategy.first_detour_scrolls_down
        self._log_phase_change(
            GameplayPhase.FIRST,
            f"first station not MAX in time; scrolling down {gestures} gesture(s)",
        )
        if self._detour_scroll(_CAMERA_DOWN, gestures) is False:
            # Nothing moved (0 gestures, or already at the bottom edge): both stations share this
            # view, and switching between them needs no scroll.
            self.context.detour_same_view = True
        return self._after_detour_scroll()

    def _detour_scroll(self, direction: int, gestures: int) -> bool | None:
        """Up to `gestures` station scrolls, stopping at an edge. None: cancelled (the camera may
        have moved); otherwise whether it moved."""
        moved_any = False
        for _ in range(gestures):
            moved = self._strategy_scroll(direction)
            if moved is None:
                return None
            if not moved:
                break
            moved_any = True
        return moved_any

    def _after_detour_scroll(self) -> State:
        # A landed gesture asks for the usual asset cycle; a cancelled first one leaves no flags.
        return (State.UPGRADE_STATS if self.context.scan_boxes_after_scroll
                else State.FIND_RED_ICONS)

    def _steady_detour(self, frame: np.ndarray) -> State | None:
        """Keep ALTERNATE on its two stations. Whenever the anchor is gone (a switch, an UNKNOWN
        reset, a resume, a moved camera) the station being worked is found again by re-measuring
        the camera offset to its stored view. A station that opens no panel within
        first_station_timeout_seconds is handed to the middle pass, and a column fallback past its
        limit leaves for LAST. Returns the state to run instead (a switch or a scroll), else None
        (go on with the locked station, or pick the second one from this view)."""
        context = self.context
        now = self._clock()
        deadline = context.detour_deadline
        if deadline is not None and now >= deadline:
            self._leave_detour("column station not MAX within the fallback limit")
            return None
        context.strategy_seek = False
        if len(context.detour_stations) < len(DetourRole):
            return None  # the second station is picked from this view
        limit = self._config.strategy.first_station_timeout_seconds
        started = context.detour_turn_at
        if (context.detour_stations[context.detour_role] is not None and started is not None
                and now - started >= limit):
            if context.detour_waiting:
                # The whole turn passed without a red icon: nothing was tapped, nothing to retire.
                # The clock restarts first, so a cancelled switch cannot count this turn twice.
                context.detour_idle_turns += 1
                context.detour_turn_at, context.detour_waiting = now, False
                if context.detour_idle_turns >= _DETOUR_IDLE_TURNS:
                    self._leave_detour(f"no red icon for {_DETOUR_IDLE_TURNS} turns in a row")
                    return None
                other = DetourRole(1 - context.detour_role)
                if context.detour_stations[other] is not None:
                    return self._switch_detour_role(other)
            else:
                context.invalidate_viewport()  # nothing, LAST included, taps the retired point
                self._retire_detour_station(
                    f"opened no panel in {limit:.0f} s; handed to the middle pass")
                if context.gameplay_phase != GameplayPhase.ALTERNATE:
                    return None
        role = flow.next_detour_role(context, self._config.strategy.first_detour_visits)
        if role is not None:
            return self._switch_detour_role(role)
        station = context.detour_stations[context.detour_role]
        tracked = (context.strategy_anchor is not None
                   and context.target_viewport == context.viewport and bool(context.red_icons))
        if tracked or station is None or context.detour_role == DetourRole.SECOND:
            # The second station is re-picked on every turn among stations showing a red icon.
            # ponytail: its column window stays the first pick's; net upward drift of more than
            # one gesture could let the first station through, and it would be affordable then.
            return None
        return self._relock_detour_station(station, frame)

    def _relock_detour_station(self, station: MatchCandidate, frame: np.ndarray) -> State | None:
        """Lock the station being worked where it is now: its stored point shifted by the camera
        offset measured between its stored view and this frame, instead of where the last scroll
        should have left it. None once locked; otherwise the state to run next. A corrected point
        under the HUD, too low or in a forbidden zone is scrolled clear first, never clicked. An
        offset that cannot be measured gets _DETOUR_SEARCH_SCROLLS gestures toward the station,
        then LAST."""
        context = self.context
        role = context.detour_role
        name = role.name.lower()
        reference = self._detour_frames.get(role)
        shift = None if reference is None else self._vision.viewport_shift(reference, frame)
        if shift is None:
            if context.detour_search_scrolls >= _DETOUR_SEARCH_SCROLLS:
                self._leave_detour(f"camera offset to the {name} station could not be measured")
                return None
            context.detour_search_scrolls += 1
            logger.info("Alternation: camera offset to the %s station not measurable; "
                        "search gesture %d/%d",
                        name, context.detour_search_scrolls, _DETOUR_SEARCH_SCROLLS)
            moved = self._strategy_scroll(_CAMERA_UP if role == DetourRole.FIRST else _CAMERA_DOWN)
            if moved is False:  # at the edge: no other view to search
                self._leave_detour(f"camera offset to the {name} station could not be measured")
                return None
            return State.UPGRADE_STATS if moved else State.FIND_RED_ICONS
        target = shifted_candidate(station, *shift)
        x, y = target.center
        if not 0 <= x < frame.shape[1]:
            self._leave_detour(f"the {name} station moved out of the view sideways")
            return None
        context.detour_search_scrolls = 0
        if (_MIN_STATION_TARGET_Y <= y < self._vision.world_bottom(frame)
                and self._is_clickable(target.center)):
            logger.info("Alternation: %s station re-measured: camera offset (%d, %d); %s -> %s",
                        name, *shift, station.center, target.center)
            self._lock_station_target(target, frame)
            return None
        # Bring it into the band below the HUD and clear of every forbidden zone before any tap.
        moved = self._strategy_scroll(_CAMERA_UP if y < frame.shape[0] // 2 else _CAMERA_DOWN)
        if moved is False:
            self._retire_detour_station("cannot be scrolled clear of the HUD or a forbidden zone")
            return State.FIND_RED_ICONS
        return State.UPGRADE_STATS if moved else State.FIND_RED_ICONS

    def _switch_detour_role(self, role: DetourRole) -> State:
        """Scroll to the other station; the next FIND re-measures where it landed
        (_relock_detour_station). The role flips only once every gesture has landed, so an
        interrupted switch keeps the role, its visits and its clock."""
        context = self.context
        strategy = self._config.strategy
        station = context.detour_stations[role]
        if station is None:  # next_detour_role only switches to a station still being worked
            return State.FIND_RED_ICONS
        upward = role == DetourRole.FIRST
        gestures = (0 if context.detour_same_view
                    else strategy.first_detour_scrolls_up if upward
                    else strategy.first_detour_scrolls_down)
        context.strategy_sweep_moves = 0  # every switch is a fresh, bounded camera move
        if self._detour_scroll(_CAMERA_UP if upward else _CAMERA_DOWN, gestures) is None:
            return self._after_detour_scroll()
        context.detour_role, context.detour_visits = role, 0
        context.detour_turn_at, context.detour_search_scrolls = self._clock(), 0
        context.detour_waiting = False
        context.invalidate_viewport()  # no gesture (same view) must not keep the old anchor
        logger.info("Alternation: switching to the %s station at %s (scrolled %s %d gesture(s))",
                    role.name.lower(), station.center, "up" if upward else "down", gestures)
        return self._after_detour_scroll()

    def _pick_detour_station(self, targets: list[MatchCandidate]) -> MatchCandidate | None:
        context = self.context
        target, column_only = flow.detour_target(
            context, targets, tolerance=self._config.red_icon.fast_min_distance,
            min_y=_MIN_STATION_TARGET_Y,
        )
        if len(context.detour_stations) == len(DetourRole) and (target is None or column_only):
            return None  # a later turn: nothing affordable outside the first's column yet; wait
        if target is None:
            self._leave_detour("no affordable station below the first one")
            return None
        if column_only and context.detour_deadline is None:
            # The pick may be the first station itself: no alternation, a short limit instead.
            context.detour_stations[DetourRole.FIRST] = None
            limit = self._config.strategy.first_detour_fallback_seconds
            context.detour_deadline = self._clock() + limit
            logger.info("Detour: only the first station's column is viable; %s gets %.0f s alone",
                        target.center, limit)
        context.detour_waiting = False
        return target

    def _gate_station_tap(
        self, frame: np.ndarray, targets: list[MatchCandidate] | None,
    ) -> State | None:
        """Every phase taps a locked station only while it shows a red icon (owner rulings
        2026-12-04 for the alternation, 2026-12-07 for every phase). targets: the phase's stations
        with an icon on this frame, or None when the local look already saw the icon. None: tap
        it (the reuse branch runs), or drop it and pick again from this view, scrolling the
        normal search when nothing shows an icon (owner 2026-12-07: no waiting outside the
        alternation); otherwise the alternation's wait on its first station."""
        context = self.context
        anchor = context.strategy_anchor
        tolerance = self._config.red_icon.fast_min_distance
        if anchor is not None and (targets is None or any(
                math.dist(t.center, anchor) < tolerance for t in targets)):
            context.detour_waiting = False
            return None
        phase = context.gameplay_phase
        if phase == GameplayPhase.ALTERNATE and context.detour_role == DetourRole.FIRST:
            reference = self._strategy_target_frame
            if reference is not None and self._vision.viewport_still(reference, frame) is False:
                context.invalidate_viewport()  # the camera moved: re-measure on the next FIND
            return self._detour_wait(DetourRole.FIRST)
        if phase != GameplayPhase.ALTERNATE:
            logger.info("Station: no red icon on the %s station at %s; picking again",
                        phase.value, anchor)
        context.strategy_anchor = context.target_viewport = None
        context.red_icons = []
        return None

    def _detour_wait(self, role: DetourRole) -> State:
        """No red icon on the station whose turn it is: run the boxes/stats cycle on this view (as
        for a greyed panel) and look again on the next FIND. The turn's clock decides when waiting
        ends (_steady_detour); nothing scrolls meanwhile."""
        context = self.context
        if not context.detour_waiting:
            logger.info("Alternation: no red icon on the %s station; waiting (boxes/stats) until "
                        "it shows or its turn ends", role.name.lower())
        context.detour_waiting = True
        context.stats_from_find = True
        return State.UPGRADE_STATS

    def _retire_detour_station(self, reason: str) -> None:
        context = self.context
        stations, role = context.detour_stations, context.detour_role
        station = stations[role] if role < len(stations) else None
        logger.info("Alternation: %s station at %s %s", role.name.lower(),
                    None if station is None else station.center, reason)
        flow.retire_detour_station(context)
        if context.gameplay_phase != GameplayPhase.ALTERNATE:
            self._log_phase_change(GameplayPhase.ALTERNATE, f"{role.name.lower()} station {reason}")

    def _leave_detour(self, reason: str) -> None:
        context = self.context
        flow.enter_last(context)
        context.strategy_anchor = context.target_viewport = None
        context.red_icons = []
        self._log_phase_change(GameplayPhase.ALTERNATE, reason)

    def _log_station_tap(self, panel: StationPanel) -> None:
        """One line per station tap (every phase): where, the icon evidence it was picked on, and
        what opened. A greyed panel after a tap means the icon was stale or not a station's."""
        context = self.context
        target = flow.current_red_icon_target(context)
        if target is None:
            return
        phase = context.gameplay_phase.value
        if context.gameplay_phase == GameplayPhase.ALTERNATE:
            phase += f"/{context.detour_role.name.lower()}"
        logger.info("Station tap: %s at %s [%s %.3f] -> panel %s", phase, target.center,
                    target.template_name, target.confidence, _TAP_VERDICTS[panel])

    def _log_phase_change(self, before: GameplayPhase, reason: str) -> None:
        started = self.context.first_started_at
        elapsed = "-" if started is None else f"{self._clock() - started:.1f}"
        logger.info("Station phase %s -> %s: %s (%s s since the first station's first selection)",
                    before.value, self.context.gameplay_phase.value, reason, elapsed)

    def _seek_station_edge(self, visible_target: bool) -> State | None:
        context = self.context
        if visible_target:
            context.strategy_seek = False
            logger.info("Stable visible %s station selected before camera sweep",
                        context.gameplay_phase.value)
            return None
        if context.strategy_stationary_count >= _EDGE_STILL_CHECKS:
            context.strategy_seek = False
            context.restart_camera_search()
            return None
        edge_direction = -1 if context.gameplay_phase == GameplayPhase.FIRST else 1
        # Verify a possible endpoint before the sweep reverses away from it.
        direction = (edge_direction if context.strategy_stationary_count == 1
                     else self._strategy_sweep_direction())
        moved = self._strategy_scroll(direction)
        if moved is not None:
            context.strategy_stationary_count = (
                context.strategy_stationary_count + 1 if not moved and direction == edge_direction
                else 0
            )
        return State.UPGRADE_STATS if moved is not None else State.FIND_RED_ICONS

    def _scroll_for_missing_station(self) -> State:
        """No station with a red icon in view: the next gesture of the scroll-config sweep."""
        moved = self._strategy_scroll(self._strategy_sweep_direction())
        return State.FIND_RED_ICONS if moved is None else State.UPGRADE_STATS

    def _end_unlock_sequence(self, *, completed: bool) -> None:
        """One New Level attempt is over, completed or given up: tally it against the way it was
        entered (footer badge or Open button, set by the handler that sent it to WAIT_FOR_UNLOCK).
        """
        context = self.context
        route = context.nl_route or NewLevelRoute.OTHER
        context.nl_route = None
        context.nl_attempts[route] = context.nl_attempts.get(route, 0) + 1
        if completed:
            context.nl_done[route] = context.nl_done.get(route, 0) + 1

    def _note_unlock_miss(self, best: MatchCandidate | None) -> None:
        self.context.nl_unlock_miss += 1
        # best_conf = the raw best `unlock` match, threshold not applied: low = nothing like the
        # button on screen, 0.85-0.90 = the button there but greyed out (cash or a requirement is
        # short). via = the way in (footer badge or Open button). Diagnostics only.
        logger.info(
            "New level: unlock button not found (miss %d, levels=%d, best_conf=%s) via=%s",
            self.context.nl_unlock_miss,
            self.context.total_levels_completed,
            "-" if best is None else f"{best.confidence:.3f}",
            self.context.nl_route or "-",
        )
