"""Pure per-state decision functions: given the current FlowContext and an already-gathered
observation (capture + template matching + a single click/hold/scroll attempt — all real I/O
performed by the orchestration layer, never here), decide the next State and update the
counters that belong to the flow, not to any single handler.

Every function below is a direct, branch-for-branch transcription of v1's bot.py (see
../eatventure-autobot-v1/bot.py), by deliberate decision: this codebase's state-handler flow and
sequence follows v1's exactly, including branches where an earlier revision of this file
deliberately synthesized a different (sometimes improved) behavior. Attempt caps v1 never had
(on CHECK_UNLOCK, UPGRADE_STATS, SCROLL, and both CHECK_NEW_LEVEL branches) have been removed to
match — those states are unbounded self-loops or single-shot misses in v1, relying solely on the
same-state watchdog (resilience/watchdog.py) as the backstop.

Deliberate, user-confirmed exceptions to v1 parity -- do NOT "fix" these in a future parity pass:
  * The approved throughput plan counts only visually confirmed restaurant arrivals. A footer
    renovation action enters CONFIRM_RESTAURANT; opening a new restaurant's first station never
    counts a completion. Strategy mode adds MAX-confirmed first/last/reverse-middle ordering.
  * CHECK_NEW_LEVEL keeps its verification scroll (v1 dropped it in 12e397a; restored in v2 by
    choice, see runtime/bot.py:_perform_new_level_verification_scroll).
  * HOLD_UPGRADE_STATION failures count toward consecutive_failed_upgrade_searches, and that
    counter resets only on a completed hold (v1 resets it on a station find, which leaves a
    found-but-never-held station looping FIND_RED_ICONS<->OPEN_BOXES forever).
  * The hold monitor rejects a station match far from the held position (live-verified false
    positive on the MAX-state popup), which v1 has no equivalent of.
  * Pixel-calibration config (click targets, zones, footer zone bounds) is v2's own, not v1's.
  * The no-work loop is FIND_RED_ICONS -> UPGRADE_STATS -> OPEN_BOXES -> SCROLL -> OPEN_BOXES ->
    FIND_RED_ICONS (v1: FIND_RED_ICONS -> OPEN_BOXES -> SCROLL -> FIND_RED_ICONS): a stats-badge
    look on every no-icon pass, and a crate scan right after every landed scroll. After a completed
    hold, a stats miss still goes straight to SCROLL, as in v1.
  * WAIT_FOR_UNLOCK stops retrying as soon as the Unlock button is on screen but greyed out (v1
    always makes unlock_search_attempts tries): measured, 83% of its misses are that greyed button
    and retrying for ~4 s never enabled it (LevelTransitionConfig.greyed_unlock_early_out).
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass

from eatventure_autobot.domain.config import (
    DEFAULT_STATION_MATCH_DISTANCE,
    FlowTimingConfig,
    LevelTransitionConfig,
    StationLayout,
    UpgradeStationConfig,
)
from eatventure_autobot.domain.state import GameplayPhase, State, StationPanel
from eatventure_autobot.domain.types import MatchCandidate, Point
from eatventure_autobot.state.context import (
    ROW_DEDUPE_DISTANCE,
    ROW_PROXIMITY_DISTANCE,
    FlowContext,
)

# --- FIND_RED_ICONS -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RedIconScanObservation:
    new_level_button_found: bool
    new_level_footer_icon_found: bool
    red_icons: tuple[MatchCandidate, ...]


def red_icon_priority_key(
    context: FlowContext, candidate: MatchCandidate
) -> tuple[int, int, float]:
    """Verified ordering: rows that previously produced a real upgrade come first, then
    top-to-bottom, then by descending confidence."""
    y = candidate.center[1]
    near_productive_row = any(
        abs(y - row) < ROW_PROXIMITY_DISTANCE for row in context.successful_red_icon_rows
    )
    return (0 if near_productive_row else 1, y, -candidate.confidence)


def sort_red_icons_by_priority(
    context: FlowContext, candidates: Iterable[MatchCandidate]
) -> list[MatchCandidate]:
    return sorted(candidates, key=lambda candidate: red_icon_priority_key(context, candidate))


def decide_find_red_icons(context: FlowContext, obs: RedIconScanObservation) -> State:
    # Verified v1 behavior: work_done resets unconditionally on every FIND_RED_ICONS entry, before
    # any branch below — it tracks "did this find->...->open_boxes cycle do anything productive,"
    # not a run-lifetime flag.
    context.work_done = False
    if obs.new_level_button_found:
        context.cycle_counter = 0
        return State.TRANSITION_LEVEL
    if obs.new_level_footer_icon_found:
        # Verified v1 behavior (_state_from_red_icon_scan): a fresh footer sighting always makes
        # CHECK_NEW_LEVEL confirm the icon itself, never trust an earlier pass's confirmation.
        context.new_level_red_icon_verified = False
        return State.CHECK_NEW_LEVEL
    if not obs.red_icons:
        # No-work loop: the stats badge gets a look before the crate scan (see
        # FlowContext.stats_from_find for why the next step must know where it came from).
        context.stats_from_find = True
        return State.UPGRADE_STATS
    context.red_icons = sort_red_icons_by_priority(context, obs.red_icons)
    context.current_red_icon_index = 0
    context.cycle_counter = 0
    # Verified v1 behavior: work_done is set True the moment icons are queued, before any click is
    # attempted — not only after a click succeeds.
    context.work_done = True
    return State.CLICK_RED_ICON


# --- CLICK_RED_ICON ------------------------------------------------------------------------


def has_more_red_icons(context: FlowContext) -> bool:
    return context.current_red_icon_index < len(context.red_icons)


def current_red_icon_target(context: FlowContext) -> MatchCandidate | None:
    if not has_more_red_icons(context):
        return None
    return context.red_icons[context.current_red_icon_index]


def decide_click_red_icon(context: FlowContext, click_succeeded: bool) -> State:
    if click_succeeded:
        return State.CHECK_UNLOCK
    context.current_red_icon_index += 1
    if not has_more_red_icons(context):
        return State.OPEN_BOXES
    return State.CLICK_RED_ICON


# --- CHECK_UNLOCK ----------------------------------------------------------------------------


def decide_check_unlock(unlock_button_found: bool, click_succeeded: bool | None) -> State:
    # Verified v1 behavior: no attempt cap here — a stuck click-retry loop is bounded only by the
    # same-state watchdog, matching every other unbounded branch v1 relies on it for.
    if not unlock_button_found or click_succeeded:
        return State.SEARCH_UPGRADE_STATION
    return State.CHECK_UNLOCK


# --- SEARCH_UPGRADE_STATION ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UpgradeStationSearchObservation:
    found: bool
    position: Point | None
    attempt_number: int  # 1-based


def decide_search_upgrade_station(
    context: FlowContext, config: UpgradeStationConfig, obs: UpgradeStationSearchObservation
) -> State:
    if obs.found:
        context.upgrade_station_pos = obs.position
        context.upgrade_found_in_cycle = True
        # Deliberately NOT resetting consecutive_failed_upgrade_searches here (moved to
        # decide_hold_upgrade_station's genuine-completion branch, see comment there): a station
        # that is found every cycle but never successfully held would otherwise re-zero this
        # counter on every pass, before the hold below ever gets a chance to increment it past 1.
        context.cycle_counter = 0
        return State.HOLD_UPGRADE_STATION
    if obs.attempt_number >= config.search_attempts:
        context.consecutive_failed_upgrade_searches += 1
        return State.OPEN_BOXES
    return State.SEARCH_UPGRADE_STATION


# --- HOLD_UPGRADE_STATION ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UpgradeHoldObservation:
    target_available: bool  # stored position exists and is not inside a forbidden zone
    verification_passed: bool  # the station was still visible on a fresh verification frame
    hold_completed: bool  # hold_at() returned True (covers both timeout and early interrupt)
    post_hold_actions_succeeded: bool = True  # the post-hold idle click and settle delay
    verified_position: Point | None = None  # the freshly re-detected position, when verified


def decide_hold_upgrade_station(
    context: FlowContext, config: FlowTimingConfig, obs: UpgradeHoldObservation
) -> State:
    # Intentional deviation from literal v1 parity (v1 has this exact gap too, unfixed): a red
    # icon whose station is found every SEARCH but never actually holds/clicks successfully would
    # otherwise loop FIND_RED_ICONS<->OPEN_BOXES forever, since nothing here used to touch this
    # counter and the same-state watchdog never fires (the state keeps changing every tick).
    # Reusing consecutive_failed_upgrade_searches feeds the existing OPEN_BOXES->SCROLL escape
    # (failed_searches_before_scroll) without adding a new counter or config value -- but it only
    # resets on a genuinely COMPLETED hold below, not on decide_search_upgrade_station's "found"
    # branch, so repeated hold failures actually accumulate across cycles instead of being
    # re-zeroed by the very next search success.
    if not obs.target_available:
        context.consecutive_failed_upgrade_searches += 1
        return State.OPEN_BOXES
    if not obs.verification_passed:
        # Verified: the verification helper itself clears both of these before bailing.
        context.upgrade_station_pos = None
        context.upgrade_found_in_cycle = False
        context.consecutive_failed_upgrade_searches += 1
        return State.OPEN_BOXES
    # Replace the stored position with the freshly-verified one: if the hold below fails without
    # clearing it (next branch), the next attempt should retry against the accurate position.
    context.upgrade_station_pos = obs.verified_position
    # Verified v1 behavior: the red icon's row is learned as soon as its station verifies, before
    # the hold, so it is remembered even if the hold below then fails.
    current = current_red_icon_target(context)
    if current is not None:
        context.remember_successful_red_icon_row(current.center[1])
    if not obs.hold_completed:
        # Verified: a failed hold returns without clearing the stored position.
        context.consecutive_failed_upgrade_searches += 1
        return State.OPEN_BOXES
    # The hold actually completed: real progress, so clear the streak here rather than at
    # decide_search_upgrade_station's "found" branch (see comment there).
    context.consecutive_failed_upgrade_searches = 0
    context.upgrade_station_pos = None
    context.holds_completed += 1
    context.box_only_passes = 0  # a purchase is progress: the dead-loop guard starts over
    context.idle_scrolls = 0
    if not obs.post_hold_actions_succeeded:
        return State.OPEN_BOXES
    context.upgrade_station_counter += 1
    if context.upgrade_station_counter >= config.upgrades_before_stats:
        context.upgrade_station_counter = 0
        return State.UPGRADE_STATS
    return State.OPEN_BOXES


# --- UPGRADE_STATS ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StatsIconObservation:
    new_level_button_found: bool
    stats_icon_found: bool
    # Entered from FIND_RED_ICONS (the no-work loop) rather than after a completed hold.
    from_find: bool = False


def decide_upgrade_stats(context: FlowContext, obs: StatsIconObservation) -> State:
    # Verified v1 behavior: single-shot, no retry. After a hold a miss goes straight to SCROLL; in
    # the no-work loop (from_find) it goes to OPEN_BOXES, and that loop's own scroll comes after it.
    if obs.new_level_button_found:
        return State.TRANSITION_LEVEL
    context.stats_checks += 1
    if not obs.stats_icon_found:
        tracked = (context.strategy_anchor is not None
                   and context.target_viewport == context.viewport)
        return State.OPEN_BOXES if obs.from_find or tracked else State.SCROLL
    context.stats_hits += 1
    # Verified v1: the idle-pass counter clears the moment the stats icon is confirmed, before
    # any of the panel clicks below it (which then always end at OPEN_BOXES regardless).
    context.cycle_counter = 0
    # A hit after a hold is progress. A hit found by the idle loop is NOT: a badge that stays up
    # would zero the stall counter every cycle, so the early probe and the stall alert would never
    # fire, and a frozen frame that shows the badge would never be relaunched.
    if not obs.from_find:
        context.idle_scrolls = 0
    return State.OPEN_BOXES


# --- OPEN_BOXES ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BoxCycleObservation:
    new_level_button_found: bool
    boxes_opened: int = 0
    # The scan that follows a landed scroll (FlowContext.scan_boxes_after_scroll).
    after_scroll: bool = False


def decide_open_boxes(
    context: FlowContext,
    config: UpgradeStationConfig,
    max_idle_pass_attempts: int,
    obs: BoxCycleObservation,
) -> State:
    if obs.new_level_button_found:
        return State.TRANSITION_LEVEL
    if obs.boxes_opened > 0:
        context.work_done = True
        context.cycle_counter = 0
        context.boxes_opened_total += obs.boxes_opened
        context.idle_scrolls = 0
        # Deliberate deviation from v1 (which never scrolls while boxes keep opening): live logs
        # showed a stuck "box" re-clicked for hours, work_done re-arming every pass, so SCROLL
        # (and with it every off-screen upgrade) was starved and the same-state watchdog never
        # fired because the state changes each tick. Zero-box passes do not reset the count, so an
        # alternating stuck target can't dodge it.
        # ponytail: interleave only. A UI-fixed stuck target still burns (K-1)/K of passes;
        # upgrade path: ignore a position clicked K times in a row (positions are logged on trip).
        context.box_only_passes += 1
        if obs.after_scroll:
            context.post_scroll_boxes += obs.boxes_opened
        # The post-scroll pass never trips the guard: it must never answer SCROLL (see below).
        if context.box_only_passes >= config.max_box_only_passes and not obs.after_scroll:
            context.box_only_passes = 0
            context.box_guard_trips += 1
            return State.SCROLL

    if obs.after_scroll:
        # The scan right after a landed scroll is not an idle pass. Run through the ladder below it
        # would count one, answer SCROLL again, and FIND_RED_ICONS would never run (scroll forever);
        # so it always hands back to the red-icon scan, leaving work_done and the failed-search and
        # upgrade-found triggers for the next ordinary OPEN_BOXES pass.
        context.cycle_counter = 0
        return State.FIND_RED_ICONS

    # Verified transcription of _next_state_after_box_cycle. Each branch's counter reset is
    # load-bearing: without them the triggering condition stays true and the bot re-enters the
    # same branch on every subsequent box cycle.
    if context.consecutive_failed_upgrade_searches >= config.failed_searches_before_scroll:
        context.consecutive_failed_upgrade_searches = 0
        context.cycle_counter = 0
        return State.SCROLL
    if context.upgrade_found_in_cycle:
        context.upgrade_found_in_cycle = False
        context.cycle_counter = 0
        return State.FIND_RED_ICONS
    if context.work_done:
        context.cycle_counter = 0
        return State.FIND_RED_ICONS
    if context.strategy_anchor is not None and context.target_viewport == context.viewport:
        # Keep the selected station during an income wait. FIND still verifies its camera;
        # the failed-search and repeated-box escape guards above retain priority.
        context.cycle_counter = 0
        return State.FIND_RED_ICONS
    context.cycle_counter += 1
    if context.cycle_counter >= max(1, max_idle_pass_attempts):
        context.cycle_counter = 0
        return State.SCROLL
    return State.FIND_RED_ICONS


# --- SCROLL ------------------------------------------------------------------------------------


def decide_scroll(context: FlowContext, scroll_succeeded: bool) -> State:
    # Verified v1 behavior: no attempt cap on a drag failure — the same-state watchdog is the only
    # backstop, matching v1's unbounded self-loop here.
    if not scroll_succeeded:
        return State.SCROLL
    context.cycle_counter = 0
    context.box_only_passes = 0
    # Progress elsewhere (box opened, hold, stats, level) zeroes this; a run of landed scrolls
    # with none of those is the stall the alert in EatventureBot._handle_scroll reports.
    context.idle_scrolls += 1
    # The post-scroll crate scan runs before the next red-icon scan (see decide_open_boxes).
    context.scan_boxes_after_scroll = True
    return State.OPEN_BOXES


# --- CHECK_NEW_LEVEL -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NewLevelVerificationObservation:
    verified: bool
    button_click_succeeded: bool | None
    transition_click_succeeded: bool | None
    # None when no verification scroll was attempted this cycle (already verified from an earlier
    # pass, so the scroll+rescan branch was skipped); False when the restored verification-scroll
    # drag (or one of its settle sleeps) failed — distinct from a completed rescan finding no
    # icon, and distinct from the click-retry tail's own False fields below.
    scroll_succeeded: bool | None = None


def decide_check_new_level(context: FlowContext, obs: NewLevelVerificationObservation) -> State:
    # Verified v1 behavior: the verify phase gives up on the very first miss (no retry loop), and
    # the click-retry tail loops unboundedly (watchdog-only) — neither branch counts attempts.
    # A failed verification-scroll drag self-loops the same unbounded way, without touching
    # new_level_red_icon_verified or the search cycle.
    if obs.scroll_succeeded is False:
        return State.CHECK_NEW_LEVEL
    if not obs.verified:
        context.reset_search_cycle()
        return State.FIND_RED_ICONS
    context.new_level_red_icon_verified = True
    if obs.button_click_succeeded is False or obs.transition_click_succeeded is False:
        return State.CHECK_NEW_LEVEL
    return State.CONFIRM_RESTAURANT


# --- TRANSITION_LEVEL ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TransitionLevelObservation:
    found: bool
    attempt_number: int
    click_succeeded: bool | None


def decide_transition_level(
    context: FlowContext, config: LevelTransitionConfig, obs: TransitionLevelObservation
) -> State:
    if not obs.found:
        if obs.attempt_number >= config.search_attempts:
            context.reset_search_cycle()
            return State.FIND_RED_ICONS
        return State.TRANSITION_LEVEL
    if obs.click_succeeded is False:
        return State.CHECK_NEW_LEVEL
    return State.WAIT_FOR_UNLOCK


# --- WAIT_FOR_UNLOCK -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WaitForUnlockObservation:
    unlock_found: bool
    click_succeeded: bool | None
    # The button is on screen but greyed out (a raw match just under the gate, see
    # LevelTransitionConfig.greyed_unlock_early_out): more tries cannot enable it, so a miss that
    # is greyed ends the sequence like the last allowed try.
    unlock_greyed: bool = False


def decide_wait_for_unlock(
    context: FlowContext, config: LevelTransitionConfig, obs: WaitForUnlockObservation
) -> State:
    # Success is checked before the attempt cap below: the cap exists to bound consecutive
    # failures, not to discard a real success that happens to land on the last allowed attempt.
    if obs.unlock_found and obs.click_succeeded:
        context.reset_search_cycle()
        return State.FIND_RED_ICONS

    context.wait_for_unlock_attempts += 1
    if obs.unlock_greyed or context.wait_for_unlock_attempts >= config.unlock_search_attempts:
        context.reset_search_cycle()
        return State.FIND_RED_ICONS
    return State.WAIT_FOR_UNLOCK


def confirm_restaurant(context: FlowContext, start_visible: bool) -> bool:
    if not context.transition_pending:
        return False
    if not start_visible:
        context.transition_departed = True
    context.transition_confirmations = (
        context.transition_confirmations + 1 if start_visible and context.transition_departed else 0
    )
    if context.transition_confirmations < 2:
        return False
    context.transition_pending = False
    context.total_levels_completed += 1
    context.idle_scrolls = 0
    context.reset_search_cycle()
    context.reset_restaurant()
    return True


def confirmed_station_targets(
    views: list[list[MatchCandidate]], tolerance: float,
) -> list[MatchCandidate]:
    """Keep stations seen in multiple frames, preferring the newest coordinates."""
    targets: list[MatchCandidate] = []
    for index in reversed(range(len(views))):
        for candidate in views[index]:
            confirmed = any(
                other_index != index and any(
                    math.dist(candidate.center, other.center) < tolerance for other in other_view
                )
                for other_index, other_view in enumerate(views)
            )
            if confirmed and not any(
                math.dist(candidate.center, target.center) < tolerance for target in targets
            ):
                targets.append(candidate)
    return targets


def station_order(points: Iterable[Point]) -> list[Point]:
    """Read a row left to right. Template-center jitter is measured from the top of that row."""
    by_height = sorted(points, key=lambda point: point[1])
    ordered: list[Point] = []
    start = 0
    while start < len(by_height):
        end = start + 1
        row_end = by_height[start][1] + ROW_DEDUPE_DISTANCE
        while end < len(by_height) and by_height[end][1] < row_end:
            end += 1
        ordered.extend(sorted(by_height[start:end]))
        start = end
    return ordered


def _layout_endpoints(
    layouts: tuple[StationLayout, ...], stations: list[Point], tolerance: float,
) -> tuple[Point | None, Point | None]:
    matches: list[tuple[Point | None, Point | None]] = []
    for layout in layouts:
        if len(layout.stations) != len(stations):
            continue
        positions: dict[Point, Point] = {}
        for expected in layout.stations:
            nearby = [point for point in stations if math.dist(expected, point) < tolerance]
            if len(nearby) != 1:
                break
            positions[expected] = nearby[0]
        if len(set(positions.values())) == len(stations):
            matches.append((positions[layout.first] if layout.first is not None else None,
                            positions[layout.last] if layout.last is not None else None))
    return matches[0] if len(matches) == 1 else (None, None)


def register_station_view(
    context: FlowContext, candidates: Iterable[MatchCandidate], tolerance: float,
) -> dict[Point, MatchCandidate]:
    """Associate fresh detections with world positions. Only this view can supply click targets."""
    survey = context.survey
    visible: dict[Point, MatchCandidate] = {}
    if survey.camera_y is None:
        return visible
    for candidate in candidates:
        x, y = candidate.center
        point = (x, y + survey.camera_y)
        nearest = min(survey.stations, key=lambda known: math.dist(point, known), default=None)
        if nearest is None or math.dist(nearest, point) >= tolerance:
            survey.stations.append(point)
            nearest = point
        visible[nearest] = candidate
    return visible


def _after_last(context: FlowContext) -> GameplayPhase:
    if context.first_station_deferred:
        return GameplayPhase.FINISH_FIRST
    return GameplayPhase.REVERSE_MIDDLE


def _bottom_right(stations: list[Point], first: Point | None) -> Point:
    bottom = max(y for _, y in stations)
    eligible = [point for point in stations if point != first] or stations
    # A late discovery or a FIRST override can leave FIRST alone on the lowest row.
    if all(bottom - y >= ROW_DEDUPE_DISTANCE for _, y in eligible):
        bottom = max(y for _, y in eligible)
    return max(point for point in eligible if bottom - point[1] < ROW_DEDUPE_DISTANCE)


def select_station(
    context: FlowContext, tolerance: float = DEFAULT_STATION_MATCH_DISTANCE,
) -> Point | None:
    survey = context.survey
    phase = context.gameplay_phase
    previous = survey.selected
    if previous is not None and phase not in (GameplayPhase.FIRST, GameplayPhase.LAST):
        return previous
    ordered = station_order(survey.stations)
    if not ordered:
        return None
    if survey.open_layouts and survey.bottom_verified:
        survey.first_override, survey.last_override = _layout_endpoints(
            survey.open_layouts, survey.stations, tolerance,
        )
    if phase == GameplayPhase.FIRST:
        # Reserving the provisional FIRST for LAST also makes FIRST depend on the full board.
        if survey.first is None and not survey.bottom_verified and any(
            layout.first is not None or (layout.last is not None and len(layout.stations) > 1
                                         and math.dist(ordered[0], layout.last) < tolerance)
            for layout in survey.open_layouts
        ):
            survey.selected = None
        else:
            survey.selected = survey.first or survey.first_override or next(
                (point for point in ordered if point != survey.last_override), ordered[0],
            )
    elif phase == GameplayPhase.SECOND:
        survey.selected = next((point for point in ordered if point != survey.first), None)
        if survey.selected is None and survey.bottom_verified:
            context.gameplay_phase = (GameplayPhase.ONLY_FIRST if context.first_station_deferred
                                      else GameplayPhase.REVERSE_MIDDLE)
            survey.selected = survey.first if survey.first not in survey.completed else None
    elif phase == GameplayPhase.LAST:
        if not survey.bottom_verified:
            return None
        last = survey.last_override
        if last is None or (last == survey.first and len(ordered) > 1):
            last = _bottom_right(ordered, survey.first)
        if last in survey.completed:
            context.gameplay_phase = _after_last(context)
        else:
            survey.selected = last
    if context.gameplay_phase in (GameplayPhase.FINISH_FIRST, GameplayPhase.ONLY_FIRST):
        survey.selected = survey.first
    if context.gameplay_phase == GameplayPhase.REVERSE_MIDDLE:
        if not survey.bottom_verified:
            return None
        survey.selected = next((p for p in reversed(ordered) if p not in survey.completed), None)
    if previous is not None and previous != survey.selected:
        context.clear_station_target()
    return survey.selected


def expire_first(context: FlowContext, now: float) -> bool:
    survey = context.survey
    if (context.gameplay_phase != GameplayPhase.FIRST or context.first_station_deadline is None
            or now < context.first_station_deadline):
        return False
    context.gameplay_phase = GameplayPhase.SECOND
    context.first_station_deferred = survey.first not in survey.completed
    context.first_station_deadline = survey.selected = None
    context.clear_station_target()
    context.reset_station_scrolls()
    return True


def observe_station(
    context: FlowContext, panel: StationPanel, captured_at: float, timeout: float,
) -> None:
    """The caller has verified the panel pointer against the station tapped in this viewport."""
    survey = context.survey
    selected = survey.selected
    if (selected is None or not context.station_tapped
            or context.target_viewport != context.viewport or context.strategy_anchor is None):
        return
    survey.authenticated.add(selected)
    phase = context.gameplay_phase
    if phase == GameplayPhase.FIRST and survey.first_started_at is None:
        survey.first = selected
        survey.first_started_at = captured_at
        # Even a sub-tick positive window includes its opening frame.
        context.first_station_deadline = max(captured_at + timeout,
                                             math.nextafter(captured_at, math.inf))
    if panel == StationPanel.MAX:
        survey.completed.add(selected)
        context.maxed_positions.add(context.strategy_anchor)
    if expire_first(context, captured_at) or panel != StationPanel.MAX:
        return
    if phase in (GameplayPhase.FIRST, GameplayPhase.SECOND):
        context.gameplay_phase = GameplayPhase.LAST
        survey.bottom_verified = False
    elif phase == GameplayPhase.LAST:
        context.gameplay_phase = _after_last(context)
    else:
        context.first_station_deferred = False
        context.gameplay_phase = GameplayPhase.REVERSE_MIDDLE
    context.first_station_deadline = survey.selected = None
    context.clear_station_target()
    context.reset_station_scrolls()
