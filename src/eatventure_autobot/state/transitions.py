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
    FlowTimingConfig,
    LevelTransitionConfig,
    UpgradeStationConfig,
)
from eatventure_autobot.domain.state import DetourRole, GameplayPhase, State, StationPanel
from eatventure_autobot.domain.types import MatchCandidate, Point
from eatventure_autobot.state.context import (
    ROW_DEDUPE_DISTANCE,
    ROW_PROXIMITY_DISTANCE,
    FlowContext,
)

# A restaurant counts once its start screen is seen this many times after the departure.
RESTAURANT_CONFIRMATIONS = 2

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
    # fire.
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
    if obs.boxes_opened > 0 and _count_opened_boxes(context, config, obs):
        return State.SCROLL

    if obs.after_scroll:
        # The scan right after a landed scroll is not an idle pass. Run through the ladder below it
        # would count one, answer SCROLL again, and FIND_RED_ICONS would never run (scroll forever);
        # so it always hands back to the red-icon scan, leaving work_done and the failed-search and
        # upgrade-found triggers for the next ordinary OPEN_BOXES pass.
        context.cycle_counter = 0
        return State.FIND_RED_ICONS
    return _next_after_box_cycle(context, config, max_idle_pass_attempts)


def _count_opened_boxes(
    context: FlowContext, config: UpgradeStationConfig, obs: BoxCycleObservation
) -> bool:
    """Books a pass that opened boxes; True when the OPEN_BOXES dead-loop guard trips."""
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
    if context.box_only_passes < config.max_box_only_passes or obs.after_scroll:
        return False
    context.box_only_passes = 0
    context.box_guard_trips += 1
    return True


def _next_after_box_cycle(
    context: FlowContext, config: UpgradeStationConfig, max_idle_pass_attempts: int
) -> State:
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
    if context.transition_confirmations < RESTAURANT_CONFIRMATIONS:
        return False
    context.transition_pending = False
    context.total_levels_completed += 1
    context.idle_scrolls = 0
    context.reset_search_cycle()
    context.invalidate_viewport()
    context.restart_route()
    context.strategy_seek = True
    context.restart_camera_search()
    context.strategy_reanchored = False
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


def strategy_target(
    context: FlowContext,
    candidates: Iterable[MatchCandidate],
    *,
    viewport_width: int | None = None,
) -> MatchCandidate | None:
    remaining = [c for c in candidates if not any(
        math.dist(c.center, point) < ROW_DEDUPE_DISTANCE for point in context.maxed_positions
    )]
    if not remaining:
        return None
    if context.gameplay_phase == GameplayPhase.LAST:
        unbuilt = [c for c in remaining if not c.template_name.startswith("stationBuilt")]
        last = unbuilt or remaining
        right = max(c.center[0] for c in last)
        column = [c for c in last if right - c.center[0] < ROW_DEDUPE_DISTANCE]
        endpoint = max(column, key=lambda c: (c.center[1], c.center[0]))
        # A lower terminal row can sit left of a middle counter in a narrow drive-through.
        if viewport_width is not None and right * 2 < viewport_width:
            bottom = max(c.center[1] for c in last)
            if bottom - endpoint.center[1] >= ROW_PROXIMITY_DISTANCE:
                row = [c for c in last if bottom - c.center[1] < ROW_DEDUPE_DISTANCE]
                return max(row, key=lambda c: (c.center[0], c.center[1]))
        return endpoint
    reverse = context.gameplay_phase != GameplayPhase.FIRST
    edge_y = (max if reverse else min)(c.center[1] for c in remaining)
    edge = next(c for c in remaining if c.center[1] == edge_y)
    row = [c for c in remaining if abs(c.center[1] - edge_y) < ROW_PROXIMITY_DISTANCE
           and (c.template_name.startswith("stationBuilt")
                == edge.template_name.startswith("stationBuilt")
                or max(c.bounding_box.y_min, edge.bounding_box.y_min)
                < min(c.bounding_box.y_max, edge.bounding_box.y_max))]
    return (max if reverse else min)(row, key=lambda c: (c.center[0], c.center[1]))


def observe_station(context: FlowContext, panel: StationPanel) -> None:
    if (panel != StationPanel.MAX or context.target_viewport != context.viewport
            or context.strategy_anchor is None):
        return
    context.maxed_positions.add(context.strategy_anchor)
    if context.gameplay_phase == GameplayPhase.FIRST:
        enter_last(context)
    elif context.gameplay_phase == GameplayPhase.ALTERNATE:
        retire_detour_station(context)
    elif context.gameplay_phase == GameplayPhase.LAST:
        context.gameplay_phase = GameplayPhase.REVERSE_MIDDLE
    context.strategy_anchor = None


# --- first-station timeout detour ----------------------------------------------------------------

def enter_last(context: FlowContext) -> None:
    """Seek the LAST station; the detour, if any, is over."""
    context.gameplay_phase = GameplayPhase.LAST
    context.strategy_seek = True
    context.restart_camera_search()
    context.clear_detour()


def detour_due(context: FlowContext, now: float, timeout: float) -> bool:
    """FIRST has run out of time with a valid lock: start_detour would act now. Timeout 0
    disables."""
    started = context.first_started_at
    return not (context.gameplay_phase != GameplayPhase.FIRST or timeout <= 0 or started is None
                or now - started < timeout or context.strategy_anchor is None
                or context.target_viewport != context.viewport or not context.red_icons)


def start_detour(context: FlowContext, now: float, timeout: float) -> bool:
    """FIRST ran out of time: switch to ALTERNATE with the first station stored as locked in its
    own view (the column rule's reference and the point a switch back re-locks); the second
    station is picked after the scroll down. Needs a valid FIRST lock; timeout 0 disables."""
    if not detour_due(context, now, timeout):
        return False
    context.gameplay_phase = GameplayPhase.ALTERNATE
    context.detour_stations = [context.red_icons[0]]
    context.detour_role = DetourRole.SECOND
    context.detour_visits = 0
    context.strategy_anchor = context.target_viewport = None
    context.red_icons = []
    context.strategy_seek = False
    context.restart_camera_search()
    return True


def detour_target(
    context: FlowContext, candidates: Iterable[MatchCandidate], *, tolerance: int, min_y: int,
) -> tuple[MatchCandidate | None, bool]:
    """The furthest candidate (lowest row, then rightmost: the non-FIRST strategy_target pick)
    with room for its panel. Candidates must already be affordable: ALTERNATE asks vision for
    stations showing a red icon only (station_targets(affordable=True)). A downward scroll moves the
    view straight up, so the first station can only be in its old column at or above its old row;
    candidates there are used only when nothing else is viable, and the second value says so (the
    caller then time-limits the pick, or ignores it on a later turn)."""
    viable = [c for c in candidates if c.center[1] >= min_y]
    stored = context.detour_stations[DetourRole.FIRST] if context.detour_stations else None
    first = None if stored is None else stored.center
    # ponytail: no camera tracking (unreliable on recorded pans); the window can also hold the
    # station just below the first, which is why a column pick only gets the fallback limit.
    in_column = [c for c in viable if first is not None
                 and abs(c.center[0] - first[0]) <= tolerance
                 and c.center[1] <= first[1] + tolerance]
    target = strategy_target(context, [c for c in viable if c not in in_column])
    if target is not None:
        return target, False
    fallback = strategy_target(context, in_column)
    return fallback, fallback is not None


def next_detour_role(context: FlowContext, visits_per_turn: int) -> DetourRole | None:
    """The station to switch to, or None to stay: switch once the current station is done or has
    had its visits this turn, as long as the other one is still being worked."""
    stations = context.detour_stations
    if context.gameplay_phase != GameplayPhase.ALTERNATE or len(stations) < len(DetourRole):
        return None
    other = DetourRole(1 - context.detour_role)
    if stations[other] is None:
        return None
    if stations[context.detour_role] is None or context.detour_visits >= visits_per_turn:
        return other
    return None


def count_detour_visit(context: FlowContext, now: float) -> None:
    """A panel opened on the station being worked: one visit, and the turn's clock restarts. A
    visit also ends any wait and the streak of turns without one."""
    context.detour_visits += 1
    context.detour_turn_at = now
    context.detour_idle_turns = 0
    context.detour_waiting = False


def retire_detour_station(context: FlowContext) -> None:
    """The station being worked is MAX or will not open: the other one is worked alone, and LAST
    follows once neither is left (the middle pass covers a station that would not open)."""
    stations = context.detour_stations
    if context.detour_role < len(stations):
        stations[context.detour_role] = None
    if all(station is None for station in stations):
        enter_last(context)
