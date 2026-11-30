"""Mutable per-run flow bookkeeping threaded through the pure transition functions in
transitions.py. Every field and every reset below is transcribed from a verified read of both
source repos' bot.py — in particular reset_search_cycle() clears strictly less than it looks like
it should (it does NOT clear work_done, red_icons, or the upgrade flags; only stop() does that,
via reset_run)."""

from collections import deque
from dataclasses import dataclass, field

from eatventure_autobot.domain.state import CashDetour, GameplayPhase
from eatventure_autobot.domain.types import MatchCandidate, Point

# Verified from both repos' red-icon priority bookkeeping: remember at most 24 productive rows,
# treat rows within 12px as the same row when recording, and within 50px as "near" when ranking.
REMEMBERED_ROW_LIMIT = 24
ROW_DEDUPE_DISTANCE = 12
ROW_PROXIMITY_DISTANCE = 50


@dataclass(frozen=True)
class LevelMark:
    """Cumulative tallies at one instant. run_s is time spent inside handlers (the metrics line's
    run_s), so unlike wall-clock it does not count the time the bot sat stopped. Two marks bracket
    a level, or the part of it after the first New Level sighting."""

    run_s: float = 0.0
    holds: int = 0
    boxes: int = 0
    unlock_miss: int = 0


def _recent() -> deque[int]:
    """A diagnostic tally that keeps its last 500 samples: older ones fall off as new ones land."""
    return deque(maxlen=500)


@dataclass
class StationSurvey:
    # Station coordinates stay in the initial world view. Only measured camera shifts move offset.
    offset: Point = (0, 0)
    registered: bool = False
    best: Point | None = None
    best_row: int = 0
    returning: bool = False
    clear_landings: int = 0
    stationary: int = 0
    advanced: bool = False
    searching_back: bool = False
    first: tuple[Point, int] | None = None
    recover_direction: int = 0
    completed_rows: list[tuple[Point, int]] = field(default_factory=list)
    helper_started: bool = False
    timed_out: bool = False
    deadline: float | None = None
    paused_seconds: float | None = None

    @staticmethod
    def same_station(first: Point, second: Point) -> bool:
        # Switching between a badge and a footprint can shift the tap vertically.
        return abs(first[0] - second[0]) < ROW_DEDUPE_DISTANCE and abs(first[1] - second[1]) < 29

    def consider(self, rows: dict[MatchCandidate, int], phase: GameplayPhase) -> None:
        ox, oy = self.offset
        excluded = [] if phase == GameplayPhase.LAST else [p for p, _ in self.completed_rows]
        if phase == GameplayPhase.HELPER and self.first is not None:
            excluded.append(self.first[0])
        choices = []
        for target, row in rows.items():
            point = (target.center[0] - ox, target.center[1] - oy)
            if not any(self.same_station(point, other) for other in excluded):
                choices.append((point, row - oy))
        if phase == GameplayPhase.LAST:
            # A station can lose its badge after a confirmed MAX.
            choices.extend(self.completed_rows)
        old = self.best
        if old is not None:
            choices.append((old, self.best_row))
        if choices:
            choose = min if phase == GameplayPhase.FIRST else max
            self.best, self.best_row = choose(choices, key=lambda pair: (pair[1], pair[0][0]))
        if self.advanced:
            improved = (old is None or
                        (self.best is not None and not self.same_station(old, self.best)))
            self.clear_landings = 0 if improved else self.clear_landings + 1
            self.advanced = False

    def next_station(self) -> None:
        self.best = None
        self.returning = self.advanced = self.searching_back = False
        self.stationary = self.clear_landings = 0


@dataclass
class FlowContext:
    gameplay_phase: GameplayPhase = GameplayPhase.FIRST
    survey: StationSurvey = field(default_factory=StationSurvey)
    viewport: int = 0
    target_viewport: int | None = None
    strategy_seek: bool = True
    cash_detour: CashDetour = CashDetour.INACTIVE
    strategy_fresh_entry: int = 0  # remaining localization probes at a confirmed arrival
    strategy_scrolls: int = 0
    strategy_stationary_count: int = 0  # negative while confirming the opposite edge on a sweep
    strategy_reanchored: bool = False
    strategy_reacquiring: bool = False  # establish the phase edge again after an empty pass
    strategy_failed_passes: int = 0
    strategy_watching: bool = False
    strategy_edge_verified: bool = False
    strategy_pan_after_miss: bool = False
    station_progress_at: float = 0.0
    station_retry_at: float | None = None
    station_retry_delay: float = 60.0
    strategy_unknown_panels: int = 0
    strategy_anchor: Point | None = None
    # First recognized station in this endpoint phase, in the saved reference frame.
    strategy_endpoint: Point | None = None
    strategy_expected_last: Point | None = None  # projected into the current viewport after a drag
    strategy_short_last_reframe: bool = False
    maxed_positions: set[Point] = field(default_factory=set)
    transition_pending: bool = False
    transition_departed: bool = False
    transition_confirmations: int = 0
    transition_started: float = 0.0
    red_icons: list[MatchCandidate] = field(default_factory=list)
    current_red_icon_index: int = 0
    successful_red_icon_rows: deque[int] = field(
        default_factory=lambda: deque(maxlen=REMEMBERED_ROW_LIMIT)
    )

    cycle_counter: int = 0
    consecutive_failed_upgrade_searches: int = 0
    upgrade_station_counter: int = 0
    upgrade_station_pos: Point | None = None
    upgrade_found_in_cycle: bool = False
    work_done: bool = False
    # Box-opening passes since the last scroll, completed hold or search-cycle reset: the counter
    # behind the OPEN_BOXES dead-loop guard (see decide_open_boxes).
    box_only_passes: int = 0
    # Completed scrolls since the last real progress (box opened, hold completed, stats upgrade,
    # level completed): the counter behind the stall alert (see EatventureBot._maybe_alert_stall).
    idle_scrolls: int = 0

    new_level_red_icon_verified: bool = False
    wait_for_unlock_attempts: int = 0
    total_levels_completed: int = 0
    current_level_start_time: float | None = None
    # Tallies for the periodic metrics line. Like total_levels_completed they are never reset.
    holds_completed: int = 0
    boxes_opened_total: int = 0
    box_guard_trips: int = 0  # times the OPEN_BOXES dead-loop guard forced a scroll
    # Boxes that passed detection but were not opened: skipped because the spot is a forbidden
    # zone, or clicked and the click failed. Both used to be invisible in the logs.
    box_zone_skips: int = 0
    box_click_fails: int = 0
    box_floods: int = 0  # scans skipped for matching more boxes than BoxDetectionConfig allows
    # No-work loop FIND -> UPGRADE_STATS -> OPEN -> SCROLL -> OPEN -> FIND. Both flags live for ONE
    # step: FIND sets stats_from_find (so a stats miss goes to OPEN, not SCROLL as after a hold),
    # a landed scroll sets scan_boxes_after_scroll (so that OPEN pass hands back to FIND instead of
    # counting another idle pass and scrolling forever). Each is consumed by its handler.
    stats_from_find: bool = False
    scan_boxes_after_scroll: bool = False
    # Tallies for the metrics line: stats-badge looks and upgrades done, and crates that only the
    # post-scroll scan opened (the number that says whether the extra scan earns its time).
    stats_checks: int = 0
    stats_hits: int = 0
    post_scroll_boxes: int = 0
    stall_alerts: int = 0  # times the idle-scroll stall alert fired
    # Popup-latency probe (EatventureBot._settle_and_watch, diagnostics only): ms from the red-icon
    # click's return to the first scan that showed the station popup (the last 500), how many
    # settles saw it, and how many never did (a locked station shows `unlock` instead).
    popup_ms: deque[int] = field(default_factory=_recent)
    popup_seen: int = 0
    popup_never: int = 0
    # popup_early: settles that ended before the deadline because the popup had appeared after the
    # click and held still (ScrcpyRecoveryConfig.popup_early_exit). check_unlock_clicks:
    # CHECK_UNLOCK entries whose `unlock` click landed (sizes the unlock_settle_delay after it).
    popup_early: int = 0
    check_unlock_clicks: int = 0
    # Why a seen popup still ran the full settle (diagnostics only, same probe): popup_stale = it
    # was already on screen at the first scan and every scan after, popup_moving = it appeared after
    # the click but never held still twice in a row. popup_moving_px keeps the smallest scan-to-scan
    # jump of each moving settle (the last 500): a 3 px jitter is a tolerance problem, 40 px is not.
    popup_stale: int = 0
    popup_moving: int = 0
    popup_moving_px: deque[int] = field(default_factory=_recent)
    # Milliseconds between consecutive OPEN_BOXES captures (the last 500): the time crates, which
    # last under 3 s, can come and go unseen. Diagnostics only.
    box_gap_ms: deque[int] = field(default_factory=_recent)
    # New Level attempts (diagnostics only): nl_route identifies renovation confirmation
    # ("footer") or the new restaurant's initial Open/Unlock sequence ("open").
    # nl_attempts / nl_done the finished sequences and the completions per route. unlock_ms is when
    # the Unlock dialog first showed during the first try's settle (the last 500), unlock_never how
    # many first tries never showed it; nl_greyed_exits the sequences cut short on a greyed button.
    nl_route: str | None = None
    nl_attempts: dict[str, int] = field(default_factory=dict)
    nl_done: dict[str, int] = field(default_factory=dict)
    unlock_ms: deque[int] = field(default_factory=_recent)
    unlock_never: int = 0
    nl_greyed_exits: int = 0
    # Hold outcome tallies (diagnostics only): a hold that ran to click_hold_max_duration means cash
    # was not the limit; one cut short by the popup vanishing means it was. nl_unlock_miss counts
    # new-level attempts that exhausted WAIT_FOR_UNLOCK without finding the unlock button.
    holds_capped: int = 0
    hold_seconds_total: float = 0.0
    nl_unlock_miss: int = 0
    # Level breakdown (diagnostics only, see EatventureBot._report_level_completion): the tallies at
    # the level's start and at its first New Level sighting (None until one happens). Never reset
    # by stop(): running seconds do not grow while stopped, which current_level_start_time's do.
    level_start_mark: LevelMark = field(default_factory=LevelMark)
    nl_first_mark: LevelMark | None = None
    # Launch attempts after a confirmed Android process exit.
    relaunches: int = 0
    relaunch_failures: int = 0
    # Red-X popup rule (see EatventureBot._dismiss_popup): X's tapped, and times the rule stood
    # down after repeated taps on one spot.
    close_clicks: int = 0
    close_suppressed: int = 0
    close_positions: dict[Point, int] = field(default_factory=dict)  # taps per X position

    oscillation_cycle_index: int = 1
    oscillation_leg_direction: int = 1
    oscillation_leg_progress: int = 0

    # How many consecutive times the flow has re-entered the current state. Owned by the
    # orchestration loop (reset on any real state change), read by the attempt-loop states.
    state_attempt: int = 1

    def remember_successful_red_icon_row(self, y: int) -> None:
        """Records a row that produced a real upgrade so later scans revisit it first. Rows within
        ROW_DEDUPE_DISTANCE of an already-remembered one are treated as the same row."""
        y = int(y)
        if any(
            abs(existing - y) < ROW_DEDUPE_DISTANCE for existing in self.successful_red_icon_rows
        ):
            return
        self.successful_red_icon_rows.append(y)

    def invalidate_viewport(self) -> None:
        self.viewport += 1
        if self.strategy_expected_last is not None:
            self.strategy_seek = True
            self.strategy_stationary_count = 0
        self.strategy_expected_last = None
        self.target_viewport = None
        self.strategy_anchor = None
        self.red_icons.clear()
        self.maxed_positions.clear()
        self.upgrade_station_pos = None
        self.successful_red_icon_rows.clear()

    def reset_station_strategy(self, *, observed_arrival: bool = False) -> None:
        self.invalidate_viewport()
        self.survey = StationSurvey()
        self.gameplay_phase = GameplayPhase.FIRST
        self.cash_detour = CashDetour.READY if observed_arrival else CashDetour.INACTIVE
        self.strategy_endpoint = None
        self.strategy_seek = True
        self.strategy_edge_verified = False
        self.strategy_scrolls = self.strategy_stationary_count = self.strategy_failed_passes = 0
        self.strategy_watching = self.strategy_reacquiring = self.strategy_reanchored = False
        self.strategy_pan_after_miss = self.strategy_short_last_reframe = False
        self.strategy_unknown_panels = self.strategy_fresh_entry = 0
        self.station_retry_at = None
        self.station_retry_delay = 60.0

    def station_progress(self, now: float) -> None:
        self.station_progress_at = now
        self.station_retry_at = None
        self.station_retry_delay = 60.0

    def reset_search_cycle(self) -> None:
        """Verified transcription of _reset_search_cycle(): the search-flow reset only. It
        deliberately leaves work_done, red_icons and the upgrade flags alone — upgrade_station_pos
        included: HOLD_UPGRADE_STATION is only ever entered right after a fresh
        decide_search_upgrade_station success, which unconditionally overwrites this field first,
        so there is no verified source behavior that needs it cleared here."""
        self.cycle_counter = 0
        self.wait_for_unlock_attempts = 0
        self.oscillation_cycle_index = 1
        self.oscillation_leg_direction = 1
        self.oscillation_leg_progress = 0
        self.new_level_red_icon_verified = False
        self.box_only_passes = 0
        self.stats_from_find = False
        self.scan_boxes_after_scroll = False

    def refund_attempt(self) -> None:
        """Undo the attempt the same-state return is about to be charged for: step() adds one
        whenever a handler returns its own state, so a handler that bails before its search
        actually ran (v1 retries those without consuming an attempt) calls this to net out."""
        self.state_attempt -= 1

    def reset_run(self) -> None:
        """The fuller reset applied when the bot stops, matching v1's stop(). Deliberately leaves
        upgrade_station_counter (the stats cadence), successful_red_icon_rows,
        total_levels_completed and current_level_start_time alone: v1 carries all four across a
        stop/restart, so stopped time counts toward the next reported level duration. The
        metrics tallies (holds_completed, boxes_opened_total, box_guard_trips, stall_alerts) are
        v2-only and persist likewise; idle_scrolls (a streak, not a tally) is cleared."""
        self.reset_search_cycle()
        self.red_icons = []
        self.current_red_icon_index = 0
        self.upgrade_station_pos = None
        self.upgrade_found_in_cycle = False
        self.work_done = False
        self.consecutive_failed_upgrade_searches = 0
        self.strategy_pan_after_miss = False
        self.strategy_unknown_panels = 0
        self.strategy_reanchored = False
        self.strategy_fresh_entry = 0
        self.idle_scrolls = 0
        self.state_attempt = 1

    def advance_oscillation(self, increment_step: int, max_cycles: int) -> None:
        """Verified transcription of _advance_oscillation_progress(): each cycle walks a growing
        number of legs in one direction, flips direction, then widens the sweep."""
        target_steps = max(1, self.oscillation_cycle_index * increment_step)
        self.oscillation_leg_progress += 1
        if self.oscillation_leg_progress < target_steps:
            return
        self.oscillation_leg_progress = 0
        if self.oscillation_leg_direction > 0:
            self.oscillation_leg_direction = -1
            return
        self.oscillation_leg_direction = 1
        self.oscillation_cycle_index += 1
        if self.oscillation_cycle_index > max_cycles:
            self.oscillation_cycle_index = 1
