"""Mutable per-run flow bookkeeping threaded through the pure transition functions in
transitions.py. Every field and every reset below is transcribed from a verified read of both
source repos' bot.py — in particular reset_search_cycle() clears strictly less than it looks like
it should (it does NOT clear work_done, red_icons, or the upgrade flags; only stop() does that,
via reset_run)."""

from collections import deque
from dataclasses import dataclass, field

from eatventure_autobot.domain.state import DetourRole, GameplayPhase, NewLevelRoute, StationPanel
from eatventure_autobot.domain.types import BoundingBox, MatchCandidate, Point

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
class FlowContext:
    gameplay_phase: GameplayPhase = GameplayPhase.FIRST
    viewport: int = 0
    target_viewport: int | None = None
    strategy_seek: bool = True
    strategy_fresh_entry: int = 0  # remaining localization probes at a confirmed arrival
    # strategy_scrolls: station gestures tried in this camera search, refused drags included (the
    # viewport_limit budget). strategy_sweep_moves: the ones that landed, which is where the
    # down/up sweep stands; a refused drag moves no camera, so it must not advance the sweep.
    strategy_scrolls: int = 0
    strategy_sweep_moves: int = 0
    strategy_stationary_count: int = 0
    strategy_reanchored: bool = False
    strategy_unknown_panels: int = 0
    strategy_anchor: Point | None = None
    # First-station timeout alternation (strategy.first_station_timeout_seconds). first_started_at:
    # the wall clock of FIRST's first lock in this restaurant. detour_stations, indexed by
    # DetourRole: each station as locked in its own view (the stored point a switch re-locks);
    # one entry until the second station is picked, None once that station is MAX or lost.
    # detour_role: the station being worked. detour_visits: panels opened on it this turn.
    # detour_same_view: the scroll down did not move, so both stations share one view and
    # switches do not scroll. detour_deadline: set only when the second station had to come from
    # the first station's column (no alternation then). detour_turn_at: when the station being
    # worked became current or last opened a panel (its first_station_timeout_seconds limit counts
    # from here). detour_search_scrolls: gestures spent looking for a view whose camera offset to
    # the stored one could not be measured.
    first_started_at: float | None = None
    detour_stations: list[MatchCandidate | None] = field(default_factory=list)
    detour_role: DetourRole = DetourRole.SECOND
    detour_visits: int = 0
    detour_same_view: bool = False
    detour_deadline: float | None = None
    detour_turn_at: float | None = None
    detour_search_scrolls: int = 0
    # detour_waiting: the station whose turn it is showed no red icon at the last check, so the bot
    # waits on this view instead of tapping it. detour_idle_turns: turns in a row that ended
    # without a visit (two leave for LAST).
    detour_waiting: bool = False
    detour_idle_turns: int = 0
    maxed_positions: set[Point] = field(default_factory=set)
    transition_pending: bool = False
    transition_departed: bool = False
    transition_confirmations: int = 0
    transition_started: float = 0.0
    city_seen: bool = False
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
    # Tallies for the periodic metrics line. Like total_levels_completed they are never reset.
    holds_completed: int = 0
    boxes_opened_total: int = 0
    box_guard_trips: int = 0  # times the OPEN_BOXES dead-loop guard forced a scroll
    # Boxes that passed detection but were not opened: skipped because the spot is a forbidden
    # zone, or clicked and the click failed. Both used to be invisible in the logs.
    box_zone_skips: int = 0
    box_click_fails: int = 0
    box_floods: int = 0  # scans skipped for matching more boxes than BoxDetectionConfig allows
    game_launches: int = 0  # crash recovery launches (EatventureBot._recover_game)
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
    # Stats bursts ended by the early stop (StatsUpgradeConfig.early_stop), and how long each
    # finished burst tapped in ms (the last 500).
    stats_early: int = 0
    stats_burst_ms: deque[int] = field(default_factory=_recent)
    # Early-stop reads that were neither affordable nor spent, the stops they caused, and the
    # affordable reads that came after 2 non-affordable ones (where the old rule had already quit).
    stats_unk_reads: int = 0
    stats_unk_stops: int = 0
    stats_rescued: int = 0
    post_scroll_boxes: int = 0
    stall_alerts: int = 0  # times the idle-scroll stall alert fired
    # CHECK_UNLOCK entries whose `unlock` click landed (sizes the unlock_settle_delay after it).
    check_unlock_clicks: int = 0
    # Milliseconds between consecutive OPEN_BOXES captures (the last 500): the time crates, which
    # last under 3 s, can come and go unseen. Diagnostics only.
    box_gap_ms: deque[int] = field(default_factory=_recent)
    # New Level attempts (diagnostics only): nl_route identifies renovation confirmation
    # ("footer") or the new restaurant's initial Open/Unlock sequence ("open").
    # nl_attempts / nl_done the finished sequences and the completions per route; nl_greyed_exits
    # the sequences cut short on a greyed button.
    nl_route: NewLevelRoute | None = None
    nl_attempts: dict[NewLevelRoute, int] = field(default_factory=dict)
    nl_done: dict[NewLevelRoute, int] = field(default_factory=dict)
    nl_greyed_exits: int = 0
    # Hold outcome tallies (diagnostics only): a hold that ran to click_hold_max_duration means cash
    # was not the limit; one cut short by the popup vanishing means it was. nl_unlock_miss counts
    # new-level attempts that exhausted WAIT_FOR_UNLOCK without finding the unlock button.
    holds_capped: int = 0
    hold_seconds_total: float = 0.0
    # Hold seconds spent pressing a greyed (LOCKED) station, i.e. waiting for income: how much of
    # HOLD is cash-gated rather than bot-limited.
    hold_grey_seconds: float = 0.0
    nl_unlock_miss: int = 0
    # Level breakdown (diagnostics only, see EatventureBot._report_level_completion): the tallies at
    # the level's start and at its first New Level sighting (None until one happens). Never reset
    # by stop(): running seconds do not grow while stopped.
    level_start_mark: LevelMark = field(default_factory=LevelMark)
    nl_first_mark: LevelMark | None = None
    # Red-X popup rule (see EatventureBot._dismiss_popup): X's tapped, and times the rule stood
    # down after repeated taps on one spot.
    close_clicks: int = 0
    close_suppressed: int = 0
    close_positions: dict[Point, int] = field(default_factory=dict)  # taps per X position
    # Speed-pass diagnostics (metrics line only), the data behind the next timing decisions.
    # panel_reads: CHECK_UNLOCK verdicts, the mix behind station taps that never become a hold.
    # post_unlock_reads: SEARCH's verdict right after an unlock tap (unlock_tapped bridges the two
    # states): what a shorter unlock_settle_delay would have seen. max_forgotten: MAX positions
    # dropped by invalidate_viewport. dismissals / dismiss_reopens: panel dismissal taps, and those
    # where a panel was open again after the second settle (what dropping that settle would miss).
    # nl_hits_*: Open-button sightings inside / outside _OPEN_BUTTON_CENTERS (the deferred search
    # region). still_gestures: station scroll gestures that did not move the camera.
    panel_reads: dict[StationPanel, int] = field(default_factory=dict)
    post_unlock_reads: dict[StationPanel, int] = field(default_factory=dict)
    unlock_tapped: bool = False
    max_forgotten: int = 0
    dismissals: int = 0
    dismiss_reopens: int = 0
    nl_hits_inside: int = 0
    nl_hits_outside: int = 0
    still_gestures: int = 0
    # A tracked station whose panel read LOCKED (grey: waiting for income) and was left open:
    # (anchor, viewport, panel bounds). FIND re-reads that panel in place instead of dismissing it
    # and tapping the station again (owner ruling 2026-12-06); rereads counts those re-reads.
    waiting_panel: tuple[Point, int, BoundingBox] | None = None
    rereads: int = 0
    # The upgrade control as CHECK_UNLOCK / SEARCH read it right before HOLD: (point, monotonic time
    # of the read, viewport). HOLD takes it as its first verification round.
    upgrade_read: tuple[Point, float, int] | None = None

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

    def restart_camera_search(self) -> None:
        """A new bounded camera search: fresh gesture budget, sweep start and edge evidence."""
        self.strategy_scrolls = self.strategy_sweep_moves = self.strategy_stationary_count = 0

    def restart_route(self) -> None:
        """A restaurant's station order starts over at FIRST, with a fresh first-station clock."""
        self.gameplay_phase = GameplayPhase.FIRST
        self.first_started_at = None
        self.clear_detour()

    def clear_detour(self) -> None:
        self.detour_stations = []
        self.detour_role = DetourRole.SECOND
        self.detour_visits = 0
        self.detour_same_view = False
        self.detour_deadline = None
        self.detour_turn_at = None
        self.detour_search_scrolls = 0
        self.detour_waiting = False
        self.detour_idle_turns = 0

    def invalidate_viewport(self) -> None:
        self.viewport += 1
        self.target_viewport = None
        self.strategy_anchor = None
        self.red_icons.clear()
        self.max_forgotten += len(self.maxed_positions)
        self.maxed_positions.clear()
        self.upgrade_station_pos = None
        self.successful_red_icon_rows.clear()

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

    def reset_run(self) -> None:
        """The fuller reset applied when the bot stops, matching v1's stop(). Deliberately leaves
        upgrade_station_counter (the stats cadence), successful_red_icon_rows and
        total_levels_completed alone: v1 carries all three across a stop/restart. The
        metrics tallies (holds_completed, boxes_opened_total, box_guard_trips, stall_alerts) are
        v2-only and persist likewise; idle_scrolls (a streak, not a tally) is cleared."""
        self.reset_search_cycle()
        self.red_icons = []
        self.current_red_icon_index = 0
        self.upgrade_station_pos = None
        self.upgrade_found_in_cycle = False
        self.work_done = False
        self.consecutive_failed_upgrade_searches = 0
        self.strategy_unknown_panels = 0
        self.strategy_reanchored = False
        self.strategy_fresh_entry = 0
        self.idle_scrolls = 0
        self.state_attempt = 1
        self.waiting_panel = None
        self.upgrade_read = None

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
