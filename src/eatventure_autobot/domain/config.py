"""Bot configuration and operator timing constraints.

Timing reset 2026-12-02: every timing was re-derived from scratch on this rig, not from earlier
values: scrcpy 5.0.1 (h264, 12M, buffer 0, max-fps 144, max-size 1024), client resized to
360x780 first, i7-7700HQ under the owner's normal desktop load (load average ~3).
Measured inputs (live scrcpy unless noted; probes used no spending taps):
  F     changed-frame gap: p50 33.5, p99 89.9, max 138.3 ms idle (n=8,278); with matching at full
        duty in another process p99 93.6, max 149.0 (n=4,776). P(two captures identical) at
        125 ms spacing 1/30,209, at 150 ms 0/30,207.
  Tpan  station tap -> panel settled, from click() return: max 308.4 ms (n=40, all presses);
        first visible max 308.4; dismissal tap -> panel gone max 202.5 ms (n=40)
  Press 0/8/16/33 ms all registered (40/40); call start -> panel settled lowest at 16 ms
  Drag  0.3 s, 180 px, 16 ms press: moved 19/19 where the camera could move; camera at rest
        130-627 ms after release (n=12)
  Live  (in-process bot run, measurement wrappers in a scratch harness): stats button -> panel
        ready 206-354 ms (n=14); stats X tap -> no X within 40 px for good 131-193 ms
        (n=10); footer New Level -> dialog up
        284 ms, Open -> dialog gone 177 ms (n=1 each); longest active-play FIND stretch without
        a static_recent_delta change 17.5 s (n=1,343)
  Work  minimum cost between two captures (ms): red-X check 4.9, Open-button try 21.3, unlock try
        23.5, CONFIRM poll 44, box scan 103, capture + station scan 121, panel read >= 150;
        landing tick p99 46; window relocate p99 24.7; empty-world point max 315
  Logs  bot.log: restaurant load, attempt -> confirmed max 13.70 s (n=160); 20 relaunches: no
        cold-start X, every recovery tail alive over [33, 38] s
  adb   devices <= 39, dumpsys window displays <= 170, force-stop <= 99, screencap <= 749,
        monkey <= 1,681 ms
Rules: a gap between two observations that must see different frames = F max - the minimum work
between them; a gap whose repeated frame only repeats a harmless scan = 0. A blind wait before a
capture = the slowest measured settle of that UI change; before a dependent blind tap, + F max.
A deadline that ends the moment the awaited event arrives = 2 x the longest observed duration (it
costs time only when the event never comes); a window that always runs in full, and the stall
watchdog, = 1.5 x the longest legitimate duration. The active flow is strategy mode
(strategy.enabled; measurement.candidate requires it); legacy-only fields follow the same rules
and their caveats are noted where they apply.

Operator pins: state_delay 0; hover disabled, hover_duration 0; scroll duration, post-scroll
settle and interval pause 0.3 s; hold cap 15 s; stats burst 1.5 s with a 16 ms inter-click pause;
first-station timeout 120 s; resume idle 60 s.
"""

from dataclasses import dataclass, field
from pathlib import Path

from eatventure_autobot.domain.types import HsvGate, HsvRange, Point, Zone

DEFAULT_STATION_MATCH_DISTANCE = 30


@dataclass(frozen=True, slots=True)
class PathsConfig:
    project_root: Path
    assets_dir: Path
    logs_dir: Path


@dataclass(frozen=True, slots=True)
class WindowConfig:
    title: str = "EatventureAuto"
    width: int = 360
    height: int = 780
    debug: bool = False
    # v1 gated a Windows-GDI debug overlay (ForbiddenAreaOverlay) on this flag: semi-transparent
    # red rectangles drawn over the configured forbidden click zones, for visually verifying them
    # against the live window. Deliberately not ported — it's cosmetic, off by default in v1, and
    # would require new per-platform compositing code in the capture layer for a debug-only tool.
    # The field itself is kept as a config value; no behavior is currently wired to it.
    show_forbidden_area: bool = False


@dataclass(frozen=True, slots=True)
class ScrcpyRecoveryConfig:
    enabled: bool = True
    # red_icon_delay (legacy-mode rescan after a miss): 0, a repeated frame only repeats a harmless
    # scan and red icons persist, so the next pass sees what this one missed.
    red_icon_delay: float = 0.0
    # Dormant while box_rescan is False. The rescan exists to look at a different frame: F max
    # 149 - box scan minimum 103 = 46 -> 0.047.
    box_delay: float = 0.047
    # Legacy hold check: the second look before a release must be a different frame (a false
    # release costs a re-acquire): F max 149 - legacy hold-check minimum 2 = 147 -> 0.147.
    upgrade_delay: float = 0.147
    # Strategy _dismiss_station_panel waits this after the dismissal tap and again once the panel
    # reads gone: dismissal tap -> panel gone max 202.5 ms after click() return (n=40). Shorter
    # means a second, alternate-position tap that can select another station instead. Legacy
    # CHECK_UNLOCK would want the open settle instead (station tap -> panel settled max 309 ms).
    action_settle_delay: float = 0.203
    # 0 disables the legacy-only popup probe, so the legacy settles stay plain sleeps (each probe
    # scan costs a station match, and an early exit needs three scans).
    popup_probe_interval: float = 0.0
    popup_early_exit: bool = True
    # The second capture + full scan after an empty OPEN_BOXES pass (v1's scrcpy-recovery look).
    # False (owner ruling 2026-12-01): crates persist, so the next pass sees what this one missed;
    # the rescan cost a capture plus new-level, footer, station and box scans on every empty pass.
    # True restores the rescan (with box_delay before it).
    box_rescan: bool = False


@dataclass(frozen=True, slots=True)
class ThresholdConfig:
    match: float = 0.98
    red_icon: float = 0.93
    new_level_red_icon: float = 0.942
    stats_red_icon: float = 0.943
    upgrade_station: float = 0.910
    # Reverted attempted 0.880 — live-frame evidence showed loosening this let shape-only matches
    # through on unrelated flat UI surfaces (counter/icons); the HSV gate below now carries
    # accuracy instead.
    box: float = 0.930
    unlock: float = 0.905
    new_level: float = 0.965
    # assets/redX.png masks the white X glyph plus 2 px of red face (249 px): a full-silhouette mask
    # let a flat red square (0.948) and a red "!" button (0.944) through. With the glyph mask the
    # true X scores >= 0.986 (captured frames, JPEG q40, noise, brightness), the best lookalike
    # 0.887 and the best real-frame false match 0.882, so 0.940 would have left >= 0.046 / 0.053.
    # The value set now is 0.980: 0.006 under the weakest true X, 0.093 over the best lookalike.
    close_button: float = 0.980


@dataclass(frozen=True, slots=True)
class RedIconDetectionConfig:
    hsv: HsvGate = HsvGate(
        ranges=(
            HsvRange((0, 45, 120), (12, 255, 255)),
            HsvRange((166, 45, 120), (179, 255, 255)),
        ),
        min_match_ratio=0.65,
    )
    min_matches: int = 2
    fast_mode_enabled: bool = True
    fast_template_names: tuple[str, ...] = ("RedIcon5",)
    normal_template_names: tuple[str, ...] = (
        "RedIcon4",
        "RedIcon5",
        "RedIcon6",
        "RedIcon8",
        "RedIcon14",
    )
    fast_min_distance: int = DEFAULT_STATION_MATCH_DISTANCE
    nms_iou_threshold: float = 0.20
    offset: Point = (10, 10)


@dataclass(frozen=True, slots=True)
class BoxDetectionConfig:
    # Reset from box1-4.png's actual alpha-masked pixel colors (hue ~10-24, orange/gold, S~100-190,
    # V~135-255), cross-checked against live-captured crate pixels (see tools/box_heatmap_test.py).
    # An earlier, wider attempt (hue 8-28 + a low-saturation highlight range) collided with other
    # warm-toned UI (order icons, counter surfaces) and produced false positives on a live frame —
    # this single consolidated range was verified against a live capture to land true-positive
    # crates at a 0.99-1.00 HSV match ratio (well clear of the 0.65 floor) while matching 0
    # candidates on the false-positive locations from the earlier attempt.
    hsv: HsvGate = HsvGate(
        ranges=(
            HsvRange((10, 65, 180), (13, 105, 255)),
            HsvRange((13, 90, 120), (15, 190, 245)),
            HsvRange((18, 90, 120), (18, 129, 245)),
            HsvRange((18, 130, 120), (18, 130, 229)),
            HsvRange((18, 130, 235), (18, 130, 245)),
            HsvRange((18, 131, 120), (18, 190, 245)),
            HsvRange((20, 115, 220), (20, 125, 245)),
            HsvRange((23, 65, 140), (30, 115, 255)),),
        min_match_ratio=0.390,
    )
    template_names: tuple[str, ...] = ("box1", "box2", "box3", "box4")
    # v1 parity (eatventure-autobot-v1/bot.py:_collect_box_candidates/handle_open_boxes): a single
    # template match is sufficient (min_matches=1, so _gather() takes the plain suppress_overlaps
    # path, not the cross-template filter_by_template_consensus gate v1 has no equivalent of),
    # merged via v1's exact suppress_overlaps(box_candidates, 0.20) IoU threshold, with v1's exact
    # hardcoded min_distance=12 per-template local-minima clustering window. The 2026-09-19 "Config
    # Changes" commit tightened all three (0.190->0.144, 1->2, unrelated but also stale at 15) with
    # no v1 basis and is the confirmed cause of reduced box-open frequency.
    nms_iou_threshold: float = 0.144
    min_matches: int = 1
    min_distance: int = 12
    # Threads for matching the box templates side by side (cv2.matchTemplate releases the GIL; the
    # four templates took ~137 ms one after another and ~50 ms on four threads, with identical
    # candidates, 2026-10-26). Scheduling only: thresholds, HSV, NMS and the frame are untouched.
    # 1 = the old sequential scan. The pool belongs to the matcher, so the only other multi-template
    # scan (red-icon normal mode, off by default: fast mode matches one template) is threaded too,
    # with the same results.
    match_threads: int = 4
    # Most boxes one scan may click; 0 = no cap. A scan with MORE clickable matches than this is not
    # a crate scene: nothing is clicked, the pass counts as idle (so the scroll, the stall probes
    # and the dead-game check see it) and a "Box flood" line is logged. Evidence, 2026-11-09: in
    # 32,138 normal passes over 13 days none clicked more than 10 boxes, while a "box storm"
    # (01:34-06:20, 0 restaurants, 35,821 clicks) had passes of 13-90 matches scoring 0.93-0.94,
    # the same as real crates, so no confidence threshold can tell them apart. Ceiling: a real
    # crate rain of more than this would be skipped too.
    max_clicks_per_pass: int = 12


@dataclass(frozen=True, slots=True)
class UpgradeStationConfig:
    hsv: HsvGate = HsvGate(
        ranges=(
            HsvRange((12, 88, 185), (29, 199, 252)),
            HsvRange((100, 135, 204), (103, 191, 255)),
        ),
        min_match_ratio=0.50,
    )
    # Retry gap (legacy-mode search), so the next attempt reads a different frame: F max 149 -
    # capture + station scan minimum 121 = 28 -> 0.028.
    search_interval: float = 0.028
    search_attempts: int = 5
    failed_searches_before_scroll: int = 3
    # Dead-loop guard: after this many box-opening passes with no scroll and no completed upgrade
    # hold in between, OPEN_BOXES forces a SCROLL. Live logs (Sep 8-25) held 9 streaks of 393-5,850
    # consecutive box passes (~11 h, zero level completions) where a stuck "box" was re-clicked
    # forever and the search never scrolled. Replaying those logs (purchases approximated by
    # pauses), only ~6 of 6,344 other box-runs reached 8 and 3 of those were shorter dead loops
    # (96-224 passes), so a spurious trip costs one spare scroll, roughly 4 per 100 running hours.
    max_box_only_passes: int = 8
    # Multi-candidate scan geometry so SEARCH_UPGRADE_STATION can skip a forbidden-zone best
    # match in favor of the next candidate, matching v1's _find_upgrade_station_match exactly:
    # its own template-match dedup distance and find_all_templates()'s hardcoded NMS threshold.
    candidate_min_distance: int = 15
    candidate_nms_iou_threshold: float = 0.20
    # Relaxation applied to the match threshold on later search/verify attempts (both repos'
    # verified behavior). The two call sites that use this trigger it at different attempt
    # counts on purpose — see the comments at each site — only the value is shared here.
    threshold_relaxation: float = 0.05
    verify_search_attempts: int = 4
    # Legacy verify-round retry gap, same rule as search_interval: 149 - 121 = 28 -> 0.028. The
    # hold poll no longer follows it: hold_check_interval_min = max below pins that clamp.
    verify_search_interval: float = 0.028
    # 0: the CHECK_UNLOCK read that queued the hold counts as the first of the two agreeing reads,
    # and the work between it and the first verify capture (the red-X pre-check plus a full
    # station-panel read, >= 150 ms) already exceeds F max 149, so it is a different frame.
    # Later verify rounds are spaced by strategy.target_observation_interval.
    verify_settle_delay: float = 0.0
    # Consecutive misses required before a hold treats the station as gone; debounces a single
    # flaky/transient miss so a real hold isn't cut short by one bad frame. Each tick now does a
    # single capture+check (see EatventureBot._station_disappeared), so this cross-tick count is
    # the only debounce mechanism left.
    # NOTE: v1's value (1) provides zero actual debounce — a single miss already ends the hold.
    # Reverted to 1 anyway as a deliberate, confirmed tradeoff: this codebase's state-handler flow
    # now follows v1's verbatim, including this known flakiness. Raise to >= 2 to restore real
    # debouncing if it causes trouble in practice.
    disappear_confirmation_count: int = 1
    # Live-verified (a real hold on the real device): once the held station's popup reaches its
    # "MAX" state, the relaxed-threshold match can false-positive onto an unrelated button
    # elsewhere on screen at a confidence at/above the base threshold — too high for threshold
    # tuning alone to exclude. A match farther than this from the position actually being held is
    # rejected as not the same station, regardless of where on screen it lands.
    disappear_position_tolerance_px: int = 60
    # Hold poll = clamp(verify_search_interval, min, max) = 0 -> hold_at's 1 ms floor, so the
    # release follows the station's disappearance by one check. Measured: scrcpy decoding is not
    # starved by matching at full duty (changed-frame gap p99 89.9 idle vs 93.6 ms loaded).
    hold_check_interval_min: float = 0.0
    hold_check_interval_max: float = 0.0
    # Operator pin: 15.0 s, the longest one hold may press. It is one handler call, not a repeated
    # state, so the stall watchdog never counts it.
    click_hold_max_duration: float = 15.0
    # Strategy mode: the pre-hold verify needs two consecutive reads at the same spot. True counts
    # the CHECK_UNLOCK read that queued the hold (context.upgrade_station_pos) as the first, so one
    # fresh matching read suffices: still two distinct frames, one read + one observation interval
    # fewer per hold. False = two fresh reads, as before.
    verify_reuses_unlock_read: bool = True


@dataclass(frozen=True, slots=True)
class InputTimingConfig:
    # click_delay 0: every click's consumer polls or waits its own measured settle from click()
    # return (CHECK_UNLOCK reads, dismissal/close/unlock settles, the stats-panel poll, the scroll
    # sampler, box rescans), so a global post-click wait would only stack on top. It also ends
    # drags and the stats burst. move_delay 0: _set_cursor_pos reads the warp back before the
    # press; all 40 station taps, 40 dismissals and 31 drags of this calibration ran with it at 0.
    # mouse_down_duration 0.016: station taps registered 10/10 at each of 0/8/16/33 ms; call start
    # -> panel settled was lowest at 16 ms (mean 240, max 264 ms; 0 ms: 246/271; 8 ms: 250/322;
    # 33 ms: 240/275), and 0.3 s drags with it moved 19/19 wherever the camera could move.
    # mouse_up_duration 0: no consumer needs a wait after the release that it does not already
    # have. retry_delay: warp read-back max 4.6 ms (n=100) -> 0.005 before a re-warp.
    click_delay: float = 0.0
    move_delay: float = 0.0
    mouse_down_duration: float = 0.016
    mouse_up_duration: float = 0.0
    retry_count: int = 3
    retry_delay: float = 0.005
    # Operator pin: hover inactive and 0.
    hover_enabled: bool = False
    hover_duration: float = 0.0
    # Default 0 preserves the exact-equality cursor-drift check every click/press/hold path uses
    # (PynputInputController._cursor_on_target). A nonzero value absorbs DPI-scaling/driver
    # rounding noise or transient compositor jitter without silently changing verified behavior
    # for anyone who doesn't opt in. Live-observed need for this on Linux/X11 too, not just the
    # not-yet-verified Windows backend: an unattended run logged repeated "Cursor moved before
    # mouse press"/"during click" 1px-scale mismatches that aborted otherwise-good box clicks —
    # raise this if you see the same in your own logs/bot.log.
    cursor_drift_tolerance_px: int = 0


@dataclass(frozen=True, slots=True)
class FlowTimingConfig:
    upgrades_before_stats: int = 2
    # 1.5 x the longest legitimate same-state chain. In strategy mode only FIND_RED_ICONS repeats
    # itself (observation moved, opportunity moved, drag refused), at most 3 steps before a
    # landing hands over. Worst legitimate FIND step, from measured maxima: two-tap panel
    # dismissal 2.12 s (empty-world point 315 ms each) + two pre-gesture surveys 2.82 + drag 0.33
    # + a landing on the sampler's last tick (94 ticks x 46 ms = 4.32 s) + a post-landing survey
    # 1.41 = 11.01 s; 1.5 x 3 x 11.01 = 49.6 s. The previous run's log had 580 resets, all inside
    # liveness waits (the reset only zeroes search counters there) and none in active play. A
    # hold is one handler call, not a repeated state, so it does not count. The retry budgets
    # (search 5 x 0.028, verify 4 x 0.028, Open 2 x 0.128) stay far below it.
    # v1 and v2 both reset to FIND_RED_ICONS on every watchdog stall, forever, with no escalation,
    # no cap, no counting — a genuinely stuck bot self-heal-loops indefinitely rather than stopping
    # and waiting for a human. resilience/watchdog.py matches that mechanism exactly, and only that
    # mechanism: an earlier greenfield-only "no progress across changing states" addition was
    # removed after live evidence showed it resetting the oscillating scroll search before it could
    # complete a widening sweep, actively preventing the progress it was meant to detect.
    state_stall_timeout_seconds: float = 49.6
    # Idle-loop wake period after every step (also the hotkey poll and the stats-panel poll
    # floor): the smallest nonzero wait, 1 ms per step. 0 would busy-spin a core while the bot is
    # stopped or waiting for the event-count prompt.
    event_loop_interval: float = 0.001
    # 0: in strategy mode CHECK_NEW_LEVEL's idle click is a no-op, so there is nothing to settle,
    # and WAIT_FOR_UNLOCK returns before using it. Legacy caveat: legacy mode's real idle click is
    # then followed by the verification drag with no settle.
    focus_settle_delay: float = 0.0
    # v1's STATE_DELAY: the settle after a completed upgrade-station hold's idle click and after
    # the stats-panel button click. Operator pin: 0.0 (still stop-aware).
    state_delay: float = 0.0
    # How often GameVision.ensure_target_ready() may run the full window relocate/resize query; a
    # cheap liveness check still runs every step, and captures follow a moved window on every
    # grab. Relocate p99 24.7 ms (n=50) held to <= 0.1% of wall time: 24.7 / 0.001 = 24.7 s, so a
    # window resized by hand is corrected within ~25 s.
    window_relocate_interval: float = 24.7
    # Period of the INFO "metrics" line (config fingerprint, per-state time share, levels, holds,
    # boxes) that makes levels/hour measurable from bot.log; 0 disables it, including the closing
    # line logged when the bot stops. About 3 median restaurants per line (86 s of handler time
    # each, bot.log n=160) rounded up to whole minutes: 300 s. One line costs ~1 ms.
    metrics_log_interval: float = 300.0


@dataclass(frozen=True, slots=True)
class CaptureRegionConfig:
    max_search_y: int = 660
    extended_search_y: int = 780
    upgrade_station_search_y: int = 760
    box_search_y: int = 780


@dataclass(frozen=True, slots=True)
class ClickTargetConfig:
    idle_click_pos: Point = (0, 725)
    stats_upgrade_button_pos: Point = (330, 750)
    stats_upgrade_pos: Point = (290, 310)
    stats_upgrade_close_pos: Point = (308, 250)
    scroll_start_pos: Point = (200, 380)
    new_level_button_pos: Point = (30, 740)
    level_transition_pos: Point = (180, 550)

@dataclass(frozen=True, slots=True)
class StatsUpgradeConfig:
    # Operator pins: a 1.5 s burst with a 16 ms pause between taps.
    click_duration: float = 1.5
    click_delay: float = 0.016
    # Added dwell only: native input still sends separate ordered press/release events. 0: a 0 ms
    # press registered 10/10 live taps, and throughput (taps per burst), not response latency, is
    # what counts here, so no dwell gets the most taps into the pinned 1.5 s.
    mouse_down_duration: float = 0.0
    mouse_up_duration: float = 0.0
    # A deadline, not a sleep: the poll returns the moment the panel is ready (206-354 ms after
    # click() return, n=14: 10 probe taps + 4 in live runs). 2 x the measured max = 0.708: only a
    # panel that never opens waits it out, and a short deadline skips a whole burst.
    panel_ready_timeout: float = 0.708
    # Log-only (Phase-1 measurement for an early burst stop): while the burst runs, a helper thread
    # samples the mean HSV saturation/value of a small patch at stats_upgrade_pos every
    # burst_probe_interval s and logs one "Stats burst probe" line per burst (numbers only). Each
    # sample grabs only the rows down to the button (~half a frame) and can delay one tap by
    # that grab, because taps check the window through the same capture lock. False = off.
    # Interval: that grab costs 5.18 ms on average (n=200), so one sample per 0.518 s keeps the
    # lock at <= 1% of the burst (it is also above the p99 frame gap, 93.6 ms, so samples differ).
    burst_probe: bool = True
    burst_probe_interval: float = 0.518


@dataclass(frozen=True, slots=True)
class RedIconZoneConfig:
    new_level_zone: Zone = Zone(40, 60, 700, 722)
    upgrade_zone: Zone = Zone(280, 315, 700, 722)


@dataclass(frozen=True, slots=True)
class LevelTransitionConfig:
    # Restaurant load, from the attempt to the 2nd confirmation: max 13.70 s (bot.log, n=160
    # confirmed; the 6 unconfirmed were one episode of attempts that never departed). A deadline:
    # 2 x 13.70 = 27.4. It only waits this long when a transition fails; giving up early on a slow
    # load forfeits the level's credit.
    confirmation_timeout: float = 27.4
    search_attempts: int = 2
    # Retry gap for the Open button (2nd attempt, no click before it), so it reads a new frame:
    # F max 149 - minimum try 21 (capture + new-level match) = 128 -> 0.128.
    search_interval: float = 0.128
    # These dialogs cannot be triggered without spending, so their settles take the slowest UI
    # transition measured on this rig (stats panel ready 354 ms). Seen once each in a live run,
    # both faster: Open click -> dialog gone 177 ms, footer New Level -> dialog up 284 ms.
    # settle_delay: after the Open click (and the city "Okay"), so the next scans do not read the
    # closing dialog.
    # confirmation_delay: the footer New Level button opens the dialog that the next, unverified
    # tap at level_transition_pos needs; a miss costs a failed transition (confirmation_timeout),
    # so it adds one worst frame gap (149 ms). secondary_settle_delay 0: CONFIRM_RESTAURANT polls
    # for the new restaurant itself.
    settle_delay: float = 0.354
    confirmation_delay: float = 0.503
    secondary_settle_delay: float = 0.0
    # v1's real, practical give-up point for WAIT_FOR_UNLOCK: reverted from the greenfield
    # redesign's 1000 (which relied on the 9s same-state watchdog as the sole backstop instead) per
    # the decision to follow v1's state-handler flow verbatim, including its pacing.
    unlock_search_attempts: int = 4
    # Gap between CONFIRM_RESTAURANT polls (and legacy WAIT_FOR_UNLOCK tries), so each read is a
    # new frame (CONFIRM needs two separate sightings): F max 149 - the cheaper minimum of the two
    # (unlock try 23.5; CONFIRM poll 44) = 125.5 -> 0.126, which holds for both.
    unlock_search_interval: float = 0.126
    # After an Unlock click (CHECK_UNLOCK's station unlock, WAIT_FOR_UNLOCK's dialog): the slowest
    # measured UI transition (354 ms); live unlock taps went quiet by 160-268 ms (n=2).
    unlock_settle_delay: float = 0.354
    # A greyed-out Unlock button (cash or a requirement is short) reads 0.85-0.90 against the 0.905
    # gate: 83% of 6,454 misses, and the last misses before a completion read the same as the
    # earliest, so retrying cannot turn it on within the ~4 s the retries last. With this on, the
    # first try whose raw best match is at least greyed_unlock_min_conf ends the sequence, as if the
    # attempts had run out; lower matches (0.70-0.85: the dialog still animating in) keep every
    # retry. False is v1's plain unlock_search_attempts tries again.
    greyed_unlock_early_out: bool = True
    greyed_unlock_min_conf: float = 0.85
    # Restored from v1 (73f5db0/eccd810; removed in 12e397a as an incidental bundle alongside an
    # unrelated upgrade-station fix): one down-drag "verification scroll" performed before the
    # very first new-level red-icon rescan, forcing a fresh render before trusting a miss. Kept
    # here rather than on ScrollConfig by deliberate decision, despite overlapping defaults —
    # ScrollConfig is independently used by the oscillating FIND_RED_ICONS/OPEN_BOXES/
    # UPGRADE_STATS scroll and must not be conflated with this one-shot verification step. Origin
    # point reuses click_targets.scroll_start_pos; only distance/duration/settle timing are here.
    verification_scroll_distance: int = 200
    # The same gesture as the pinned ScrollConfig.duration (0.3 s moved 19/19 wherever the camera
    # could move); a drag that does not move would be a tap at scroll_start_pos. What follows only
    # reads the HUD footer badge and the Open dialog, which do not depend on the camera having
    # stopped, so the settle only has to guarantee a frame showing the game's answer to the
    # input: input -> first visible UI response max 308.4 ms after click() return (n=40) -> 0.309.
    # The pause adds nothing on top of that: 0.
    verification_scroll_duration: float = 0.3
    verification_scroll_settle_delay: float = 0.309
    verification_scroll_interval_pause: float = 0.0


@dataclass(frozen=True, slots=True)
class ScrollConfig:
    pixel_step: int = 180
    distance_ratio: float = 1.0
    max_cycles: int = 2
    increment_step: int = 3
    max_idle_pass_attempts: int = 1
    # Operator pins: duration, post_scroll_settle and interval_pause 0.3 s each. Measured with
    # them: 0.3 s drags (16 ms press) moved 19/19 wherever the camera could move; the camera comes
    # to rest 130-627 ms after the release (n=12). Strategy samples from release: a tracked pan and
    # two still pairs of changing frames can reveal a station early; otherwise a landing needs
    # settle + pause + one observation interval (0.646 s, past the 627 ms rest) and two still
    # samples, with max(12, ceil(3.6 / 0.046)) = 79 extra observations (~3.6 s) for a slow landing.
    # The settle is also the liveness/anchor re-check pause in strategy FIND_RED_ICONS.
    # Legacy caveat (strategy.enabled False): the legacy scroll waits only settle + pause (0.6 s)
    # before the box scan.
    interval_pause: float = 0.3
    post_scroll_settle: float = 0.3
    duration: float = 0.3
    # Stall alert: after this many completed scrolls in a row with no box opened, upgrade held,
    # stats upgrade or level completed, log a WARNING and probe box detection on the next scan.
    # 150 idle passes is ~7 min in the no-work loop (FIND, UPGRADE_STATS, OPEN, SCROLL, OPEN:
    # ~3.0 s per scroll with these timings); the Sep 8-25 logs held 12 idle-scroll stalls
    # of >= 5 min (10 of them >= 9 min, longest 5.3 h) in which the bot logged nothing.
    # Repeats every multiple. 0 disables.
    stall_scrolls_before_alert: int = 150
    # Early, log-only probe: once per idle streak, at this many completed scrolls (~1.5 min), one
    # INFO line says what box AND red-icon detection saw on the next scan. It never alerts and never
    # triggers the dead-game relaunch (that stays at stall_scrolls_before_alert). The 150-scroll
    # alert can't name a stall that is stopped by hand sooner (Oct 9: stopped at ~110 scrolls, so no
    # probe data existed); healthy streaks of this length are ~3 a day. 0 disables.
    stall_probe_scrolls: int = 30


@dataclass(frozen=True, slots=True)
class GameRecoveryConfig:
    """Revive a dead game over adb. The 09-30 logs held two stalls (39 and 21 min) where the stall
    probe saw a static frame (dark, or bright and frozen; mean-abs-diff 0.06-0.86 over minutes) and
    the bot scrolled for nothing until a human stopped it."""

    enabled: bool = True
    adb_path: str = "adb"
    device_serial: str | None = None
    scrcpy_path: str = "scrcpy"
    # Strategy liveness: no thumbnail change >= static_recent_delta across FIND passes for this
    # long queues a relaunch (force-stop + cold start). Measured: a calm farm with no input never
    # crossed 3.0 in 300 s (8,279 changed frames, 371 thumbnails), so stillness alone cannot tell
    # calm from frozen; in active play the longest FIND-to-FIND stretch without a 3.0 change was
    # 17.5 s (n=1,343). All 20 relaunches in bot.log were liveness waits (input suspended after a
    # localization failure) on a live game (every recovery tail "changing"), each waiting the full
    # window. 1.5 x the longest legitimate static span: an ignored red X (suppress 31.7 + one
    # storm 1.67 = 33.4 s) outlasts the 17.5 s active stretch: 50.1.
    stale_after_seconds: float = 50.1
    # The game's package is found once at start: the single installed package whose id contains
    # this (case-insensitive). Zero or several matches disable relaunch rather than guess.
    # Checked on the real phone (09-30): the game is com.hwqgrhhjfd.idlefastfood. "eatventure"
    # matches nothing there, and "food" also matches com.global.foodpanda.android.
    package_hint: str = "idlefastfood"
    # Mean-abs-diff on a 64x36 gray thumbnail between the first scan of an idle streak and the
    # scan at the stall alert (~7.5 min later). A live farm animates; measured static frames 0.86.
    static_frame_delta: float = 1.5
    # The same measure against a RECENT scan of the streak (the early-probe scan, then the previous
    # alert's scan) instead of its first one. The first scan can predate the freeze: on 2026-10-16
    # a New Level panel dimmed and stopped the screen after it (delta vs streak start 78-82, "alive"
    # on all 48 alerts, 8.7 h lost) while consecutive scans differed by 0.4-1.5. Healthy farms
    # measured >= 5.4 (n=1,663 five-minute samples, median ~37), so 3.0 keeps ~2x margin each side.
    static_recent_delta: float = 3.0
    # Length of the recovery window after the launch command: the main flow stays suspended for
    # all of it, and only the red-X rule runs (cold start + any popups); see _recover_popups. The
    # 5 s _RECOVERY_TAIL_SECONDS verdict must judge a game that is already up, or a static loading
    # screen triggers another relaunch. bot.log, 20 relaunches: 0 cold-start X popups, and every
    # tail over [33, 38] s read "changing" (span 21-35). Not re-measured (force-stopping the game
    # was outside the authorized probes): game alive by 33 s + the 5 s tail = 38.0. Resume then
    # still waits resume.idle_seconds before the flow restarts.
    relaunch_settle_seconds: float = 38.0
    # Pause between X scans when no X is on screen (recovery window), also the scrcpy-window poll
    # at startup: F max 149 - minimum X check 4.9 = 144.1 -> 0.145, so each scan reads a new frame.
    recovery_poll_seconds: float = 0.145
    # Per adb call, and the wait for a launched scrcpy window (_prepare_mirror polls for
    # command_timeout) or for one to exit. A deadline: only a failing call waits it out, and a
    # timed-out `adb devices` check reads as a disconnect that needs a manual restart. Slowest adb
    # call measured: monkey 1.68 s (n=20, no-op package); screencap 0.75; dumpsys 0.17. UNMEASURED:
    # scrcpy cold start (the running mirror was left alone); bot.log's only evidence bounds a
    # managed mirror coming up at <= 11.6 s after a stop (including a key press). 2 x 11.6 = 23.2.
    command_timeout: float = 23.2
    # The 1 Hz device check (adb devices + dumpsys window displays, ~70-106 ms measured) runs on a
    # background thread while the bot runs; the step reads its latest result instead of blocking.
    # Reactions (disconnect, relaunch, stop) stay on the bot thread. A result older than 2.5 s, or a
    # forced check, still runs the adb calls synchronously. False = the old blocking check.
    background_device_poll: bool = True


@dataclass(frozen=True, slots=True)
class ResumeConfig:
    """Auto-resume after the bot stopped itself on a window or focus error. Over Sep 28-Oct 6,
    44.5 of 205 hours went to such stops followed by nothing until a person came back. Off by
    default until 2026-10-27: the check only LOGGED what it would do (shadow mode). That log showed
    that live resume alone recovers almost nothing: in 7 of 8 stops another app had the focus, and
    start() never takes the focus. So it is on now, and `raise_window` lets it bring the game
    window up once nobody has touched the PC for idle_seconds."""

    enabled: bool = True
    # Seconds between checks; also the first backoff step after a failed live attempt (then x2 per
    # failure up to 900 s). Checks only run on a cursor sample, every 1 s (_RESUME_SAMPLE_SECONDS),
    # so 1.0 is the fastest that does anything; a check's window query costs a few ms.
    check_seconds: float = 1.0
    # No key press and no cursor movement for this long before the bot may start itself: it never
    # takes the mouse from someone who is at the PC. Not measurable: the operator's choice
    # (2026-12-02: 60 s, so reading counts as present). It costs nothing unattended (the last
    # input is long past, so the first check resumes); it only delays a resume while someone
    # recently used the PC.
    idle_seconds: float = 60.0
    # Deprecated compatibility field; recoverable failures now retry indefinitely.
    max_attempts: int = 0
    # Bring the game window to the front when the PC has been idle for idle_seconds and the window
    # is not already ready (another app has the focus). Skipped while the session is locked.
    # False keeps the old rule: only start a window that is already in front.
    raise_window: bool = True


@dataclass(frozen=True, slots=True)
class CloseButtonConfig:
    """The red X that closes boot/event popups (the Offline Earnings dialog after a relaunch), which
    takes priority over every handler except the hard-locked New Level flow."""

    enabled: bool = True
    template_names: tuple[str, ...] = ("redX",)
    # Built from assets/redX.png's own masked pixels (coral red face hue 1-2, S 105-190, V 207-255;
    # white glyph S <= 66, V >= 238), the way the box ranges were built. On the true X the ratio is
    # >= 0.944 under stress; real-frame false matches reach 0.21, so 0.85 leaves 0.09 / 0.64.
    hsv: HsvGate = HsvGate(
        ranges=(
            HsvRange((0, 90, 180), (12, 255, 255)),
            HsvRange((166, 90, 180), (179, 255, 255)),
            HsvRange((0, 0, 225), (179, 70, 255)),
        ),
        min_match_ratio=0.85,
    )
    min_distance: int = 20
    nms_iou_threshold: float = 0.20
    # Cheap prefilter so the rule can run every step: the full masked match costs ~85 ms on a
    # 780x360 frame, a red-block scan ~4 ms. The X button is a solid red block of block_window px
    # (its on-screen size, 38): 0.93 of the window on the real X under JPEG q40 / noise / brightness
    # stress, at most 0.31 on real farm frames, so 0.60 leaves room on both sides. Only a frame
    # with such a block is handed to the template match, and only the area around the block.
    block_ranges: tuple[HsvRange, ...] = (
        HsvRange((0, 90, 180), (12, 255, 255)),
        HsvRange((166, 90, 180), (179, 255, 255)),
    )
    block_window: int = 38
    block_min_fraction: float = 0.60
    # Wait after the tap, so no X is left anywhere near before the next capture: the stats panel's
    # X slides down while it closes (seen at (308, 250) then (308, 256)), and a second tap would
    # land on the scene under it. Stats X tap -> no X within 40 px for good: 131-193 ms after
    # click() return (n=10) -> 0.193. A live run found no X left after the tap's settle (2/2).
    settle_delay: float = 0.193
    # Guard for absolute priority: the same spot tapped this many times in a row means the tap is
    # not closing it (or it is not an X), so the rule stands down for suppress_seconds instead of
    # starving every other behaviour. One stuck storm is 6 x (X check max 37.7 + tap max 47 +
    # settle 193) ms = 1.67 s; 19 storms keep the rule at <= 5% of the time if it never closes:
    # 31.6 -> 31.7.
    max_consecutive_clicks: int = 6
    suppress_seconds: float = 31.7
    # Hard-lock layer 2: after any step in a New Level state, the X rule stays off this long, so
    # whatever dialog is still open runs exactly as it does without the rule: the slowest measured
    # UI transition (354 ms; the footer New Level dialog came up in 284, n=1) + one worst frame
    # gap (149 ms) = 0.503.
    new_level_lock_seconds: float = 0.503


@dataclass(frozen=True, slots=True)
class TelegramConfig:
    enabled: bool = False
    bot_token: str = field(default="", repr=False)
    chat_id: str = ""
    queue_maxsize: int = 100
    # TelegramNotifier._send's 5 s HTTP timeout applies to the connect and to each read separately,
    # so one post can take up to 2 x 5 s; 10.0 never abandons an in-flight request. Shutdown only.
    close_timeout: float = 10.0


@dataclass(frozen=True, slots=True)
class ForbiddenZoneConfig:
    click_zone: Zone = Zone(60, 260, 668, None)
    event_zone_options: dict[int, Zone] = field(
        default_factory=lambda: {
            1: Zone(310, 360, 70, 260),
            2: Zone(310, 360, 70, 320),
            3: Zone(310, 360, 70, 370),
        }
    )
    numbered_zones: tuple[Zone, ...] = (
        Zone(0, 55, 50, 255),
        Zone(0, 56, 642, 705),
        Zone(157, 203, 48, 91),
        Zone(60, 300, 710, 766),
    )


@dataclass(frozen=True, slots=True)
class StationLayout:
    """An independently verified endpoint on a complete, top-relative restaurant board."""

    title_template: str
    stations: tuple[Point, ...]
    first: Point | None = None
    last: Point | None = None


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    # MAX/non-MAX and station positions validated with the recorded 360x780 fixtures.
    enabled: bool = True
    calibrated: bool = True
    camera_edge_checks_first: bool = True  # False trusts the starting view after a confirmed Open.
    max_templates: tuple[str, ...] = ("stationMax", "stationMaxSmall", "stationMaxMedium")
    locked_template: str = "stationLocked"
    locked_threshold: float = 0.975  # native cash-gap controls score as low as0.97576
    locked_price_hsv: HsvGate = HsvGate((
        HsvRange((0, 180, 150), (10, 255, 255)),
        HsvRange((170, 180, 150), (179, 255, 255)),
    ), 0.01)
    panel_template: str = "stationPanel"
    unlock_panel_template: str = "stationUnlockPanel"
    marker_templates: tuple[str, ...] = (
        "stationMarkerWide", "stationMarkerTall", "stationMarkerSquare", "stationMarkerFlat",
        # ponytail: Coffee is the calibrated built landmark; add other foods after capture.
        "stationBuiltCoffee", "stationBuiltCoffeeMachine",
    )
    marker_threshold: float = 0.83
    restaurant_template: str = "restaurantStart"
    city_template: str = "cityArrival"
    city_continue_template: str = "cityOkay"
    boost_templates: tuple[str, str] = ("boost48", "boost480")
    threshold: float = 0.98
    panel_threshold: float = 0.96
    max_threshold: float = 0.90
    max_text_min_value: int = 230
    # Original 3/3/6/6 sweep, then one directed endpoint pass (up to 6 travel + 2 checks).
    # Stop as soon as the required edge/target is verified; no third oscillation cycle.
    viewport_limit: int = 26
    # Minimum interval between target observations, landing samples and pre-hold verify rounds.
    # 0.046 = the p99 cost of one landing tick (capture + stillness + arrows, n=50), so landing
    # ticks are paced by this value and the sampler's give-up budget keeps its ~4.3 s real time
    # (a smaller value would stretch it as work / interval). Repeated frames are handled by the
    # sampler, and the two-read confirmations elsewhere are spaced by >= 150 ms of panel work,
    # past F max 149 (P(identical frame) at 150 ms spacing: 0/30,207).
    target_observation_interval: float = 0.046
    # Operator pin: 120 s, counted from the first panel attached to FIRST. A MAX at the deadline
    # takes the SECOND route.
    first_station_timeout_seconds: float = 120.0
    # Evidence wait after a second panel failure (_wait_for_station_panel). After a cash unlock the
    # game ignores taps on the new station for a while: bot.log 2026-12-02, 7 unlocks, every tap
    # 8.1-20.5 s after the unlock opened nothing; taps 26.5 and 36.6 s after worked. The wait
    # begins 11.7-23.6 s after the unlock, so 26.5 - 11.7 = 14.8 -> 15.0 s between re-taps of an
    # unchanged station keeps the first re-tap after the earliest observed success.
    panel_retap_seconds: float = 15.0
    # Re-taps at 15/30/45/60 s cover a blackout up to 11.7 + 60 = 71.7 s after the unlock, ~2x the
    # slowest observed success (36.6 s); past this the restaurant is re-surveyed from FIRST, the
    # same reset as a manual Z-stop + Z-start (which ended every such stall by hand).
    panel_wait_limit_seconds: float = 75.0
    # Add a layout only when a recording independently identifies the endpoint's ordinal.
    endpoint_layouts: tuple[StationLayout, ...] = ()


@dataclass(frozen=True, slots=True)
class MeasurementConfig:
    loadout: str = "unknown"
    candidate: bool = True


@dataclass(frozen=True, slots=True)
class BotConfig:
    paths: PathsConfig
    window: WindowConfig = field(default_factory=WindowConfig)
    scrcpy_recovery: ScrcpyRecoveryConfig = field(default_factory=ScrcpyRecoveryConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    red_icon: RedIconDetectionConfig = field(default_factory=RedIconDetectionConfig)
    box: BoxDetectionConfig = field(default_factory=BoxDetectionConfig)
    upgrade_station: UpgradeStationConfig = field(default_factory=UpgradeStationConfig)
    input_timing: InputTimingConfig = field(default_factory=InputTimingConfig)
    flow_timing: FlowTimingConfig = field(default_factory=FlowTimingConfig)
    capture_regions: CaptureRegionConfig = field(default_factory=CaptureRegionConfig)
    click_targets: ClickTargetConfig = field(default_factory=ClickTargetConfig)
    stats_upgrade: StatsUpgradeConfig = field(default_factory=StatsUpgradeConfig)
    red_icon_zones: RedIconZoneConfig = field(default_factory=RedIconZoneConfig)
    level_transition: LevelTransitionConfig = field(default_factory=LevelTransitionConfig)
    scroll: ScrollConfig = field(default_factory=ScrollConfig)
    telegram: TelegramConfig = TelegramConfig()
    forbidden_zones: ForbiddenZoneConfig = field(default_factory=ForbiddenZoneConfig)
    game_recovery: GameRecoveryConfig = field(default_factory=GameRecoveryConfig)
    close_button: CloseButtonConfig = field(default_factory=CloseButtonConfig)
    resume: ResumeConfig = field(default_factory=ResumeConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    measurement: MeasurementConfig = field(default_factory=MeasurementConfig)
