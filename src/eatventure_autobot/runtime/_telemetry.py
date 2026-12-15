"""Metrics line and level reports: everything the bot only reports.

Moved out of bot.py unchanged; EatventureBot inherits it. What it reaches on self is declared
at the top of the class."""

import logging
import time
from collections.abc import Callable, Collection

import numpy as np

from eatventure_autobot.domain.config import BotConfig
from eatventure_autobot.domain.protocols import Notifier
from eatventure_autobot.domain.state import NewLevelRoute, State, StationPanel
from eatventure_autobot.domain.types import Point
from eatventure_autobot.state.context import FlowContext, LevelMark

logger = logging.getLogger("eatventure_autobot.runtime.bot")

# A gap between two box scans longer than this spans a stop or a long New Level / hold stretch, not
# the cadence crates are caught at; it is left out of the box_gap_ms tally.
_BOX_GAP_MAX_SECONDS = 120.0
# A hold within this much of click_hold_max_duration ran to the cap (one poll gap of slack).
_HOLD_CAP_SLACK_SECONDS = 0.1


def _top_close_position(positions: dict[Point, int]) -> str:
    """The most-tapped X position as 'x,yxCOUNT' text (e.g. 308,250x3698), or 'none': the unattended
    logs' only clue to which popup keeps coming back."""
    if not positions:
        return "none"
    (x, y), count = max(positions.items(), key=lambda item: item[1])
    return f"{x},{y}x{count}"


def _popup_summary(samples: Collection[int]) -> str:
    """p50/p95/max of recent ms samples (box_gap_ms, stats_burst_ms; nearest rank), or '-'."""
    if not samples:
        return "-"
    ordered = sorted(samples)

    def pick(share: float) -> int:
        return ordered[round(share * (len(ordered) - 1))]

    return f"{pick(0.5)}/{pick(0.95)}/{ordered[-1]}"


# Short labels for the panel-verdict tallies on the metrics line.
_PANEL_LABELS = (
    (StationPanel.AFFORDABLE, "aff"),
    (StationPanel.LOCKED, "grey"),
    (StationPanel.MAX, "max"),
    (StationPanel.UNKNOWN, "unk"),
)


def _panel_mix(counts: dict[StationPanel, int]) -> str:
    """'aff:12,grey:30,max:4,unk:2': station panel verdicts by kind."""
    return ",".join(f"{label}:{counts.get(panel, 0)}" for panel, label in _PANEL_LABELS)


def _nl_routes(attempts: dict[NewLevelRoute, int], done: dict[NewLevelRoute, int]) -> str:
    """'footer:12/1,open:30/2': finished New Level sequences / completions per way in, or '-'."""
    ways = sorted(attempts.items())
    return ",".join(f"{route}:{count}/{done.get(route, 0)}" for route, count in ways) or "-"


def frame_thumbnail(frame: np.ndarray) -> np.ndarray:
    """64x36 grayscale subsample, enough to tell a frozen or dimmed view from a live one.
    ponytail: nearest-pixel sampling, not an area average; it only has to distinguish an identical
    frame (delta 0) from an animated one, so no cv2 call and any frame size works. Subsampling
    before the channel mean gives the same array as averaging the whole frame first (each output
    pixel is the mean of the same three values), ~9 ms -> ~0.2 ms per frame."""
    rows = np.linspace(0, frame.shape[0] - 1, 36).astype(int)
    cols = np.linspace(0, frame.shape[1] - 1, 64).astype(int)
    sampled = frame[rows][:, cols]
    return np.asarray(sampled.mean(axis=2) if sampled.ndim == 3 else sampled.astype(np.float64))


class _TelemetryMixin:
    # What this mixin reaches on self. EatventureBot.__init__ (bot.py) creates the attributes;
    # the methods live in bot.py or another mixin.
    _clock: Callable[[], float]
    _close_check_seconds: float
    _config: BotConfig
    _config_fingerprint: str
    _last_box_scan_at: float | None
    _last_metrics_at: float
    _latest_thumb: np.ndarray | None
    _metrics_thumb: np.ndarray | None
    _notifier: Notifier
    _state_calls: dict[State, int]
    _state_seconds: dict[State, float]
    context: FlowContext

    def _maybe_log_metrics(self) -> None:
        interval = self._config.flow_timing.metrics_log_interval
        now = time.monotonic()
        if interval <= 0 or now - self._last_metrics_at < interval:
            return
        self._last_metrics_at = now
        self._log_metrics()

    def _log_metrics(self) -> None:
        """One parseable line: run_s is time spent inside handlers (not the 5 ms loop wake), and
        each state's share of it — where the run actually went."""
        total = sum(self._state_seconds.values())
        shares = " ".join(
            f"{state.name}={100 * seconds / total:.1f}%"
            for state, seconds in self._state_seconds.items()
            if seconds > 0
        )
        context = self.context
        logger.info(
            "metrics cfg=%s run_s=%.0f levels=%d holds=%d boxes=%d guard_trips=%d "
            "hold_capped=%d hold_avg_s=%.1f hold_grey_s=%.1f "
            "nl_unlock_miss=%d "
            "frame_delta_5m=%s close_clicks=%d "
            "close_suppressed=%d close_check_s=%.1f close_top=%s "
            "box_zone_skips=%d box_click_fails=%d box_floods=%d stats_checks=%d stats_hits=%d "
            "stats_early=%d stats_burst_ms=%s stats_unk=%d/%d stats_rescued=%d "
            "post_scroll_boxes=%d check_unlock_clicks=%d box_gap_ms=%s nl_greyed_exits=%d "
            "nl_routes=%s "
            "panels=%s post_unlock=%s rereads=%d max_forgotten=%d dismissals=%d dismiss_reopens=%d "
            "nl_hits=in:%d,out:%d still_gestures=%d game_launches=%d "
            "calls=%s | %s",
            self._config_fingerprint,
            total,
            context.total_levels_completed,
            context.holds_completed,
            context.boxes_opened_total,
            context.box_guard_trips,
            context.holds_capped,
            context.hold_seconds_total / max(1, context.holds_completed),
            context.hold_grey_seconds / max(1, context.holds_completed),
            context.nl_unlock_miss,
            self._frame_delta_since_last_metrics(),
            context.close_clicks,
            context.close_suppressed,
            self._close_check_seconds,
            _top_close_position(context.close_positions),
            context.box_zone_skips,
            context.box_click_fails,
            context.box_floods,
            context.stats_checks,
            context.stats_hits,
            context.stats_early,
            _popup_summary(context.stats_burst_ms),
            context.stats_unk_reads,
            context.stats_unk_stops,
            context.stats_rescued,
            context.post_scroll_boxes,
            context.check_unlock_clicks,
            _popup_summary(context.box_gap_ms),
            context.nl_greyed_exits,
            _nl_routes(context.nl_attempts, context.nl_done),
            _panel_mix(context.panel_reads),
            _panel_mix(context.post_unlock_reads),
            context.rereads,
            context.max_forgotten,
            context.dismissals,
            context.dismiss_reopens,
            context.nl_hits_inside,
            context.nl_hits_outside,
            context.still_gestures,
            context.game_launches,
            ",".join(f"{state.name}:{count}" for state, count in self._state_calls.items() if count)
            or "-",
            shares or "-",
        )

    def _frame_delta_since_last_metrics(self) -> str:
        """Mean-abs-diff between the latest scan and the one at the previous metrics line: how much
        the farm animates between metrics lines (a frozen picture reads ~0). Diagnostics only."""
        latest, before = self._latest_thumb, self._metrics_thumb
        self._metrics_thumb = latest
        if latest is None or before is None:
            return "n/a"
        return f"{np.abs(latest - before).mean():.1f}"

    def _record_box_scan(self) -> None:
        """Notes the gap since the previous OPEN_BOXES capture (box_gap_ms in the metrics line)."""
        now = self._clock()
        last, self._last_box_scan_at = self._last_box_scan_at, now
        if last is not None and now - last <= _BOX_GAP_MAX_SECONDS:
            self.context.box_gap_ms.append(round(1000 * (now - last)))

    def _record_hold(self, seconds: float) -> None:
        self.context.hold_seconds_total += seconds
        # Within one poll gap of the cap = the clock ran out, not the popup vanishing.
        cap = self._config.upgrade_station.click_hold_max_duration
        if seconds >= cap - _HOLD_CAP_SLACK_SECONDS:
            self.context.holds_capped += 1

    def _level_mark(self) -> LevelMark:
        context = self.context
        return LevelMark(
            sum(self._state_seconds.values()),
            context.holds_completed,
            context.boxes_opened_total,
            context.nl_unlock_miss,
        )

    def _report_level_completion(self) -> None:
        elapsed = self._level_mark().run_s - self.context.level_start_mark.run_s
        logger.info(
            "Restaurant %s completed in %.1f active handler seconds confirmed=true",
            self.context.total_levels_completed,
            elapsed,
        )
        # Breakdown in active handler seconds, matching the completion message above.
        # "before" = up to the first New Level sighting, "after" = from it to the completion; a
        # level with no recorded sighting counts wholly as "before". The running time of the handler
        # that is completing the level is not in _state_seconds yet (a few seconds at most).
        context = self.context
        start, end = context.level_start_mark, self._level_mark()
        seen = context.nl_first_mark or end
        context.level_start_mark, context.nl_first_mark = end, None
        logger.info(
            "Level %d breakdown: run_s=%.0f holds=%d boxes=%d unlock_miss=%d | "
            "before_nl: run_s=%.0f holds=%d boxes=%d | after_nl: run_s=%.0f holds=%d boxes=%d",
            context.total_levels_completed,
            end.run_s - start.run_s,
            end.holds - start.holds,
            end.boxes - start.boxes,
            end.unlock_miss - start.unlock_miss,
            seen.run_s - start.run_s,
            seen.holds - start.holds,
            seen.boxes - start.boxes,
            end.run_s - seen.run_s,
            end.holds - seen.holds,
            end.boxes - seen.boxes,
        )
        self._notifier.notify_new_level(self.context.total_levels_completed, elapsed)
