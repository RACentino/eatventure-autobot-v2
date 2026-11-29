"""Opt-in wall-clock accounting on the normal game loop's dispatch thread."""

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from functools import wraps
from typing import Any

from eatventure_autobot.runtime.bot import EatventureBot
from eatventure_autobot.runtime.progress import ProgressLedger

logger = logging.getLogger(__name__)


def profile_session(
    bot: EatventureBot, ledger: ProgressLedger, clock: Callable[[], float] = time.perf_counter,
) -> None:
    totals: dict[str, float] = defaultdict(float)
    started = ledger.record["seconds"].copy()
    initial_clears = ledger.record["completions"]
    category: str | None = None
    hold_state = "unknown"
    since = clock()
    active = ledger.category == "active"

    def switch(next_category: str | None) -> None:
        nonlocal since, category, active
        now = clock()
        if category is not None and active:
            key = f"hold_{hold_state}" if category == "hold" else category
            totals[key] += now - since
        since, category = now, next_category
        active = ledger.category == "active"

    def instrument(owner: object, name: str, label: str) -> None:
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args: Any, **kwargs: Any) -> Any:
            nonlocal hold_state
            previous = category
            if previous is None and name != "step":
                return original(*args, **kwargs)
            switch(label)
            if label == "hold":
                hold_state = "unknown"
            try:
                result = original(*args, **kwargs)
                if name == "_held_station_view":
                    hold_state = result.state.value
                return result
            finally:
                switch(previous)

        setattr(owner, name, measured)

    instrument(bot, "step", "dispatch")
    for name, label in (("_sleep", "settle_wait"), ("_held_station_view", "matching"),
                        ("_device_available", "device_checks")):
        instrument(bot, name, label)
    for name in (
        "find_boxes", "read_stats_badge", "stats_icon_seen", "stats_panel_ready",
        "visible_station_arrows", "station_arrow_near", "station_targets",
        "positional_station_targets", "unbuilt_station_targets",
        "endpoint_station_targets", "station_panel_bounds", "read_station_panel", "viewport_still",
        "viewport_translation", "find_close_buttons", "city_arrival", "find_city_continue",
        "find_red_icons", "find_new_level_button", "new_level_icon_seen", "restaurant_start",
        "find_unlock_button", "raw_unlock_match", "cash_coin_visible", "find_upgrade_station",
        "find_upgrade_station_candidates", "boost_level", "empty_world_point",
    ):
        instrument(bot._vision, name, "matching")
    instrument(bot._vision, "capture", "capture")
    instrument(bot._vision, "ensure_target_ready", "device_checks")
    instrument(bot._input, "is_target_foreground", "device_checks")
    for name in ("click", "precise_click", "spam_click_at", "drag"):
        instrument(bot._input, name, "input")
    instrument(bot._input, "hold_at", "hold")
    instrument(ledger, "save", "persistence")

    def report() -> None:
        if category is not None:
            switch(category)
        values = totals.copy()
        seconds = ledger.record["seconds"]
        active = seconds["active"] - started["active"]
        values["active_outside_steps"] = max(0., active - sum(values.values()))
        values["recovery"] = seconds["recovery"] - started["recovery"]
        clears = ledger.record["completions"] - initial_clears
        ranked = sorted(((k, v) for k, v in values.items() if v > 0), key=lambda p: -p[1])
        seconds_text = " ".join(f"{k}={v:.2f}" for k, v in ranked)
        per_clear = (" ".join(f"{k}={v / clears:.2f}" for k, v in ranked)
                     if clears else "unavailable")
        logger.info("Throughput profile build=%s clears=%d seconds[%s] seconds/clear[%s]",
                    ledger.identity, clears, seconds_text, per_clear)

    # Each report covers this process since launch, including work before the first clear.
    def reporting(original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def run(*args: Any, **kwargs: Any) -> Any:
            try:
                return original(*args, **kwargs)
            finally:
                report()
        return run

    for name in ("_report_level_completion", "close"):
        setattr(bot, name, reporting(getattr(bot, name)))
