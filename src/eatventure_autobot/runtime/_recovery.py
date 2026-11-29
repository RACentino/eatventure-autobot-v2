"""Gameplay popup handling and state watchdog."""

import logging
import math
from collections.abc import Callable
from threading import Event
from typing import TYPE_CHECKING

import numpy as np

from eatventure_autobot.domain.config import BotConfig
from eatventure_autobot.domain.protocols import InputController
from eatventure_autobot.domain.state import X_LOCKED_STATES, State
from eatventure_autobot.domain.types import MatchCandidate, Point
from eatventure_autobot.resilience.watchdog import StallWatchdog, WatchdogVerdict
from eatventure_autobot.runtime.vision import GameVision
from eatventure_autobot.state.context import FlowContext

logger = logging.getLogger("eatventure_autobot.runtime.bot")


class _RecoveryMixin:
    # What this mixin reaches on self. EatventureBot.__init__ (bot.py) creates the attributes;
    # the methods live in bot.py or another mixin.
    _clock: Callable[[], float]
    _asset_frame_at: float | None
    _station_tap: tuple[int, Point] | None
    _close_check_seconds: float
    _close_last_pos: Point | None
    _close_motion: tuple[Point, float, float] | None = None
    _close_level_lock_until: float
    _close_streak: int
    _close_attempts: int = 0
    _close_suppressed_until: float
    _config: BotConfig
    _input: InputController
    _stop_requested: Event
    _last_handled_state: State | None
    _vision: GameVision
    _watchdog: StallWatchdog
    _unknown_screen_logged_at: float | None = None
    context: FlowContext
    state: State

    if TYPE_CHECKING:
        def _sleep(self, duration: float) -> bool: ...

    def _observe_stall(self) -> tuple[bool, np.ndarray | None]:
        """Choose the owner from a fresh frame when verified outcomes stop arriving."""
        now = self._clock()
        interval = self._config.flow_timing.state_stall_timeout_seconds
        if (self.state == State.CONFIRM_RESTAURANT
                or now - self.context.station_progress_at < interval):
            return False, None
        frame = self._vision.capture()
        search_y = self._config.capture_regions.max_search_y
        if self._vision.city_arrival(frame):
            owner = State.FIND_RED_ICONS
        elif self._vision.restaurant_start(frame):
            owner = (self.state if self.state == State.WAIT_FOR_UNLOCK else State.TRANSITION_LEVEL)
        elif self.state == State.WAIT_FOR_UNLOCK and self._vision.find_unlock_button(frame).found:
            owner = self.state
        elif self._vision.station_panel_bounds(frame) is not None:
            owner = (State.FIND_RED_ICONS if self.state in X_LOCKED_STATES else self.state)
        elif self._vision.find_new_level_button(frame[:search_y]).found:
            owner = State.TRANSITION_LEVEL
        elif self._vision.new_level_icon_seen(frame):
            owner = State.CHECK_NEW_LEVEL
        elif self._vision.restaurant_world_visible(frame):
            owner = (State.FIND_RED_ICONS if self._unknown_screen_logged_at is not None
                     or self.state in X_LOCKED_STATES else self.state)
        elif (self._config.close_button.enabled and self.state not in X_LOCKED_STATES
              and (buttons := self._vision.find_close_buttons(frame))):
            # A fullscreen popup can hide the restaurant. Only its recognized close is actionable.
            handled, _ = self._dismiss_popup(frame, buttons)
            self._station_tap = None
            if not handled:
                self._sleep(1.)
            return True, None
        else:
            if (self._unknown_screen_logged_at is None
                    or now - self._unknown_screen_logged_at >= 300):
                logger.warning("Unattended gameplay: unknown screen state=%s "
                               "outcome_age_s=%.1f next_retry_s=1",
                               self.state.name, now - self.context.station_progress_at)
                self._unknown_screen_logged_at = now
            self._sleep(1.)
            return True, None
        if owner != self.state:
            self.state = owner
            self.context.state_attempt = 1
            self.context.new_level_red_icon_verified = False
        self._unknown_screen_logged_at = None
        return False, frame

    def _dismiss_popup(
        self, frame: np.ndarray | None = None, found: list[MatchCandidate] | None = None,
    ) -> tuple[bool, np.ndarray | None]:
        """Red-X priority: runs before the state handler, so it outranks every handler and asset.
        A tap consumes the step. A clean frame can serve the next read during this step.

        Hard lock for the New Level dialog (its X looks exactly like this one), two layers, either
        of which blocks the tap:
        1. state: while CHECK_NEW_LEVEL / TRANSITION_LEVEL / WAIT_FOR_UNLOCK owns the screen, return
           before any capture;
        2. afterwards: for new_level_lock_seconds after any step in those states (attempt, miss or
           completion), leave the screen alone so a dialog still open is left to the flow.
        Deliberately NOT a lock on seeing the `unlock` button: that template also matches the blue
        "Collect x2" button of the Offline Earnings popup (0.935 vs a 0.905 threshold), which would
        have locked out the very popup this rule exists for.
        A stationary X gets one retry budget. Overlapping popups can use two budgets in total
        before the rule gives the game handler a turn."""
        config = self._config.close_button
        if not config.enabled or self.state in X_LOCKED_STATES:
            return False, frame
        now = self._clock()
        if now < self._close_level_lock_until or now < self._close_suppressed_until:
            return False, frame
        if frame is None:
            frame = self._vision.capture()
        self._asset_frame_at = self._clock() if self.state == State.HOLD_UPGRADE_STATION else None
        if found is None:
            found = self._vision.find_close_buttons(frame)
        if self._config.measurement.detailed:
            self._close_check_seconds += self._clock() - now
        if not found:
            self._close_last_pos, self._close_streak = None, 0
            self._close_attempts = 0
            self._close_motion = None
            return False, frame
        target = found[0]
        x, y = target.center
        motion = self._close_motion
        previous = self._close_last_pos if motion is None else motion[0]
        same_spot = (previous is not None
                     and math.dist(previous, target.center) <= config.min_distance)
        moving_timeout = False
        if same_spot and (motion is not None or previous != target.center):
            # A closing X slides before vanishing. Keep sampling so a distinct popup can win
            # immediately; a shifted X must stay at one position for a whole settle interval.
            observed_at = self._clock()
            started = observed_at if motion is None else motion[1]
            stable_since = observed_at if motion is None or previous != target.center else motion[2]
            if previous != target.center or observed_at - stable_since < config.settle_delay:
                self._close_motion = target.center, started, stable_since
                moving_timeout = observed_at - started >= max(0.001, config.settle_delay) * (
                    config.max_consecutive_clicks
                )
                if not moving_timeout:
                    return True, None
        self._close_motion = None
        if (same_spot and (moving_timeout or self._close_streak >= config.max_consecutive_clicks)
                or self._close_attempts >= 2 * config.max_consecutive_clicks):
            self.context.close_suppressed += 1
            self._close_suppressed_until = now + config.suppress_seconds
            logger.warning(
                "Red X at (%d, %d) still there after %d taps in this popup sequence, "
                "next_retry_s=%.1f",
                x,
                y,
                self._close_attempts,
                config.suppress_seconds,
            )
            self._close_last_pos, self._close_streak = None, 0
            self._close_attempts = 0
            return False, None
        self._close_attempts += 1
        self._close_streak = self._close_streak + 1 if same_spot else 1
        self._close_last_pos = (x, y)
        self._tap_close_button(target)
        return True, None

    def _tap_close_button(self, target: MatchCandidate) -> bool:
        if self._stop_requested.is_set():
            return False
        x, y = target.center
        context = self.context
        # check_forbidden=False: the X is the intended target, wherever the popup puts it (same
        # precedent as the stats button).
        clicked = self._input.click(x, y, check_forbidden=False)
        if clicked:
            context.close_clicks += 1
        context.close_positions[(x, y)] = context.close_positions.get((x, y), 0) + 1
        after = self._last_handled_state
        logger.info(
            "Closed popup at (%d, %d) conf=%.3f state=%s%s%s",
            x,
            y,
            target.confidence,
            self.state.name,
            "" if clicked else " (tap failed)",
            "" if after is None else f" after={after.name}",
        )
        settle = self._config.close_button.settle_delay
        self._sleep(settle)
        return clicked

    def _apply_watchdog(self, current_state: State) -> None:
        if self._config.strategy.enabled:
            # The outcome check in step() preserves the endpoint and an unfinished camera sweep.
            return
        if current_state == State.CONFIRM_RESTAURANT:
            self._watchdog.reset()  # these observations have their own longer deadlines
            return
        verdict = self._watchdog.tick(current_state)
        if verdict is WatchdogVerdict.OK:
            return
        logger.warning("Resetting search flow (%s)", self._watchdog.last_reset_reason)
        self.context.reset_search_cycle()
        self.context.invalidate_viewport()
        self.state = State.FIND_RED_ICONS
        self.context.state_attempt = 1
