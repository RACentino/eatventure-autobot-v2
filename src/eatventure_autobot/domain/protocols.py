from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from eatventure_autobot.domain.types import (
    BoundingBox,
    HsvGate,
    MatchCandidate,
    MatchResult,
    Point,
    TemplateExplanation,
    WindowBounds,
    Zone,
)


class ScreenCapture(Protocol):
    def mirror_windows(self) -> list[tuple[int, bool]]: ...

    def bind_mirror(self, process_id: int) -> None: ...

    def ensure_window(self, resize: bool = False) -> None: ...

    def get_window_rect(self) -> WindowBounds: ...

    def is_window_active(self) -> bool: ...

    def describe_environment(self) -> str: ...

    def environment_ready(self) -> bool: ...

    def raise_window(self) -> bool: ...

    def capture(self, max_y: int | None = None) -> np.ndarray: ...

    def close(self) -> None: ...


class InputController(Protocol):
    def is_target_foreground(self) -> bool: ...

    def get_cursor_position(self) -> Point: ...

    def is_in_forbidden_zone(self, x: int, y: int, relative: bool = True) -> bool: ...

    def set_event_forbidden_zone(self, zone: Zone) -> None: ...

    def click(
        self,
        x: int,
        y: int,
        relative: bool = True,
        delay: float | None = None,
        check_forbidden: bool = True,
    ) -> bool: ...

    def precise_click(self, x: int, y: int, relative: bool = True) -> bool: ...

    def spam_click_at(
        self,
        x: int,
        y: int,
        duration: float,
        click_delay: float,
        relative: bool = True,
        down_duration: float | None = None,
        up_duration: float | None = None,
        check_forbidden: bool = True,
        *,
        stop_when: Callable[[], bool] | None = None,
    ) -> bool: ...

    def drag(
        self,
        from_x: int,
        from_y: int,
        to_x: int,
        to_y: int,
        duration: float | None = None,
        relative: bool = True,
    ) -> bool: ...

    def hold_at(
        self,
        x: int,
        y: int,
        duration: float,
        check_interval: float,
        interrupt_check: Callable[[], bool],
        relative: bool = True,
    ) -> bool: ...

    def release_left_button(self) -> bool: ...


class TemplateMatcher(Protocol):
    def load_template(self, template_path: Path) -> tuple[int, int] | None:
        """Return (width, height) when the backend can report the loaded template size."""
        ...

    def register_visible_crop(self, template_name: str) -> tuple[str, Point, tuple[int, int]]:
        """Register the loaded template cut to its visible pixels; return the new template's
        name, the cut's top-left inside the original, and the cut's (width, height)."""
        ...

    def find_template(
        self,
        frame: np.ndarray,
        template_name: str,
        threshold: float,
        hsv_gate: HsvGate | None = None,
        search_region: BoundingBox | None = None,
        *, reject_by_red: bool = False,
    ) -> MatchResult: ...

    def explain_template(
        self, frame: np.ndarray, template_name: str, hsv_gate: HsvGate | None = None
    ) -> TemplateExplanation | None: ...

    def find_template_candidates(
        self,
        frame: np.ndarray,
        template_name: str,
        threshold: float,
        min_distance: int = 15,
        hsv_gate: HsvGate | None = None,
        *,
        search_region: BoundingBox | None = None,
    ) -> list[MatchCandidate]: ...

    def find_candidates_across_templates(
        self,
        frame: np.ndarray,
        template_names: tuple[str, ...],
        threshold: float,
        min_distance: int,
        hsv_gate: HsvGate | None,
        *,
        search_region: BoundingBox | None = None,
        reject_empty_hsv: bool = False,
    ) -> list[MatchCandidate]: ...

    def suppress_overlaps(
        self, candidates: list[MatchCandidate], iou_threshold: float
    ) -> list[MatchCandidate]: ...


class Notifier(Protocol):
    def notify_bot_started(self) -> None: ...

    def notify_bot_stopped(self) -> None: ...

    def notify_new_level(self, level_number: int, time_spent: float) -> None: ...

    def notify_bot_self_stopped(self, reason: str, minutes: float) -> None: ...

    def close(self) -> None: ...
