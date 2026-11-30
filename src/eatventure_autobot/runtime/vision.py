"""Semantic reads of the game screen: turns the raw capture + template matcher into questions the
state handlers actually ask ("is the new-level button up?", "where are the red icons?"). Keeps
threshold/HSV/region lookups out of the handlers, so a handler reads as flow, not calibration.
"""

import logging
import math
import time
from dataclasses import dataclass
from functools import cached_property, lru_cache, reduce
from itertools import groupby
from typing import Literal

import cv2
import numpy as np

from eatventure_autobot.detection.opencv_matcher import (
    OpenCvTemplateMatcher,
    filter_by_template_consensus,
    hsv_ranges_mask,
)
from eatventure_autobot.domain.config import BotConfig, StrategyConfig
from eatventure_autobot.domain.errors import CaptureError, DetectionError
from eatventure_autobot.domain.protocols import InputController, ScreenCapture, TemplateMatcher
from eatventure_autobot.domain.state import BoostLevel, StationPanel
from eatventure_autobot.domain.types import (
    BoundingBox,
    CrateLidCandidate,
    HsvGate,
    MatchCandidate,
    MatchResult,
    Point,
    TemplateExplanation,
    Zone,
)

logger = logging.getLogger(__name__)


NEW_LEVEL_TEMPLATE = "newLevel"
UNLOCK_TEMPLATE = "unlock"
UPGRADE_STATION_TEMPLATE = "upgradeStation"
_WORLD_SEARCH_TOP = 90
_BUILT_STATION_MIN_CONFIDENCE = 0.95
_VIEWPORT_MIN_RESPONSE = 0.25
_VIEWPORT_MAX_DRIFT = 1.0
_IDLE_WORLD_REGION = BoundingBox(56, _WORLD_SEARCH_TOP, 310, 640)
_IDLE_STATION_CLEARANCE_PX = 60
_IDLE_COLOR_BIN_SIZE = 16
_IDLE_COLOR_BIN_TOLERANCE = 1
_IDLE_SECONDARY_MIN_FRACTION = 0.5
_IDLE_PALETTE_MERGE_DISTANCE = 2
_IDLE_MEDIAN_KERNEL = 5
_IDLE_MIN_CLEAR_RADIUS_PX = 30
_POSITIONAL_FOOTPRINT_MIN_SIZE = (30, 20)
_POSITIONAL_FOOTPRINT_MAX_SIZE = (68, 64)
_POSITIONAL_FOOTPRINT_EDGE_WIDTH = 5
_POSITIONAL_FOOTPRINT_INSET = 6
_POSITIONAL_FOOTPRINT_MIN_EDGE_FRACTION = 0.05
_POSITIONAL_FOOTPRINT_MAX_INTERIOR_FRACTION = 0.06
_POSITIONAL_FOOTPRINT_MAX_INTERIOR_DEVIATION = 10
_POSITIONAL_FOOTPRINT_BORDER_EXPANSION = 4
_POSITIONAL_FOOTPRINT_MIN_DASHED_SIDES = 3
_POSITIONAL_ARROW_SIZE = (18, 30)
_POSITIONAL_ARROW_MIN_ROUNDNESS = 0.8
_ARROW_GLYPH_WHITE_HSV = ((0, 0, 230), (179, 45, 255))
_POSITIONAL_GLYPH_WIDTH = (6, 12)
_POSITIONAL_GLYPH_HEIGHT = (8, 14)
_POSITIONAL_GLYPH_MIN_AREA = 18
_POSITIONAL_GLYPH_CENTER_TOLERANCE = 3
_POSITIONAL_GLYPH_MIN_STEM_FRACTION = 0.7
_POSITIONAL_GLYPH_MAX_WING_FRACTION = 0.2
_POSITIONAL_PARTIAL_ROW_TOLERANCE = 4
_POSITIONAL_PARTIAL_RED_FRACTION = (0.1, 0.65)
_POSITIONAL_PARTIAL_INTERIOR_SCALE = 0.8
# RedIcon5 crops the right half of a badge. Its glyph is 3 px left of the template center.
_BADGE_TEMPLATE = "RedIcon5"
_BADGE_SCREENING_MARGIN = 0.03
_LOCAL_BADGE_MARGIN = 0.065
_PROFILE_BADGE_MARGIN = 0.11
_PROFILE_BADGE_REGION = BoundingBox(39, 98, 50, 111)


@lru_cache(maxsize=4)
def _camera_window(width: int, height: int, pad_vertical: bool) -> np.ndarray:
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    # Padding prevents wraparound when a drag exceeds half the view.
    return np.pad(window, ((0, height), (0, 0))) if pad_vertical else window


def _station_outline(frame: np.ndarray) -> np.ndarray:
    darkest = reduce(cv2.min, cv2.split(frame))
    return np.asarray(cv2.adaptiveThreshold(darkest, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -6))


def _dashed_footprint_border(outline: np.ndarray) -> bool:
    edge = _POSITIONAL_FOOTPRINT_EDGE_WIDTH
    profiles = (outline[:edge].any(axis=0), outline[-edge:].any(axis=0),
                outline[:, :edge].any(axis=1), outline[:, -edge:].any(axis=1))
    dashed_sides = 0
    for profile in profiles:
        joined = cv2.morphologyEx(np.asarray(profile, dtype=np.uint8)[None, :], cv2.MORPH_CLOSE,
                                 np.ones((1, 2), dtype=np.uint8))
        if np.count_nonzero(np.diff(joined.ravel().astype(np.int8), prepend=0) > 0) >= 2:
            dashed_sides += 1
    return dashed_sides >= _POSITIONAL_FOOTPRINT_MIN_DASHED_SIDES


def _up_arrow_glyph(white: np.ndarray, *, require_head: bool = False) -> bool:
    height, width = white.shape
    _count, _labels, components, _centers = cv2.connectedComponentsWithStats(white)
    for left, top, glyph_width, glyph_height, area in components[1:]:
        if not (_POSITIONAL_GLYPH_WIDTH[0] <= glyph_width <= _POSITIONAL_GLYPH_WIDTH[1]
                and _POSITIONAL_GLYPH_HEIGHT[0] <= glyph_height <= _POSITIONAL_GLYPH_HEIGHT[1]
                and area >= _POSITIONAL_GLYPH_MIN_AREA):
            continue
        if max(abs(left + glyph_width / 2 - width / 2),
               abs(top + glyph_height / 2 - height / 2)) > _POSITIONAL_GLYPH_CENTER_TOLERANCE:
            continue
        glyph = white[top:top + glyph_height, left:left + glyph_width] != 0
        if require_head and glyph[:(glyph_height + 1) // 2].sum(axis=1).max() < glyph_width * 0.75:
            continue  # A worker's Z has a narrow top stroke and widens at the bottom.
        lower = glyph[glyph_height // 2:]
        if float(lower[:, glyph_width // 2].mean()) < _POSITIONAL_GLYPH_MIN_STEM_FRACTION:
            continue
        edge_width = max(1, glyph_width // 4)
        wings = np.concatenate((lower[:, :edge_width], lower[:, -edge_width:]), axis=1)
        if float(wings.mean()) <= _POSITIONAL_GLYPH_MAX_WING_FRACTION:
            return True
    return False


def _exclamation_glyph(white: np.ndarray) -> bool:
    components = cv2.connectedComponentsWithStats(white)[2][1:]
    for left, top, width, height, area in components:
        if not (1 <= width <= 5 and 4 <= height <= 10 and area >= 4
                and abs(left + width / 2 - 9) < 3 and abs(top + height / 2 - 7) < 3):
            continue
        if any(1 <= dw <= 5 and 1 <= dh <= 4 and size >= 2
               and 1 <= dt - (top + height) <= 3
               and abs(dl + dw / 2 - left - width / 2) <= 2
               for dl, dt, dw, dh, size in components):
            return True
    return False


def _worker_sleep_glyph(frame: np.ndarray, center: Point) -> bool:
    """A worker's Z has two bars joined by a leftward diagonal instead of an arrow stem."""
    x, y = center
    patch = frame[max(0, y - 11):y + 12, max(0, x - 11):x + 12]
    light = cv2.inRange(patch, (165, 165, 165), (255, 255, 255))
    _, labels, components, _ = cv2.connectedComponentsWithStats(light)
    for index, (left, top, width, height, _) in enumerate(components[1:], start=1):
        if not (5 <= width <= 11 and 6 <= height <= 12
                and abs(left + width / 2 - 11) <= 5 and abs(top + height / 2 - 11) <= 5):
            continue
        glyph = labels[top:top + height, left:left + width] == index
        rows = glyph.sum(axis=1)
        upper = int(rows[:height // 2].argmax())
        lower = height // 2 + int(rows[height // 2:].argmax())
        if (lower - upper >= 4 and min(rows[upper], rows[lower]) >= 0.65 * width
                and np.flatnonzero(glyph[upper + 1]).mean()
                - np.flatnonzero(glyph[lower - 1]).mean() >= 0.4 * width):
            return True
    return False


def _localized_arrow_contours(red: np.ndarray, hsv: np.ndarray) -> list[np.ndarray]:
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result: list[np.ndarray] = list(contours)
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        perimeter = cv2.arcLength(contour, True)
        if (max(width, height) <= _POSITIONAL_ARROW_SIZE[1] and perimeter > 0
                and 4 * math.pi * cv2.contourArea(contour) / perimeter ** 2
                >= _POSITIONAL_ARROW_MIN_ROUNDNESS):
            continue
        if width < _POSITIONAL_GLYPH_WIDTH[0] or height < _POSITIONAL_GLYPH_HEIGHT[0]:
            continue
        white = cv2.inRange(hsv[top:top + height, left:left + width], *_ARROW_GLYPH_WHITE_HSV)
        _count, _labels, components, _centers = cv2.connectedComponentsWithStats(white)
        for glyph_left, glyph_top, glyph_width, glyph_height, area in components[1:]:
            if not (_POSITIONAL_GLYPH_WIDTH[0] <= glyph_width <= _POSITIONAL_GLYPH_WIDTH[1]
                    and _POSITIONAL_GLYPH_HEIGHT[0] <= glyph_height <= _POSITIONAL_GLYPH_HEIGHT[1]
                    and area >= _POSITIONAL_GLYPH_MIN_AREA):
                continue
            center_x = left + glyph_left + glyph_width // 2
            center_y = top + glyph_top + glyph_height // 2
            radius = min(_POSITIONAL_ARROW_SIZE[1] // 2, max(glyph_width, glyph_height) + 1)
            start_x, start_y = max(0, center_x - radius), max(0, center_y - radius)
            patch = red[start_y:center_y + radius, start_x:center_x + radius]
            local, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            result.extend(part + np.array((start_x, start_y), dtype=np.int32) for part in local)
    return result


def _partial_arrow_targets(
    red: np.ndarray, row_tops: tuple[int, ...], offset: Point,
) -> list[MatchCandidate]:
    """Recover an obscured arrow only beside an observed dashed station row."""
    targets: list[MatchCandidate] = []
    minimum_radius, maximum_radius = (size // 2 for size in _POSITIONAL_ARROW_SIZE)
    for row_top in row_tops:
        expected = row_top - offset[1]
        top = max(_WORLD_SEARCH_TOP, expected - maximum_radius - 1)
        bottom = min(red.shape[0], expected + maximum_radius + 1)
        region = cv2.GaussianBlur(red[top:bottom], (3, 3), 0)
        circles = cv2.HoughCircles(region, cv2.HOUGH_GRADIENT, 1, _POSITIONAL_ARROW_SIZE[0],
                                   param1=50, param2=10, minRadius=minimum_radius,
                                   maxRadius=maximum_radius)
        if circles is None:
            continue
        for circle_x, circle_y, radius in circles[0]:
            circle_y += top
            if abs(float(circle_y) - expected) > _POSITIONAL_PARTIAL_ROW_TOLERANCE:
                continue
            left, upper = max(0, int(circle_x - radius)), max(0, int(circle_y - radius))
            right = min(red.shape[1], int(circle_x + radius) + 1)
            lower = min(red.shape[0], int(circle_y + radius) + 1)
            vertical, horizontal = np.ogrid[upper:lower, left:right]
            interior = ((horizontal - circle_x) ** 2 + (vertical - circle_y) ** 2
                        <= (radius * _POSITIONAL_PARTIAL_INTERIOR_SCALE) ** 2)
            if not np.any(interior):
                continue
            fraction = float((red[upper:lower, left:right][interior] != 0).mean())
            if not _POSITIONAL_PARTIAL_RED_FRACTION[0] <= fraction <= (
                _POSITIONAL_PARTIAL_RED_FRACTION[1]
            ):
                continue
            target = _shifted(MatchCandidate("stationPosition", 0.0,
                (round(float(circle_x)), round(float(circle_y))),
                BoundingBox(left, upper, right, lower)), *offset)
            if 0 <= target.center[0] < red.shape[1]:
                targets.append(target)
    return targets


def _badge_face_centers(hsv: np.ndarray) -> list[Point]:
    # A narrower red face separates arrows from touching price text and scenery.
    red = cv2.bitwise_or(cv2.inRange(hsv, (0, 100, 165), (6, 220, 255)),
                         cv2.inRange(hsv, (171, 100, 165), (179, 220, 255)))
    stats = cv2.connectedComponentsWithStats(red)[2][1:]
    sizes = ((stats[:, 2] >= 14) & (stats[:, 2] <= 30) & (stats[:, 3] >= 12)
             & (stats[:, 3] <= 30) & (stats[:, 4] >= 100))
    return [(int(x + width // 2), int(y + height // 2)) for x, y, width, height, _ in stats[sizes]]


def _shifted(candidate: MatchCandidate, dx: int, dy: int) -> MatchCandidate:
    """A candidate found inside a cropped area, expressed in full-frame coordinates."""
    box = candidate.bounding_box
    return MatchCandidate(
        candidate.template_name,
        candidate.confidence,
        (candidate.center[0] + dx, candidate.center[1] + dy),
        BoundingBox(box.x_min + dx, box.y_min + dy, box.x_max + dx, box.y_max + dy),
    )


@dataclass(frozen=True, slots=True)
class StationPanelRead:
    """Classification and controls seen together, in coordinates of the supplied frame."""

    state: StationPanel
    bounds: BoundingBox | None
    upgrade: MatchCandidate | None = None
    unlock: MatchCandidate | None = None


class GameVision:
    def __init__(
        self,
        capture: ScreenCapture,
        matcher: TemplateMatcher,
        config: BotConfig,
        fast_red_icon_mode: bool | None = None,
    ) -> None:
        self._capture = capture
        self._matcher = matcher
        self._config = config
        self.fast_red_icon_mode = (
            config.red_icon.fast_mode_enabled if fast_red_icon_mode is None else fast_red_icon_mode
        )
        self._loaded: set[str] = set()
        self._last_relocate_at = 0.0
        self._panel_template_sizes: dict[str, tuple[int, int]] = {}
        self._panel_cache: tuple[
            np.ndarray, tuple[tuple[int, ...], BoundingBox | None, StrategyConfig, bool],
            BoundingBox | None,
        ] | None = None

    # --- template lifecycle -------------------------------------------------------------

    def load_templates(self) -> list[str]:
        """Try configured assets and report load failures. Startup checks required templates."""
        self._panel_cache = None
        self._panel_template_sizes.clear()
        baseline = self._required_template_names()
        strategy = self._config.strategy
        panel_templates = (strategy.panel_template, strategy.unlock_panel_template)
        strategy_templates = (
            *strategy.max_templates, strategy.locked_template, *panel_templates,
            *strategy.marker_templates,
            strategy.restaurant_template, strategy.city_template, strategy.city_continue_template,
            *strategy.boost_templates,
        )
        failed: list[str] = []
        for name in dict.fromkeys((*baseline, *strategy_templates)):
            path = self._config.paths.assets_dir / f"{name}.png"
            if name not in baseline and not path.exists():
                continue
            try:
                size = self._matcher.load_template(path)
                self._loaded.add(name)
                if size is not None and name in (*panel_templates, *strategy.max_templates):
                    self._panel_template_sizes[name] = size
            except DetectionError as exc:
                logger.error("Template '%s' could not be loaded: %s", name, exc)
                failed.append(name)
        return failed

    def _required_template_names(self) -> tuple[str, ...]:
        red_icon_names = set(self._config.red_icon.fast_template_names) | set(
            self._config.red_icon.normal_template_names
        )
        return (
            NEW_LEVEL_TEMPLATE,
            UNLOCK_TEMPLATE,
            UPGRADE_STATION_TEMPLATE,
            *sorted(red_icon_names),
            *self._config.box.template_names,
            *self._config.close_button.template_names,
        )

    def validate_required_templates(self) -> list[str]:
        """v1's start gate, which v2 dropped: refuse to run with assets missing rather than
        silently degrading into a bot that can never see the thing it is waiting for."""
        strategy = self._config.strategy
        required = [NEW_LEVEL_TEMPLATE, UNLOCK_TEMPLATE, UPGRADE_STATION_TEMPLATE,
                    strategy.restaurant_template, strategy.city_template,
                    strategy.city_continue_template]
        active_red_icons = self._active_red_icon_template_names()
        missing = [name for name in required if name not in self._loaded]
        if not any(name in self._loaded for name in active_red_icons):
            missing.append("RedIcon*")
        if self._config.strategy.enabled:
            missing.extend(name for name in (*strategy.max_templates, strategy.locked_template,
                strategy.panel_template, strategy.unlock_panel_template, *strategy.marker_templates,
                strategy.restaurant_template)
                if name not in self._loaded)
        return missing

    def _active_red_icon_template_names(self) -> tuple[str, ...]:
        names = (
            self._config.red_icon.fast_template_names
            if self.fast_red_icon_mode
            else self._config.red_icon.normal_template_names
        )
        return tuple(name for name in names if name in self._loaded)

    def toggle_red_icon_mode(self) -> str:
        self.fast_red_icon_mode = not self.fast_red_icon_mode
        return "Fast" if self.fast_red_icon_mode else "Normal"

    # --- captures ------------------------------------------------------------------------

    def capture(self, max_y: int | None = None) -> np.ndarray:
        return self._capture.capture(max_y=max_y)

    def mirror_windows(self) -> list[tuple[int, bool]]:
        return self._capture.mirror_windows()

    def bind_mirror(self, process_id: int) -> None:
        self._capture.bind_mirror(process_id)
        self._last_relocate_at = 0.0

    def ensure_target_ready(self, *, force: bool = False) -> None:
        """Confirms the target window is ready to capture from. The expensive relocate/resize
        query (a full window enumeration) only actually needs to run when the window might have
        moved or changed size, not on every single call — ensure_window(resize=False) still runs
        a cheap liveness check every time and only skips the expensive path."""
        now = time.monotonic()
        interval = self._config.flow_timing.window_relocate_interval
        should_relocate = force or now - self._last_relocate_at >= interval
        self._capture.ensure_window(resize=should_relocate)
        if should_relocate:
            self._last_relocate_at = now

    def describe_environment(self) -> str:
        """Facts about the window for a self-stop log line. Diagnostics only: never raises."""
        try:
            return self._capture.describe_environment()
        except Exception as exc:
            return f"unavailable ({type(exc).__name__})"

    def environment_ready(self) -> bool:
        """Readiness failures are recoverable; programming errors reach the runtime error latch."""
        try:
            return self._capture.environment_ready()
        except CaptureError:
            return False

    def raise_target(self) -> bool:
        """Bring the game window forward, allowing unexpected failures to stop recovery."""
        try:
            return self._capture.raise_window()
        except CaptureError:
            return False

    def cursor_position_in_window(self, input_controller: InputController) -> Point | None:
        """Window-relative cursor readout for the 'X' debug hotkey."""
        try:
            screen_x, screen_y = input_controller.get_cursor_position()
            bounds = self._capture.get_window_rect()
        except Exception:
            return None
        return screen_x - bounds.left, screen_y - bounds.top

    def close(self) -> None:
        self._capture.close()

    # --- single-template reads -----------------------------------------------------------

    def find_new_level_button(self, frame: np.ndarray) -> MatchResult:
        if (NEW_LEVEL_TEMPLATE in self._loaded and isinstance(self._matcher, OpenCvTemplateMatcher)
                and not self._matcher.could_match_large_button(
                    frame, NEW_LEVEL_TEMPLATE, self._config.thresholds.new_level)):
            return MatchResult(found=False, best=None)
        return self._labeled_button(frame, NEW_LEVEL_TEMPLATE, self._config.thresholds.new_level)

    def _labeled_button(self, frame: np.ndarray, name: str, threshold: float) -> MatchResult:
        result = self._find_one(frame, name, threshold)
        if (result.best is not None and isinstance(self._matcher, OpenCvTemplateMatcher)
                and not self._matcher.button_label_matches(frame, name, result.best.center)):
            return MatchResult(found=False, best=None)
        return result

    def find_unlock_button(
        self, frame: np.ndarray, search_region: BoundingBox | None = None,
    ) -> MatchResult:
        return self._find_one(frame, UNLOCK_TEMPLATE, self._config.thresholds.unlock,
                              search_region=search_region)

    def raw_unlock_match(self, frame: np.ndarray) -> MatchCandidate | None:
        return self._find_one(frame, UNLOCK_TEMPLATE, 0.0).best

    @cached_property
    def _cash_coin(self) -> np.ndarray | None:
        price_button = cv2.imread(str(self._config.paths.assets_dir / "unlock.png"))
        if price_button is None or price_button.shape[:2] != (80, 140):
            return None
        return price_button[39:55, 33:49].copy()

    def cash_coin_visible(self, frame: np.ndarray, panel: BoundingBox) -> bool:
        coin = self._cash_coin
        if coin is None:
            return False
        x, y = panel.x_min, panel.y_min
        price = frame[y + 30:y + 73, x + 8:x + 94]
        if price.shape[:2] != (43, 86):
            return False
        # Recorded enabled cards score 0.011–0.016. The same cards without gold exceed 0.32.
        return float(cv2.matchTemplate(price, coin, cv2.TM_SQDIFF_NORMED).min()) <= 0.04

    def find_upgrade_station(
        self, frame: np.ndarray, threshold: float | None = None,
        search_region: BoundingBox | None = None,
    ) -> MatchResult:
        if self._config.strategy.enabled:
            # The Unlock button also matches the Level price artwork, including while depressed.
            # Only a Level header authorizes a station hold on these pixels.
            panel = self.station_panel_bounds(frame, near=search_region, level_only=True)
            if panel is None:
                return MatchResult(found=False, best=None)
            if search_region is None:
                search_region = panel
            else:
                left = max(panel.x_min, search_region.x_min)
                top = max(panel.y_min, search_region.y_min)
                right = min(panel.x_max, search_region.x_max)
                bottom = min(panel.y_max, search_region.y_max)
                if left >= right or top >= bottom:
                    return MatchResult(found=False, best=None)
                search_region = BoundingBox(left, top, right, bottom)
        return self._find_one(
            frame,
            UPGRADE_STATION_TEMPLATE,
            self._config.thresholds.upgrade_station if threshold is None else threshold,
            hsv_gated=True,
            search_region=search_region,
        )

    def find_upgrade_station_candidates(
        self, frame: np.ndarray, threshold: float, *, panel: BoundingBox | None = None,
    ) -> list[MatchCandidate]:
        """Multi-candidate scan so a handler can skip a forbidden-zone best match in favor of
        the next one — matches v1's _find_upgrade_station_match, which iterates every detected
        candidate rather than only ever seeing a single best. Only one template exists for this
        target, so there is no cross-template consensus to require (min_matches=1)."""
        if UPGRADE_STATION_TEMPLATE not in self._loaded:
            return []
        station = self._config.upgrade_station
        if self._config.strategy.enabled and panel is None:
            panel = self.station_panel_bounds(frame)
            if panel is None:
                return []
        return self._matcher.suppress_overlaps(
            self._matcher.find_template_candidates(
                frame, UPGRADE_STATION_TEMPLATE, threshold,
                station.candidate_min_distance, station.hsv, search_region=panel,
            ), station.candidate_nms_iou_threshold,
        )

    def _find_one(
        self, frame: np.ndarray, template_name: str, threshold: float, hsv_gated: bool = False,
        search_region: BoundingBox | None = None,
    ) -> MatchResult:
        if template_name not in self._loaded:
            return MatchResult(found=False, best=None)
        gate = self._config.upgrade_station.hsv if hsv_gated else None
        if search_region is not None:
            return self._matcher.find_template(
                frame, template_name, threshold, hsv_gate=gate, search_region=search_region
            )
        return self._matcher.find_template(frame, template_name, threshold, hsv_gate=gate)

    # --- multi-template reads ------------------------------------------------------------

    def _panel_pixels(
        self, frame: np.ndarray, centers: BoundingBox | None, names: tuple[str, ...],
    ) -> tuple[np.ndarray, int, int]:
        if centers is None or not names or any(n not in self._panel_template_sizes for n in names):
            return frame, 0, 0
        # Candidate centers need their whole template and a 1px halo for the 3x3 blur.
        x_margin = (max(self._panel_template_sizes[n][0] for n in names) + 1) // 2 + 1
        y_margin = (max(self._panel_template_sizes[n][1] for n in names) + 1) // 2 + 1
        left = max(0, centers.x_min - x_margin)
        right = min(frame.shape[1], centers.x_max + x_margin)
        top = max(0, centers.y_min - y_margin)
        bottom = min(frame.shape[0], centers.y_max + y_margin)
        if right <= left or bottom <= top:
            return frame, 0, 0
        return frame[top:bottom, left:right], left, top

    def station_panel_bounds(
        self, frame: np.ndarray, *, near: BoundingBox | None = None,
        level_only: bool = False,
    ) -> BoundingBox | None:
        config = self._config.strategy
        names = ((config.panel_template,) if level_only else
                 (config.panel_template, config.unlock_panel_template))
        # A panel containing the held point can have its center offset from that point.
        centers = None if near is None else BoundingBox(
            near.x_min - 75, near.y_min - 85, near.x_max + 75, near.y_max + 85,
        )
        pixels, crop_x, crop_y = self._panel_pixels(frame, centers, names)
        cache_key = (frame.shape, near, config, level_only)
        cached = self._panel_cache
        if (cached is not None and cached[1] == cache_key
                and cached[0].dtype == pixels.dtype and np.array_equal(cached[0], pixels)):
            return cached[2]
        # Keep only one exact observation; a copy also detects reused capture buffers changing.
        observed = pixels.copy()
        height, width = frame.shape[:2]
        blurred = cv2.GaussianBlur(pixels, (3, 3), 0)
        find_panels = getattr(self._matcher, "find_panel_bounds", None)
        if find_panels is not None:
            search = (BoundingBox(0, 0, width, height) if centers is None else BoundingBox(
                centers.x_min - crop_x, centers.y_min - crop_y,
                centers.x_max - crop_x, centers.y_max - crop_y,
            ))
            loaded = tuple(name for name in names if name in self._loaded)
            local: BoundingBox | None = find_panels(blurred, loaded, config.panel_threshold,
                                                    search, width)
            bounds = None if local is None else BoundingBox(
                local.x_min + crop_x, local.y_min + crop_y,
                local.x_max + crop_x, local.y_max + crop_y,
            )
            self._panel_cache = (observed, cache_key, bounds)
            return bounds
        # Backends implementing only the basic matcher protocol use separate edge searches.
        # A visible masked header can fit while its transparent template border overhangs.
        for padding in (0, width):
            image = (blurred if not padding else cv2.copyMakeBorder(
                blurred, padding, padding, padding, padding, cv2.BORDER_CONSTANT
            ))
            origin_x, origin_y = crop_x - padding, crop_y - padding
            region = (None if not padding else BoundingBox(
                padding, padding, padding + width, padding + height
            ))
            if centers is not None:
                region = BoundingBox(
                    centers.x_min - origin_x, centers.y_min - origin_y,
                    centers.x_max - origin_x, centers.y_max - origin_y,
                )
            for name in names:
                panel = self._find_one(image, name, config.panel_threshold, search_region=region)
                if panel.best is not None:
                    box = panel.best.bounding_box
                    left, top = max(0, box.x_min + origin_x), max(0, box.y_min + origin_y)
                    right = min(width, box.x_max + origin_x)
                    bottom = min(height, box.y_max + origin_y)
                    if left < right and top < bottom:
                        bounds = BoundingBox(left, top, right, bottom)
                        self._panel_cache = (observed, cache_key, bounds)
                        return bounds
        self._panel_cache = (observed, cache_key, None)
        return None

    def station_panel(
        self, frame: np.ndarray, *, held_position: Point | None = None,
    ) -> StationPanel:
        return self.read_station_panel(frame, held_position=held_position).state

    def read_station_panel(
        self, frame: np.ndarray, *, held_position: Point | None = None, prefer_unlock: bool = False,
    ) -> StationPanelRead:
        config = self._config.strategy
        tolerance = self._config.upgrade_station.disappear_position_tolerance_px
        near = (None if held_position is None else BoundingBox(
            held_position[0] - tolerance, held_position[1] - tolerance,
            held_position[0] + tolerance + 1, held_position[1] + tolerance + 1,
        ))
        region = (self.station_panel_bounds(frame) if near is None
                  else self.station_panel_bounds(frame, near=near))
        if region is None:
            return StationPanelRead(StationPanel.UNKNOWN, None)
        pixels, x, y = self._panel_pixels(frame, region, config.max_templates)
        centers = BoundingBox(region.x_min - x, region.y_min - y,
                              region.x_max - x, region.y_max - y)
        panel_white = int(frame[region.y_min:region.y_max, region.x_min:region.x_max].max())
        white_cutoff = round(config.max_text_min_value * panel_white / 255)
        max_frame = cv2.threshold(pixels, white_cutoff, 255, cv2.THRESH_BINARY)[1]
        max_frame = cv2.GaussianBlur(max_frame, (3, 3), 0)
        if any(self._find_one(max_frame, name, config.max_threshold,
                             search_region=centers).found for name in config.max_templates):
            return StationPanelRead(StationPanel.MAX, region)
        if prefer_unlock:
            # Both blue price buttons match Unlock. A Level header can retain its full height
            # at a side edge. Clipping cannot make the shorter Unlock template that tall.
            level_size = self._panel_template_sizes.get(config.panel_template)
            unlock_size = self._panel_template_sizes.get(config.unlock_panel_template)
            level_header = (
                level_size is not None and unlock_size is not None
                and 0 < region.x_max - region.x_min <= level_size[0]
                and region.y_max - region.y_min == level_size[1] > unlock_size[1]
                and region.y_min > 0 and region.y_max < frame.shape[0]
            )
            if not level_header:
                unlock = self.find_unlock_button(frame, search_region=region)
                if unlock.found:
                    return StationPanelRead(StationPanel.AFFORDABLE, region, unlock=unlock.best)
        upgrade = self._find_one(frame, UPGRADE_STATION_TEMPLATE,
                                 self._config.thresholds.upgrade_station, hsv_gated=True,
                                 search_region=region)
        if upgrade.found:
            return StationPanelRead(StationPanel.AFFORDABLE, region, upgrade=upgrade.best)
        if not prefer_unlock:
            unlock = self.find_unlock_button(frame, search_region=region)
            if unlock.found:
                return StationPanelRead(StationPanel.AFFORDABLE, region, unlock=unlock.best)
        if config.locked_template not in self._loaded:
            return StationPanelRead(StationPanel.UNKNOWN, region)
        locked = self._matcher.find_template_candidates(
            frame, config.locked_template, config.locked_threshold, 3, None, search_region=region,
        )
        for candidate in locked:
            box = candidate.bounding_box
            if held_position is not None and (
                max(abs(candidate.center[0] - held_position[0]),
                    abs(candidate.center[1] - held_position[1])) > tolerance
                or not (box.x_min <= held_position[0] < box.x_max
                        and box.y_min <= held_position[1] < box.y_max)
            ):
                continue
            hsv = cv2.cvtColor(frame[box.y_min:box.y_max, box.x_min:box.x_max], cv2.COLOR_BGR2HSV)
            red = hsv_ranges_mask(hsv, config.locked_price_hsv.ranges)
            if cv2.countNonZero(red) / red.size >= config.locked_price_hsv.min_match_ratio:
                return StationPanelRead(StationPanel.LOCKED, region)
        return StationPanelRead(StationPanel.UNKNOWN, region)

    def viewport_still(self, before: np.ndarray, after: np.ndarray) -> bool | None:
        """Camera translation in world pixels; uncertain images cannot prove an edge."""
        motion = self._viewport_motion(before, after)
        return None if motion is None else motion[1] <= _VIEWPORT_MAX_DRIFT

    def viewport_translation(self, before: np.ndarray, after: np.ndarray) -> Point | None:
        """Track a station point only when the observed motion is close to a translation."""
        motion = self._viewport_motion(before, after, pad_vertical=True)
        if motion is None:
            return None
        (dx, dy), drift = motion
        if drift - math.hypot(dx, dy) > _VIEWPORT_MAX_DRIFT:
            return None
        return round(dx), round(dy)

    def _viewport_motion(
        self, before: np.ndarray, after: np.ndarray, *, pad_vertical: bool = False,
    ) -> tuple[tuple[float, float], float] | None:
        if before.shape != after.shape:
            return None
        margin = before.shape[1] // 6
        bottom = min(before.shape[0], self._config.capture_regions.max_search_y)
        regions = [frame[_WORLD_SEARCH_TOP:bottom, margin:-margin] for frame in (before, after)]
        if min(regions[0].shape[:2]) < 32:
            return None
        gray = [cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32) for region in regions]
        if any(float(image.std()) < 1.0 for image in gray):
            return None
        height, width = gray[0].shape
        window = _camera_window(width, height, pad_vertical)
        # Crowd effects obscure fine detail; retry weak matches with calibrated low-pass filtering.
        for sigma in (0, 5):
            images = [cv2.GaussianBlur(image, (0, 0), sigma) if sigma else image.copy()
                      for image in gray]
            if pad_vertical:
                images = [np.pad(image, ((0, height), (0, 0))) for image in images]
            shift, response = cv2.phaseCorrelate(images[0], images[1], window)
            if (math.isfinite(response) and response >= _VIEWPORT_MIN_RESPONSE
                    and all(math.isfinite(value) for value in shift)):
                return (shift[0], shift[1]), math.hypot(*shift)
        # Animated crowds can overwhelm correlation. Require distributed feature consensus
        # before trusting the fallback; a few matching sprites cannot prove a stationary view.
        images = [image.astype(np.uint8) for image in gray]
        for background_only in (False, True):
            stable: np.ndarray | None = None
            if background_only:
                images, stable = self._viewport_background(before, after)
            height, width = images[0].shape
            detector = cv2.ORB.create(nfeatures=500, fastThreshold=5 if background_only else 20,
                                     edgeThreshold=15 if background_only else 31)
            features = [detector.detectAndCompute(image, stable) for image in images]
            if any(descriptors is None for _points, descriptors in features):
                continue
            matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(features[0][1], features[1][1], k=2)
            good = [pair[0] for pair in matches
                    if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
            if len(good) < 10:
                continue
            source = np.asarray([features[0][0][match.queryIdx].pt for match in good],
                                dtype=np.float32)
            destination = np.asarray([features[1][0][match.trainIdx].pt for match in good],
                                     dtype=np.float32)
            transform, inliers = cv2.estimateAffinePartial2D(
                source, destination, method=cv2.RANSAC, ransacReprojThreshold=1.5,
            )
            if transform is None or inliers is None or not np.isfinite(transform).all():
                continue
            supported = inliers.ravel().astype(bool)
            if supported.sum() < 10 or supported.mean() < 0.5:
                continue
            if np.any(np.ptp(source[supported], axis=0) < (width / 2, height / 2)):
                continue
            corners = np.asarray([(0, 0), (width - 1, 0), (0, height - 1),
                                  (width - 1, height - 1)], dtype=np.float32)
            drift = corners @ transform[:, :2].T + transform[:, 2] - corners
            dx, dy = drift.mean(axis=0)
            return (float(dx), float(dy)), float(np.linalg.norm(drift, axis=1).max())
        return None

    def _viewport_background(
        self, before: np.ndarray, after: np.ndarray,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Retain stable world patches across the width, excluding configured HUD regions."""
        top = _WORLD_SEARCH_TOP
        bottom = min(before.shape[0], self._config.capture_regions.max_search_y)
        images = [cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2GRAY)
                  for frame in (before, after)]
        stable = (cv2.absdiff(*images) <= 3).astype(np.uint8) * 255
        height, width = stable.shape
        zones = self._config.forbidden_zones
        for zone in (*zones.numbered_zones, zones.click_zone, *zones.event_zone_options.values()):
            left, right = max(0, zone.x_min), min(width, zone.x_max + 1)
            start = max(0, zone.y_min - top)
            end = min(height, (zone.y_max + 1 if zone.y_max is not None else bottom) - top)
            stable[start:max(start, end), left:max(left, right)] = 0
        return images, cv2.erode(stable, np.ones((31, 31), dtype=np.uint8))

    def endpoint_station_targets(
        self, frame: np.ndarray,
    ) -> tuple[list[MatchCandidate], list[MatchCandidate]]:
        """Both endpoint detectors observe the same capture and contrast outline."""
        if self._world_bottom(frame) <= _WORLD_SEARCH_TOP:
            return [], []
        outline = _station_outline(frame)
        return self.station_targets(frame, outline=outline), self.positional_station_targets(
            frame, outline=outline,
        )

    def survey_station_rows(self, frame: np.ndarray) -> dict[MatchCandidate, int]:
        """Physical row for ordering; the candidate retains its independently calibrated tap."""
        rows: dict[MatchCandidate, tuple[int, int]] = {}
        self.visible_station_arrows(frame, _WORLD_SEARCH_TOP, y_ranges=rows)
        zones = self._config.forbidden_zones
        hud = zones.numbered_zones
        result = {arrow: row[0] for arrow, row in rows.items()
                  if not any(zone.contains(*arrow.center) for zone in hud)}
        outline = _station_outline(frame)
        markers = self.station_targets(frame, outline=outline, markers_only=True)
        footprints = self.positional_station_targets(frame, outline=outline, footprints_only=True)
        for target in (*footprints, *markers):
            if any(zone.contains(*target.center) for zone in hud):
                continue
            row_y = (target.center[1] if target.template_name.startswith("stationBuilt")
                     else target.bounding_box.y_min)
            if not any(abs(known.center[0] - target.center[0]) < 12 and abs(row - row_y) < 20
                       for known, row in result.items()):
                result[target] = row_y
        return result

    def unbuilt_station_targets(self, frame: np.ndarray) -> list[MatchCandidate]:
        """Dashed build slots from both detectors, excluding built stations and upgrade arrows."""
        outline = _station_outline(frame)
        return (self.positional_station_targets(frame, outline=outline, footprints_only=True)
                + self.station_targets(frame, outline=outline, footprints_only=True))

    def positional_station_targets(
        self, frame: np.ndarray, *, outline: np.ndarray | None = None,
        footprints_only: bool = False,
    ) -> list[MatchCandidate]:
        """Template-independent footprints and arrow shapes, ordered by world position."""
        bottom = self._world_bottom(frame)
        if bottom <= _WORLD_SEARCH_TOP:
            return []
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array((0, 0, 235)), np.array((179, 25, 255)))
        white[:_WORLD_SEARCH_TOP] = 0
        white[bottom:] = 0
        candidates: list[MatchCandidate] = []
        # Raw borders retain clipped building edges; contrast rejects bright floor-tile fill.
        if outline is None:
            outline = _station_outline(frame)
        for mask in (white, white & outline):
            connected = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
            connected = cv2.dilate(connected, np.ones((3, 3), dtype=np.uint8))
            contours, _ = cv2.findContours(connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                left, top, width, height = cv2.boundingRect(contour)
                for expansion in (0, _POSITIONAL_FOOTPRINT_BORDER_EXPANSION):
                    box = BoundingBox(left - expansion, top - expansion,
                                      left + width + expansion, top + height + expansion)
                    target = self._positional_footprint(frame, mask, box, bottom)
                    if target is not None:
                        candidates.append(target)
        if not footprints_only:
            row_tops = tuple(sorted({target.bounding_box.y_min for target in candidates}))
            candidates.extend(self._positional_arrows(hsv, bottom, row_tops))
        targets: list[MatchCandidate] = []
        tolerance = self._config.red_icon.fast_min_distance
        for target in candidates:
            if not any(math.dist(target.center, known.center) < tolerance
                       for known in targets):
                targets.append(target)
        return targets

    def _world_bottom(self, frame: np.ndarray) -> int:
        return int(min(frame.shape[0], self._config.red_icon_zones.new_level_zone.y_min,
                       self._config.red_icon_zones.upgrade_zone.y_min))

    def visible_station_arrows(
        self, frame: np.ndarray, min_y: int, *, columns: tuple[int, int] | None = None,
        y_ranges: dict[MatchCandidate, tuple[int, int]] | None = None,
    ) -> list[MatchCandidate]:
        """Locate arrow faces first, then score only the small regions around them."""
        bottom = self._world_bottom(frame)
        dx, dy = self._config.red_icon.offset
        if min_y >= bottom:
            return []
        left = 0
        if columns is not None:
            # Keep a whole arrow face and its click offset on either side of the search band.
            margin = _POSITIONAL_ARROW_SIZE[1] + abs(dx)
            left = max(0, columns[0] - margin)
            right = min(frame.shape[1], columns[1] + margin + 1)
            if left >= right:
                return []
            frame = frame[:, left:right]
        hsv = cv2.cvtColor(frame[:bottom], cv2.COLOR_BGR2HSV)
        centers = _badge_face_centers(hsv)
        # The shape reader also separates a badge joined to red lettering or furniture.
        centers.extend((t.center[0] - dx, t.center[1] - dy)
                       for t in self._positional_arrows(hsv, bottom))
        found: list[MatchCandidate] = []
        for x, y in centers:
            if y + dy < min_y - 6 or any(
                math.dist((left + x + dx, y + dy), t.center) <= 8 for t in found
            ):
                continue
            # An arrow has a pale glyph on its red face, even on a dimmed frame.
            center = hsv[max(0, y - 5):y + 6, max(0, x - 5):x + 6]
            if cv2.countNonZero(cv2.inRange(center, (0, 0, 160), (179, 100, 255))) < 4:
                continue
            target = self.station_arrow_near(frame, (x + dx, y + dy))
            if target is None or target.center[1] < min_y:
                continue
            if columns is not None:
                target = _shifted(target, left, 0)
                if not columns[0] <= target.center[0] <= columns[1]:
                    continue
            if not any(math.dist(target.center, known.center) <= 8 for known in found):
                found.append(target)
                if y_ranges is not None:
                    # Template-specific click centers can differ on a physically level row.
                    y_ranges[target] = (y + dy, y + dy)
        return found

    def station_arrow_near(self, frame: np.ndarray, point: Point) -> MatchCandidate | None:
        """Re-read a station click point with this mode's template votes and calibrated offset."""
        dx, dy = self._config.red_icon.offset
        x, y = point[0] - dx, point[1] - dy
        region = BoundingBox(x - 8, y - 8, x + 9, y + 9)
        names = self._active_red_icon_template_names()
        votes = 1 if self.fast_red_icon_mode else min(self._config.red_icon.min_matches, len(names))
        hits = self._local_badge_matches(frame, region, names, votes, self.fast_red_icon_mode)
        if not hits:
            return None
        icon = min(hits, key=lambda c: math.dist(c.center, (x, y)))
        cx, cy = icon.center
        if not (0 <= cx + dx < frame.shape[1]
                and _WORLD_SEARCH_TOP <= cy + dy < self._world_bottom(frame)):
            return None
        # RedIcon5's crop is centered three pixels right of the white glyph.
        gx = cx - 3 if icon.template_name == _BADGE_TEMPLATE else cx
        patch = frame[max(0, cy - 9):cy + 10, max(0, gx - 9):gx + 10]
        if patch.shape[:2] != (19, 19) or _worker_sleep_glyph(frame, (gx, cy)):
            return None
        white_floor = max(160, min(210, round(0.92 * float(patch.max()))))
        white = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV),
                            (0, 0, white_floor), (179, 75, 255))
        if _exclamation_glyph(white):
            return None
        return _shifted(icon, dx, dy)

    def _positional_arrows(
        self, hsv: np.ndarray, bottom: int, row_tops: tuple[int, ...] = (),
    ) -> list[MatchCandidate]:
        red = hsv_ranges_mask(hsv, self._config.red_icon.hsv.ranges)
        red[:_WORLD_SEARCH_TOP] = 0
        red[bottom:] = 0
        contours = _localized_arrow_contours(red, hsv)
        targets: list[MatchCandidate] = []
        for contour in contours:
            left, top, width, height = cv2.boundingRect(contour)
            if not (_POSITIONAL_ARROW_SIZE[0] <= width <= _POSITIONAL_ARROW_SIZE[1]
                    and _POSITIONAL_ARROW_SIZE[0] <= height <= _POSITIONAL_ARROW_SIZE[1]
                    and 0.75 < width / height < 1.25
                    and top > _WORLD_SEARCH_TOP and top + height < bottom):
                continue
            perimeter = cv2.arcLength(contour, True)
            if (perimeter == 0 or 4 * math.pi * cv2.contourArea(contour) / perimeter ** 2
                    < _POSITIONAL_ARROW_MIN_ROUNDNESS):
                continue
            white = cv2.inRange(hsv[top:top + height, left:left + width], *_ARROW_GLYPH_WHITE_HSV)
            if not _up_arrow_glyph(white):
                continue
            arrow = _shifted(MatchCandidate(
                "stationPosition", 0.0, (left + width // 2, top + height // 2),
                BoundingBox(left, top, left + width, top + height),
            ), *self._config.red_icon.offset)
            if (_WORLD_SEARCH_TOP <= arrow.center[1] < bottom
                    and 0 <= arrow.center[0] < hsv.shape[1]):
                targets.append(arrow)
        targets.extend(_partial_arrow_targets(red, row_tops, self._config.red_icon.offset))
        return targets

    def _positional_footprint(
        self, frame: np.ndarray, white: np.ndarray, box: BoundingBox, bottom: int,
    ) -> MatchCandidate | None:
        left, top = box.x_min, box.y_min
        width, height = box.x_max - left, box.y_max - top
        if not (_POSITIONAL_FOOTPRINT_MIN_SIZE[0] <= width <= _POSITIONAL_FOOTPRINT_MAX_SIZE[0]
                and _POSITIONAL_FOOTPRINT_MIN_SIZE[1] <= height
                <= _POSITIONAL_FOOTPRINT_MAX_SIZE[1]
                and 0.7 <= width / height <= 2.25
                and top > _WORLD_SEARCH_TOP and top + height < bottom
                and left > 0 and left + width < frame.shape[1]):
            return None
        edge = _POSITIONAL_FOOTPRINT_EDGE_WIDTH
        inset = _POSITIONAL_FOOTPRINT_INSET
        outline = white[top:top + height, left:left + width] != 0
        edges = (outline[:edge], outline[-edge:], outline[:, :edge], outline[:, -edge:])
        if (min(float(side.mean()) for side in edges) < _POSITIONAL_FOOTPRINT_MIN_EDGE_FRACTION
                or float(outline[inset:-inset, inset:-inset].mean())
                > _POSITIONAL_FOOTPRINT_MAX_INTERIOR_FRACTION
                or not _dashed_footprint_border(outline)):
            return None
        interior = frame[top + inset:top + height - inset, left + inset:left + width - inset]
        if float(interior.std(axis=(0, 1)).max()) > _POSITIONAL_FOOTPRINT_MAX_INTERIOR_DEVIATION:
            return None
        return MatchCandidate("stationPosition", 0.0, (left + width // 2, top + height // 2), box)

    def station_targets(
        self, frame: np.ndarray, *, outline: np.ndarray | None = None,
        footprints_only: bool = False, markers_only: bool = False,
    ) -> list[MatchCandidate]:
        """Station click points from footprints or the existing arrow-to-station offset."""
        config = self._config.strategy
        # The legacy scan cap excludes valid edge stations; the footer bounds the world.
        bottom = self._world_bottom(frame)
        if bottom <= _WORLD_SEARCH_TOP:
            return []
        markers = [name for name in config.marker_templates if name in self._loaded
                   and (not footprints_only or name.startswith("stationMarker"))]
        targets: list[MatchCandidate] = []
        if markers:
            # Translucent dashed borders keep their local contrast across floor colours.
            if outline is None:
                outline = _station_outline(frame)
            border = cv2.GaussianBlur(outline, (3, 3), 0)
            if not isinstance(self._matcher, OpenCvTemplateMatcher):
                border = cv2.cvtColor(border, cv2.COLOR_GRAY2BGR)
            for built, names in groupby(markers, key=lambda name: name.startswith("stationBuilt")):
                templates = tuple(names)
                screen_wide = "stationMarkerWide" in templates
                threshold = _BUILT_STATION_MIN_CONFIDENCE if built else config.marker_threshold
                found = self._matcher.find_candidates_across_templates(
                    frame if built else border, templates,
                    max(0.0, threshold - 0.11) if screen_wide else threshold, 15, None,
                    search_region=BoundingBox(0, _WORLD_SEARCH_TOP, frame.shape[1], bottom),
                )
                clean_outline = None
                for candidate in found:
                    box = candidate.bounding_box
                    if box.y_max > bottom:
                        continue
                    if candidate.confidence < threshold:
                        if candidate.template_name != "stationMarkerWide":
                            continue
                        if clean_outline is None:
                            clean_outline = cv2.morphologyEx(
                                outline, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8),
                            )
                        if self._positional_footprint(frame, clean_outline, box, bottom) is None:
                            continue
                    targets.append(candidate)
            targets = self._matcher.suppress_overlaps(targets, 0.3)
        if footprints_only or markers_only:
            return targets
        offset_x, offset_y = self._config.red_icon.offset
        margin = self._config.red_icon.fast_min_distance
        region = BoundingBox(-offset_x - margin, _WORLD_SEARCH_TOP - offset_y - margin,
                             frame.shape[1] - offset_x + margin, bottom - offset_y + margin)
        raw_by_name: dict[str, list[MatchCandidate]] = {}
        if self.fast_red_icon_mode:
            icons = self.find_red_icons(frame, search_region=region, raw_by_name=raw_by_name)
        else:
            icons = self.find_red_icons(frame, force_normal_mode=True, search_region=region)
        zones = self._config.forbidden_zones
        protected = (*zones.numbered_zones, zones.click_zone, *zones.event_zone_options.values())
        if self.fast_red_icon_mode and not any(
            icon.confidence >= self._config.thresholds.red_icon
            and _WORLD_SEARCH_TOP <= icon.center[1] + offset_y < bottom
            and 0 <= icon.center[0] + offset_x < frame.shape[1]
            and not any(zone.contains(icon.center[0] + offset_x, icon.center[1] + offset_y)
                        for zone in protected) for icon in icons
        ):
            faint = [icon for icon in icons if icon.confidence < self._config.thresholds.red_icon]
            icons = self.find_red_icons(frame, force_normal_mode=True, search_region=region,
                                        raw_by_name=raw_by_name) + faint
        for icon in icons:
            target = _shifted(icon, *self._config.red_icon.offset)
            if (not _WORLD_SEARCH_TOP <= target.center[1] < bottom
                    or not 0 <= target.center[0] < frame.shape[1]):
                continue
            if not any(math.dist(target.center, other.center) < (
                    self._config.red_icon.fast_min_distance) for other in targets):
                targets.append(target)
        return targets

    def empty_world_point(
        self, frame: np.ndarray, excluded: BoundingBox, occupied: tuple[Point, ...] = (),
    ) -> Point | None:
        if not np.any(frame != frame[0, 0]):
            return None
        height, width = frame.shape[:2]
        allowed = np.zeros((height, width), dtype=np.uint8)
        region = _IDLE_WORLD_REGION
        allowed[region.y_min:min(region.y_max, height),
                region.x_min:min(region.x_max, width)] = 1
        # The configured idle point uses the same panel/station exclusions as inferred ground.
        preferred = self._config.click_targets.idle_click_pos
        inside = 0 <= preferred[0] < width and 0 <= preferred[1] < height
        if inside:
            allowed[preferred[1], preferred[0]] = 1
        allowed[max(0, excluded.y_min):min(height, excluded.y_max + 1),
                max(0, excluded.x_min):min(width, excluded.x_max + 1)] = 0
        # These observations only exclude possible touch areas; they never select a station.
        for point in (*occupied, *(target.center for target in self.station_targets(frame))):
            cv2.circle(allowed, point, _IDLE_STATION_CLEARANCE_PX, 0, -1)
        if not allowed.any():
            return None
        pixels = cv2.medianBlur(frame, _IDLE_MEDIAN_KERNEL).astype(np.int16)
        pixels //= _IDLE_COLOR_BIN_SIZE
        colors = (pixels[:, :, 0] * _IDLE_COLOR_BIN_SIZE ** 2
                  + pixels[:, :, 1] * _IDLE_COLOR_BIN_SIZE + pixels[:, :, 2])
        counts = np.bincount(colors[allowed.astype(bool)])
        dominant = int(counts.argmax())
        if dominant == 0:
            return None
        if inside and allowed[preferred[1], preferred[0]]:
            return preferred
        primary_count = int(counts[dominant])
        counts[dominant] = 0
        secondary = int(counts.argmax())
        palette = np.array([dominant // _IDLE_COLOR_BIN_SIZE ** 2,
                            dominant // _IDLE_COLOR_BIN_SIZE % _IDLE_COLOR_BIN_SIZE,
                            dominant % _IDLE_COLOR_BIN_SIZE], dtype=np.int16)
        secondary_palette = np.array([secondary // _IDLE_COLOR_BIN_SIZE ** 2,
                                      secondary // _IDLE_COLOR_BIN_SIZE % _IDLE_COLOR_BIN_SIZE,
                                      secondary % _IDLE_COLOR_BIN_SIZE], dtype=np.int16)
        palettes = [palette]
        if (int(counts[secondary]) / primary_count >= _IDLE_SECONDARY_MIN_FRACTION
                and np.max(np.abs(palette - secondary_palette)) <= _IDLE_PALETTE_MERGE_DISTANCE):
            palettes.append(secondary_palette)
        floor = np.zeros((height, width), dtype=np.uint8)
        for palette in palettes:
            floor |= (np.max(np.abs(pixels - palette), axis=2)
                      <= _IDLE_COLOR_BIN_TOLERANCE).astype(np.uint8)
        floor &= allowed
        distance = cv2.distanceTransform(floor, cv2.DIST_L2, 5)
        _minimum, radius, _minimum_point, clear_point = cv2.minMaxLoc(distance)
        if radius < _IDLE_MIN_CLEAR_RADIUS_PX:
            return None
        return int(clear_point[0]), int(clear_point[1])

    def boost_level(self, frame: np.ndarray) -> BoostLevel:
        config = self._config.strategy
        # Active multipliers are in the header; offers elsewhere cannot label running time.
        region = BoundingBox(75, 25, 175, 48)
        found = [level for name, level in zip(config.boost_templates,
                 (BoostLevel.X48, BoostLevel.X480), strict=True)
                 if self._find_one(frame, name, max(0.0, config.threshold - 0.005),
                                   search_region=region).found]
        return found[0] if len(found) == 1 else BoostLevel.UNKNOWN

    def restaurant_world_visible(self, frame: np.ndarray) -> bool:
        """Recognize the restaurant on a single capture, including quiet worlds without a badge."""
        if (self.boost_level(frame) != BoostLevel.UNKNOWN or self.stats_icon_seen(frame)
                or self.new_level_icon_seen(frame)):
            return True
        targets = self.station_targets(frame)
        if any(t.template_name.startswith(("stationMarker", "stationBuilt")) for t in targets):
            return True
        # A fresh restaurant can show only starter crates. Reject the same flood of
        # false matches the ordinary crate handler rejects.
        boxes = self.find_boxes(frame)
        cap = self._config.box.max_clicks_per_pass
        if boxes:
            return not cap or len(boxes) <= cap
        # A station behind the protected footer can be the only evidence left
        # before a drag. Confirm the glyph within the original icon match.
        dx, dy = self._config.red_icon.offset
        for target in targets:
            if (not self._config.forbidden_zones.click_zone.contains(*target.center)
                    or target.template_name in self._config.strategy.marker_templates):
                continue
            box = target.bounding_box
            patch = frame[box.y_min - dy:box.y_max - dy, box.x_min - dx:box.x_max - dx]
            white = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), *_ARROW_GLYPH_WHITE_HSV)
            if _up_arrow_glyph(white):
                return True
        return False

    def restaurant_start(self, frame: np.ndarray) -> bool:
        config = self._config.strategy
        if (NEW_LEVEL_TEMPLATE in self._loaded and config.restaurant_template in self._loaded
                and isinstance(self._matcher, OpenCvTemplateMatcher)):
            button = self.find_new_level_button(frame).best
            return button is not None and self._matcher.button_label_matches(
                frame, config.restaurant_template, button.center,
            )
        binary = cv2.threshold(frame, config.max_text_min_value, 255, cv2.THRESH_BINARY)[1]
        return self._find_one(binary, config.restaurant_template, config.threshold).found

    def city_arrival(self, frame: np.ndarray) -> bool:
        config = self._config.strategy
        return self._find_one(frame, config.city_template, config.threshold).found

    def find_city_continue(self, frame: np.ndarray) -> MatchResult:
        config = self._config.strategy
        return self._labeled_button(frame, config.city_continue_template, config.threshold)

    def stats_panel_ready(self, frame: np.ndarray) -> bool:
        center = self._config.click_targets.stats_upgrade_close_pos
        config = self._config.close_button
        matcher = self._matcher
        if isinstance(matcher, OpenCvTemplateMatcher) and not any(
            matcher.color_gate_at(frame, name, center, config.hsv)
            for name in config.template_names if name in self._loaded
        ):
            return False
        return any(candidate.center == center for candidate in self.find_close_buttons(frame))

    def find_red_icons(
        self, frame: np.ndarray, force_normal_mode: bool = False,
        *, search_region: BoundingBox | None = None,
        raw_by_name: dict[str, list[MatchCandidate]] | None = None,
    ) -> list[MatchCandidate]:
        use_fast = self.fast_red_icon_mode and not force_normal_mode
        names = (
            self._config.red_icon.fast_template_names
            if use_fast
            else self._config.red_icon.normal_template_names
        )
        loaded = tuple(name for name in names if name in self._loaded)
        if not loaded:
            return []
        # Fast mode scans a single template, so consensus is trivially satisfied; normal mode
        # requires several template variants to agree on the same spot.
        min_matches = 1 if use_fast else min(self._config.red_icon.min_matches, len(loaded))
        threshold = self._config.thresholds.red_icon
        screen_faint = (_BADGE_TEMPLATE in loaded
                        and isinstance(self._matcher, OpenCvTemplateMatcher))
        local_read = (search_region is not None and search_region.x_max - search_region.x_min <= 30
                      and search_region.y_max - search_region.y_min <= 30)
        margin = _LOCAL_BADGE_MARGIN if local_read else _BADGE_SCREENING_MARGIN
        found = self._gather(
            frame,
            loaded,
            max(0.0, threshold - margin) if screen_faint else threshold,
            self._config.red_icon.fast_min_distance,
            self._config.red_icon.hsv,
            min_matches,
            iou_threshold=self._config.red_icon.nms_iou_threshold,
            search_region=search_region, raw_by_name=raw_by_name,
            strong_badge_threshold=threshold if screen_faint else None,
        )
        if screen_faint:
            self._add_unmatched_badges(frame, found, loaded, min_matches, use_fast, search_region)
        if not screen_faint or frame.shape[0] < 125 or frame.shape[1] < 52:
            return found
        region = _PROFILE_BADGE_REGION
        if search_region is not None:
            if region.iou(search_region) == 0:
                return found
            region = BoundingBox(max(region.x_min, search_region.x_min),
                                 max(region.y_min, search_region.y_min),
                                 min(region.x_max, search_region.x_max),
                                 min(region.y_max, search_region.y_max))
        if any(region.x_min <= c.center[0] < region.x_max
               and region.y_min <= c.center[1] < region.y_max for c in found):
            return found
        profile = self._gather(
            frame, loaded, max(0.0, threshold - _PROFILE_BADGE_MARGIN), 3,
            self._config.red_icon.hsv, min_matches, self._config.red_icon.nms_iou_threshold,
            search_region=region, strong_badge_threshold=threshold,
        )
        if profile:
            found.append(max(profile, key=lambda c: c.confidence))
        return found

    def _add_unmatched_badges(
        self, frame: np.ndarray, found: list[MatchCandidate], names: tuple[str, ...],
        min_matches: int, use_fast: bool, region: BoundingBox | None,
    ) -> None:
        """Spend the wider score range and extra template votes only on unclaimed red faces."""
        left, right = 0, frame.shape[1]
        top, bottom = 0, frame.shape[0]
        if region is not None:
            left, right = max(left, region.x_min), min(right, region.x_max)
            top, bottom = max(top, region.y_min), min(bottom, region.y_max)
        if right - left < 16 or bottom - top < 12:
            return
        hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        for x, y in _badge_face_centers(hsv):
            cx, cy = left + x, top + y
            if any(math.dist((cx, cy), c.center) <= 10 for c in found):
                continue
            local = BoundingBox(max(left, cx - 8), max(top, cy - 8),
                                min(right, cx + 9), min(bottom, cy + 9))
            matches = self._local_badge_matches(
                frame, local, names, min_matches,
                use_fast and _WORLD_SEARCH_TOP <= cy < self._world_bottom(frame),
            )
            if matches:
                found.append(matches[0])

    def _local_badge_matches(
        self, frame: np.ndarray, region: BoundingBox, names: tuple[str, ...], votes: int,
        try_normal: bool,
    ) -> list[MatchCandidate]:
        cfg = self._config.red_icon
        threshold = self._config.thresholds.red_icon
        floor = max(0.0, threshold - _LOCAL_BADGE_MARGIN)
        raw: dict[str, list[MatchCandidate]] = {}
        matches = self._gather(frame, names, floor, 3, cfg.hsv, votes, cfg.nms_iou_threshold,
                               search_region=region, raw_by_name=raw,
                               strong_badge_threshold=threshold)
        if not matches and try_normal:
            normal = tuple(n for n in cfg.normal_template_names if n in self._loaded)
            if len(normal) >= cfg.min_matches:
                return self._gather(frame, normal, floor, 3, cfg.hsv, cfg.min_matches,
                                    cfg.nms_iou_threshold, search_region=region, raw_by_name=raw,
                                    strong_badge_threshold=threshold)
        return matches

    def _badge_glyph(self, frame: np.ndarray, center: Point, *, profile_only: bool = False) -> bool:
        x, y = center
        if profile_only and not (39 <= x <= 49 and 98 <= y <= 110):
            return False
        if x < 12 or y < 9:
            return False
        patch = frame[y - 9:y + 10, x - 12:x + 7]
        if patch.shape[:2] != (19, 19):
            return False
        white_floor = max(160, min(210, round(0.92 * float(patch.max()))))
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, white_floor), (179, 75, 255))
        if not profile_only and _up_arrow_glyph(white, require_head=True):
            # The control must still expose red face on all sides. Open panels can cover its top.
            red = hsv_ranges_mask(hsv, self._config.red_icon.hsv.ranges)
            sides = red[1:4, 6:13], red[-4:-1, 6:13], red[6:13, 1:4], red[6:13, -4:-1]
            return all(cv2.countNonZero(side) >= 14 for side in sides)
        # An exclamation mark identifies a HUD badge, never an actionable world station.
        ox, oy = self._config.red_icon.offset
        zones = self._config.forbidden_zones
        if not any(zone.contains(x + ox, y + oy) for zone in (*zones.numbered_zones,
                                                               zones.click_zone)):
            return False
        exclamation = _exclamation_glyph(white)
        if exclamation and not profile_only:
            return True
        # The profile badge overlaps a dark avatar head on a white button.
        if not (39 <= x <= 49 and 98 <= y <= 110 and y + 14 < frame.shape[0]):
            return False
        backing = frame[y + 10:y + 14, x - 27:x - 9]
        if (np.count_nonzero(backing.max(axis=2) < 75) < 12
                or np.count_nonzero(backing.min(axis=2) > white_floor) < 12):
            return False
        # Saturated red antialiasing can bridge the stem and dot in the HSV value channel.
        white = cv2.inRange(patch, (white_floor,) * 3, (255, 255, 255))
        return exclamation or _exclamation_glyph(white)

    def confirm_faint_red_icon(
        self, target: MatchCandidate, *, shifted: bool, frame: np.ndarray | None = None,
    ) -> bool:
        """Check a weak queued target against current pixels immediately before its click."""
        cfg = self._config.red_icon
        supplemental = (self.fast_red_icon_mode
                        and target.template_name in cfg.normal_template_names
                        and target.template_name not in cfg.fast_template_names)
        if not supplemental and (target.template_name != _BADGE_TEMPLATE
                                 or target.confidence >= self._config.thresholds.red_icon):
            return True
        x, y = target.center
        if shifted:
            x -= self._config.red_icon.offset[0]
            y -= self._config.red_icon.offset[1]
        region = BoundingBox(x - 2, y - 2, x + 3, y + 3)
        if frame is None:
            frame = self.capture()
        if self.find_close_buttons(frame):
            return False
        if supplemental:
            around = BoundingBox(x - 7, y - 7, x + 8, y + 8)
            return any(math.dist((x, y), c.center) <= 6 for c in self.find_red_icons(
                frame, force_normal_mode=True, search_region=around,
            ))
        best = self._matcher.find_template(
            frame, _BADGE_TEMPLATE, max(0.0, self._config.thresholds.red_icon -
                                         _LOCAL_BADGE_MARGIN), self._config.red_icon.hsv,
            search_region=region,
        ).best
        if best is None or not self._badge_glyph(frame, best.center):
            return False
        if self.fast_red_icon_mode:
            return True
        # The other Normal template crops anchor up to 5 px away from RedIcon5.
        around = BoundingBox(x - 7, y - 7, x + 8, y + 8)
        return any(math.dist(best.center, c.center) <= 6
                   for c in self.find_red_icons(frame, search_region=around))

    def new_level_icon_seen(self, frame: np.ndarray) -> bool:
        zone = self._config.red_icon_zones.new_level_zone
        if frame.shape[0] <= zone.y_min:
            return False
        region = BoundingBox(zone.x_min, zone.y_min, zone.x_max + 1,
                             frame.shape[0] if zone.y_max is None else zone.y_max + 1)
        return self.split_red_icons(self.find_red_icons(frame, search_region=region))[1]

    def stats_icon_seen(self, frame: np.ndarray, *, pulse: bool = False) -> bool:
        return self.read_stats_badge(frame, pulse_only=pulse) != "absent"

    def read_stats_badge(
        self, frame: np.ndarray, *, pulse_only: bool = False,
    ) -> Literal["absent", "steady", "pulse"]:
        """Classify the supplied frame so the caller can recheck a pulse before input."""
        zone = self._config.red_icon_zones.upgrade_zone
        if frame.shape[0] <= zone.y_min:
            return "absent"
        region = BoundingBox(zone.x_min, zone.y_min, zone.x_max + 1,
                             frame.shape[0] if zone.y_max is None else zone.y_max + 1)
        if self._stats_pulse_glyph(frame):
            raw: dict[str, list[MatchCandidate]] = {}
            if self.fast_red_icon_mode and not pulse_only:
                icons = self.find_red_icons(frame, search_region=region, raw_by_name=raw)
                if self.split_red_icons(icons)[2]:
                    return "steady"
            icons = self.find_red_icons(frame, force_normal_mode=True, search_region=region,
                                        raw_by_name=raw)
            return "pulse" if self.split_red_icons(icons)[2] else "absent"
        if pulse_only:
            return "absent"
        icons = self.find_red_icons(frame, search_region=region)
        return "steady" if self.split_red_icons(icons)[2] else "absent"

    def _stats_pulse_glyph(self, frame: np.ndarray) -> bool:
        x, y = self._config.click_targets.stats_upgrade_button_pos
        if not (31 <= x < frame.shape[1] - 12 and 47 <= y < frame.shape[0]):
            return False
        blue, green, red = map(int, frame[y - 13, x + 12])
        if not (blue >= 210 and green >= 145 and blue - green >= 35 and green - red >= 60
                and frame[y - 13, x - 1].min() >= 210):
            return False
        glyph = frame[y - 47:y - 28, x - 31:x - 12]
        white = cv2.inRange(cv2.cvtColor(glyph, cv2.COLOR_BGR2HSV), *_ARROW_GLYPH_WHITE_HSV)
        return _up_arrow_glyph(white, require_head=True)

    def find_boxes(
        self, frame: np.ndarray, *, overlapping: BoundingBox | None = None,
        include_lids: bool = False,
    ) -> list[MatchCandidate]:
        """A recheck may skip the scan when no crate can overlap the previous box."""
        config = self._config.box
        loaded = tuple(name for name in config.template_names if name in self._loaded)
        if not loaded:
            return []
        threshold = self._config.thresholds.box
        if isinstance(self._matcher, OpenCvTemplateMatcher):
            raw = self._matcher.find_box_candidates(
                frame, loaded, threshold, config.min_distance, config.hsv, overlapping,
                include_lids=include_lids and config.min_matches == 1,
            )
        else:
            raw = self._matcher.find_candidates_across_templates(
                frame, loaded, threshold, config.min_distance, config.hsv,
            )
        lids = [item for item in raw if isinstance(item, CrateLidCandidate)]
        if lids:
            strong = [item for item in raw if not isinstance(item, CrateLidCandidate)]
            kept = self._matcher.suppress_overlaps(strong, config.nms_iou_threshold)
            for item in sorted(lids, key=lambda candidate: candidate.confidence, reverse=True):
                if all(item.bounding_box.iou(other.bounding_box) <= config.nms_iou_threshold
                       for other in kept):
                    kept.append(item)
            return kept
        return self._merge_candidates(raw, min(config.min_matches, len(loaded)),
                                     config.nms_iou_threshold)

    def find_close_buttons(self, frame: np.ndarray) -> list[MatchCandidate]:
        """The red X of a popup, found the same way boxes are: masked template match plus the
        per-asset HSV gate. Not in validate_required_templates: a missing asset turns the rule off
        (load_templates already logs it) instead of blocking start."""
        config = self._config.close_button
        loaded = tuple(name for name in config.template_names if name in self._loaded)
        if not loaded:
            return []
        area = self._red_block_area(frame)
        if area is None:
            return []
        left, top, right, bottom = area
        found = self._gather(
            frame[top:bottom, left:right],
            loaded,
            self._config.thresholds.close_button,
            config.min_distance,
            config.hsv,
            1,
            iou_threshold=config.nms_iou_threshold,
        )
        return [_shifted(candidate, left, top) for candidate in found]

    def _red_block_area(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        """Bounding area (left, top, right, bottom) around every solid red block the size of the X
        button, or None when the frame has none: the ~4 ms gate in front of the ~85 ms match."""
        config = self._config.close_button
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red = hsv_ranges_mask(hsv, config.block_ranges)
        window = config.block_window
        share = cv2.boxFilter(
            (red > 0).astype(np.float32),
            -1,
            (window, window),
            normalize=True,
            borderType=cv2.BORDER_CONSTANT,
        )
        rows, cols = np.where(share >= config.block_min_fraction)
        if rows.size == 0:
            return None
        reach = window // 2 + window // 2 + 6  # block centre -> far edge of a template placed on it
        height, width = frame.shape[:2]
        return (
            max(0, int(cols.min()) - reach),
            max(0, int(rows.min()) - reach),
            min(width, int(cols.max()) + reach),
            min(height, int(rows.max()) + reach),
        )

    def box_near_misses(self, frame: np.ndarray) -> list[TemplateExplanation]:
        """Best raw match per loaded box template with the threshold and HSV gate NOT applied: what
        the detector saw when find_boxes reported nothing. Diagnostics only (the stall probe)."""
        explained = (
            self._matcher.explain_template(frame, name, self._config.box.hsv)
            for name in self._config.box.template_names
            if name in self._loaded
        )
        return [item for item in explained if item is not None]

    def red_icon_near_misses(self, frame: np.ndarray) -> list[TemplateExplanation]:
        """box_near_misses for the red-icon templates the current mode really matches: threshold,
        HSV gate and zones NOT applied. Set against box_near_misses it tells a crate-only miss from
        a miss of everything on screen. Diagnostics only (the early stall probe)."""
        explained = (
            self._matcher.explain_template(frame, name, self._config.red_icon.hsv)
            for name in self._active_red_icon_template_names()
        )
        return [item for item in explained if item is not None]

    def unlock_near_miss(self, frame: np.ndarray) -> TemplateExplanation | None:
        """Best raw `unlock` match with the threshold NOT applied: a greyed-out button reads low, a
        near-miss reads close to the threshold. Diagnostics only (the unlock-miss log line)."""
        if UNLOCK_TEMPLATE not in self._loaded:
            return None
        return self._matcher.explain_template(frame, UNLOCK_TEMPLATE)

    def new_level_near_miss(self, frame: np.ndarray) -> list[TemplateExplanation]:
        """Best raw `newLevel` ("Open" button) match with the threshold NOT applied. On a dimmed
        screen it reads far below the gate (a uniform dim of k scores about 1 - (1-k)^2/k) while its
        centre may still name the button, so the early probe logs where it sits and how far under
        the gate it is. One item, or none when the template did not load. Diagnostics only."""
        if NEW_LEVEL_TEMPLATE not in self._loaded:
            return []
        seen = self._matcher.explain_template(frame, NEW_LEVEL_TEMPLATE)
        return [] if seen is None else [seen]

    def close_button_near_misses(self, frame: np.ndarray) -> list[TemplateExplanation]:
        """Best raw match per loaded red-X template with the threshold, the red-block prefilter and
        the HSV gate NOT applied (the gate's ratio is reported): what the X rule saw when it found
        nothing on a screen where an X is plainly visible. Diagnostics only (the early probe)."""
        config = self._config.close_button
        explained = (
            self._matcher.explain_template(frame, name, config.hsv)
            for name in config.template_names
            if name in self._loaded
        )
        return [item for item in explained if item is not None]

    def _gather(
        self,
        frame: np.ndarray,
        template_names: tuple[str, ...],
        threshold: float,
        min_distance: int,
        hsv_gate: HsvGate | None,
        min_matches: int,
        iou_threshold: float,
        *, search_region: BoundingBox | None = None,
        raw_by_name: dict[str, list[MatchCandidate]] | None = None,
        strong_badge_threshold: float | None = None,
    ) -> list[MatchCandidate]:
        missing = (template_names if raw_by_name is None else
                   tuple(dict.fromkeys(n for n in template_names if n not in raw_by_name)))
        raw = self._matcher.find_candidates_across_templates(
            frame, missing, threshold, min_distance, hsv_gate, search_region=search_region,
        ) if missing else []
        if raw_by_name is not None:
            for name in missing:
                raw_by_name[name] = []
            for candidate in raw:
                raw_by_name[candidate.template_name].append(candidate)
            # Stable equal-confidence ties follow this mode's configured template order.
            raw = [item for name in template_names for item in raw_by_name[name]]
        if strong_badge_threshold is None:
            return self._merge_candidates(raw, min_matches, iou_threshold)
        strong = [item for item in raw if item.confidence >= strong_badge_threshold]
        selected = self._merge_candidates(strong, min_matches, iou_threshold)
        if min_matches > 1:
            selected = [item for item in selected if item.template_name == _BADGE_TEMPLATE
                        or not _worker_sleep_glyph(frame, item.center)]
        for item in raw:
            if (item.template_name != _BADGE_TEMPLATE or item.confidence >= strong_badge_threshold
                    or any(item.bounding_box.iou(c.bounding_box) > iou_threshold for c in selected)
                    or not self._badge_glyph(
                        frame, item.center,
                        profile_only=(item.confidence
                                      < strong_badge_threshold - _LOCAL_BADGE_MARGIN),
                    )):
                continue
            if min_matches > 1 and len({c.template_name for c in raw
                    if item.bounding_box.iou(c.bounding_box) > iou_threshold}) < min_matches:
                continue
            selected.append(item)
        return selected

    def _merge_candidates(
        self, raw: list[MatchCandidate], min_matches: int, iou_threshold: float,
    ) -> list[MatchCandidate]:
        if min_matches > 1:
            return filter_by_template_consensus(raw, min_matches, iou_threshold)
        return self._matcher.suppress_overlaps(raw, iou_threshold)

    # --- zone classification --------------------------------------------------------------

    def in_zone(self, candidate: MatchCandidate, zone: Zone) -> bool:
        return zone.contains(*candidate.center)

    def split_red_icons(
        self, candidates: list[MatchCandidate]
    ) -> tuple[list[MatchCandidate], bool, bool]:
        """Partitions a red-icon scan into (actionable icons, new-level footer icon seen, stats
        icon seen). Footer icons live in dedicated zones and are signals, not click targets."""
        zones = self._config.red_icon_zones
        thresholds = self._config.thresholds
        actionable: list[MatchCandidate] = []
        new_level_seen = False
        stats_seen = False
        for candidate in candidates:
            # Verified v1: a footer badge must clear its own, stricter confidence floor; one below
            # it is dropped outright, never reclassified as an actionable icon.
            if self.in_zone(candidate, zones.new_level_zone):
                new_level_seen |= candidate.confidence >= thresholds.new_level_red_icon
            elif self.in_zone(candidate, zones.upgrade_zone):
                stats_seen |= candidate.confidence >= thresholds.stats_red_icon
            elif candidate.center[1] < self._config.capture_regions.max_search_y:
                actionable.append(candidate)
        return actionable, new_level_seen, stats_seen
