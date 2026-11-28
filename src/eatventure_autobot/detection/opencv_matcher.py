"""OpenCV masked-template matching + HSV pixel-ratio gate + IoU-based NMS. This is a faithful,
verified port of v1's image_matcher.py core algorithm (read in full — TM_SQDIFF_NORMED, erosion-
based local-minima candidate search via connected components, HSV gate with hue-wraparound
handling), not a guess. An empirical detection spike against live frames confirmed this keeps the
NMS/dedup step (it measurably cut duplicate candidates ~2x with no shown latency cost) but does
not carry over an earlier, unjustified extra region-merging/component-region search. One deliberate
simplification, not a transcription: NMS here is pure IoU (via BoundingBox.iou), dropping v1's
extra ad-hoc pixel-distance pre-filter — a more principled and equally effective way to express
"these two boxes overlap."
"""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from eatventure_autobot.domain.errors import DetectionError
from eatventure_autobot.domain.types import (
    BoundingBox,
    CrateLidCandidate,
    HsvGate,
    HsvRange,
    MatchCandidate,
    MatchResult,
    Point,
    TemplateExplanation,
)

logger = logging.getLogger(__name__)

_DEFAULT_NMS_IOU_THRESHOLD = 0.20
_MEAN_BGR = np.full((1, 3), 1 / 3, dtype=np.float32)
_PANEL_SCORE_ROUNDOFF = 2e-5
_LID_COLOR_MARGIN = 0.16  # JPEG-60 preserves the slats but moves gold pixels out of the HSV gate.


def _crate_lid_matches(frame: np.ndarray, template: np.ndarray, box: BoundingBox) -> bool:
    """Check the bright wooden lid and its dark parallel gaps, above the front-facing rails."""
    if template.shape[:2] not in {(36, 35), (45, 36), (46, 32), (47, 37)}:
        return False
    patch = frame[box.y_min:box.y_max, box.x_min:box.x_max]
    lid, model = patch[3:24, 3:-3], template[3:24, 3:-3]

    def correlation(first: np.ndarray, second: np.ndarray) -> float:
        return float(cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED)[0, 0])

    if correlation(lid, model) < 0.64:
        return False
    gray, reference = (cv2.cvtColor(item, cv2.COLOR_BGR2GRAY) for item in (lid, model))
    edges = (cv2.Sobel(item, cv2.CV_32F, 0, 1, ksize=3) for item in (gray, reference))
    if correlation(*edges) < 0.70:
        return False
    rows = (cv2.reduce(item, 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F) for item in (gray, reference))
    return correlation(*rows) >= 0.70


def _crate_lid_candidates(
    frame: np.ndarray, small_gray: np.ndarray, template: np.ndarray, name: str,
    threshold: float, ratio: float, integral: np.ndarray,
) -> list[MatchCandidate]:
    """Locate crates at half size, then verify color, template error and slats at native size."""
    h, w = template.shape[:2]
    if (h, w) not in ((36, 35), (47, 37)) or template.dtype != np.uint8:
        return []
    if frame.shape[0] < h or frame.shape[1] < w:
        return []
    model = cv2.resize(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), (w // 2, h // 2),
                       interpolation=cv2.INTER_AREA)
    scores = cv2.matchTemplate(small_gray, model, cv2.TM_CCOEFF_NORMED)
    maxima = cv2.dilate(scores, np.ones((7, 7), np.uint8))
    ys, xs = np.where((scores >= 0.395) & (scores == maxima))
    # A full-size match within four pixels must have enough wood-colored pixels inside
    # this enlarged support. Reject impossible proposals before native local scoring.
    left, top = np.maximum(0, 2 * xs - 4), np.maximum(0, 2 * ys - 4)
    right = np.minimum(frame.shape[1], 2 * xs + w + 5)
    bottom = np.minimum(frame.shape[0], 2 * ys + h + 5)
    counts = (integral[bottom, right] - integral[top, right]
              - integral[bottom, left] + integral[top, left])
    color_floor = max(0.23, ratio - _LID_COLOR_MARGIN)
    score_floor = max(0.895, threshold - 0.035)
    found: list[MatchCandidate] = []
    for index in np.flatnonzero(counts >= color_floor * w * h):
        x0, y0 = int(left[index]), int(top[index])
        patch = frame[y0:int(bottom[index]), x0:int(right[index])]
        if patch.shape[0] < h or patch.shape[1] < w:
            continue
        local_scores = cv2.matchTemplate(patch, template, cv2.TM_SQDIFF_NORMED)
        error, _, (dx, dy), _ = cv2.minMaxLoc(local_scores)
        confidence = 1.0 - error
        if confidence < score_floor:
            continue
        x, y = x0 + dx, y0 + dy
        color = (integral[y + h, x + w] - integral[y, x + w]
                 - integral[y + h, x] + integral[y, x]) / (w * h)
        if color < color_floor or (color < ratio and confidence < threshold):
            continue
        bounds = BoundingBox(x, y, x + w, y + h)
        if _crate_lid_matches(frame, template, bounds):
            found.append(CrateLidCandidate(name, confidence, (x + w // 2, y + h // 2), bounds))
    return found


def _as_bgr(image: np.ndarray, label: str) -> np.ndarray:
    if image is None or not hasattr(image, "shape") or image.size == 0:
        raise DetectionError(f"{label} is empty")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise DetectionError(f"{label} has unsupported shape {image.shape}")


def _search_crop(
    frame: np.ndarray, size: tuple[int, int], region: BoundingBox | None
) -> tuple[np.ndarray, int, int]:
    """Bound candidate centers (half-open), retaining the whole template at frame edges."""
    if region is None:
        return frame, 0, 0
    height, width = size
    left = max(0, region.x_min - width // 2)
    top = max(0, region.y_min - height // 2)
    right = min(frame.shape[1], region.x_max + width - width // 2 - 1)
    bottom = min(frame.shape[0], region.y_max + height - height // 2 - 1)
    if region.area() == 0 or right <= left or bottom <= top:
        return frame[:0, :0], left, top
    return frame[top:bottom, left:right], left, top


class _Pattern(NamedTuple):
    pixels: np.ndarray
    mask: np.ndarray | None
    left: int
    top: int
    gray: np.ndarray | None
    header_mean: np.ndarray | None
    active_pixels: int


def _prepare_pattern(template: np.ndarray, mask: np.ndarray | None) -> _Pattern:
    left = top = 0
    pixels = template
    header_mean = None
    if mask is not None and mask.dtype == np.uint8:
        if mask.ndim == 2:
            x, y, width, height = cv2.boundingRect(mask)
            if width and height:
                left, top = x, y
                pixels = template[y:y + height, x:x + width]
                mask = mask[y:y + height, x:x + width]
                if np.all(mask):
                    mask = None
        elif np.all(mask):
            mask = None
    gray = None
    if (pixels.ndim == 3 and pixels.shape[2] == 3 and (mask is None or mask.ndim == 2)
            and all(np.array_equal(pixels[..., 0], pixels[..., ch]) for ch in (1, 2))):
        gray = np.ascontiguousarray(pixels[..., 0])
    if mask is None and pixels.ndim == 3 and pixels.shape[2] == 3:
        header_mean = cv2.transform(pixels, _MEAN_BGR)
    active_pixels = (pixels.shape[0] * pixels.shape[1] if mask is None
                     else int(np.count_nonzero(mask)))
    return _Pattern(pixels, mask, left, top, gray, header_mean, active_pixels)


def _possible_box_color(
    integral: np.ndarray, size: tuple[int, int], pattern: _Pattern, ratio: float,
    overlapping: BoundingBox | None,
) -> bool:
    """Upper-bound matching opaque pixels at every eligible top-left placement."""
    height, width = size
    top = left = 0
    bottom, right = integral.shape[0] - height, integral.shape[1] - width
    if overlapping is not None:
        # Any positive IoU needs at least one row and column of intersection.
        top, left = max(0, overlapping.y_min - height + 1), max(0, overlapping.x_min - width + 1)
        bottom, right = min(bottom, overlapping.y_max), min(right, overlapping.x_max)
    if bottom <= top or right <= left:
        return False
    counts = _color_counts(integral, pattern, left, top, right, bottom)
    return bool(counts.max() / pattern.active_pixels >= ratio)


def _color_counts(
    integral: np.ndarray, pattern: _Pattern, left: int, top: int, right: int, bottom: int,
) -> np.ndarray:
    left, right = left + pattern.left, right + pattern.left
    top, bottom = top + pattern.top, bottom + pattern.top
    h, w = pattern.pixels.shape[:2]
    return np.asarray(integral[top + h:bottom + h, left + w:right + w]
                      - integral[top:bottom, left + w:right + w]
                      - integral[top + h:bottom + h, left:right] + integral[top:bottom, left:right])


def _panel_score_crop(
    frame: np.ndarray, template: np.ndarray, pattern: _Pattern, threshold: float,
) -> tuple[np.ndarray, int, int]:
    """Bound all possible full-colour matches using the panel's opaque rectangular header."""
    if (pattern.header_mean is None or pattern.header_mean.dtype != np.uint8
            or frame.dtype != np.uint8 or not 0 < threshold <= 1):
        return frame, 0, 0
    left, top = pattern.left, pattern.top
    height, width = pattern.header_mean.shape[:2]
    h, w = template.shape[:2]
    pixels = frame[top:frame.shape[0] - h + top + height, left:frame.shape[1] - w + left + width]
    # For a passing normalized SQDIFF d, (|I| - |T|)² <= d |I| |T|, so
    # |I|/|T| <= 1 + d/2 + sqrt(d + d²/4). Averaging BGR reduces squared error by
    # at least a factor of three. Two intensity levels cover projection and DFT rounding.
    coarse = cv2.matchTemplate(cv2.transform(pixels, _MEAN_BGR), pattern.header_mean,
                               cv2.TM_SQDIFF)
    error = 1 - threshold + _PANEL_SCORE_ROUNDOFF
    norm_ratio = 1 + error / 2 + np.sqrt(error + error * error / 4)
    limit = (cv2.norm(pattern.pixels) * np.sqrt(error * norm_ratio / 3)
             + 2 * np.sqrt(width * height)) ** 2
    x, y, cols, rows = cv2.boundingRect((coarse <= limit).astype(np.uint8))
    if not cols or not rows:
        return frame[:0, :0], 0, 0
    return frame[y:y + rows + h - 1, x:x + cols + w - 1], x, y


def _match_template(
    screenshot: np.ndarray, template: np.ndarray, mask: np.ndarray | None, template_name: str,
    pattern: _Pattern | None = None,
) -> np.ndarray | None:
    try:
        if pattern is None:
            pattern = _prepare_pattern(template, mask)
        height, width = pattern.pixels.shape[:2]
        top, left = pattern.top, pattern.left
        # Preserve the original placement grid when dropping transparent template borders.
        screenshot = screenshot[top:screenshot.shape[0] - template.shape[0] + top + height,
                                left:screenshot.shape[1] - template.shape[1] + left + width]
        pixels = pattern.pixels
        if screenshot.ndim == 2 and pattern.gray is not None:
            pixels = pattern.gray
        elif (pattern.gray is not None and screenshot.ndim == 3 and screenshot.shape[2] == 3
                and all(np.array_equal(screenshot[..., 0], screenshot[..., ch]) for ch in (1, 2))):
            screenshot = np.ascontiguousarray(screenshot[..., 0])
            pixels = pattern.gray
        result = cv2.matchTemplate(screenshot, pixels, cv2.TM_SQDIFF_NORMED, mask=pattern.mask)
    except cv2.error as exc:
        logger.warning("[%s] Template matching failed: %s", template_name, exc)
        return None
    if result.size == 0:
        return None
    np.nan_to_num(result, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
    np.clip(result, 0.0, 1.0, out=result)
    return result


def _local_minima_candidates(
    result: np.ndarray, max_score: float, min_distance: int
) -> list[Point]:
    if result.size == 0 or result.ndim != 2:
        return []
    candidate_mask = result <= max_score
    if not np.any(candidate_mask):
        return []
    window = max(3, min(int(result.shape[0]), int(result.shape[1]), max(3, min_distance)))
    if window % 2 == 0:
        window = max(3, window - 1)
    kernel = np.ones((window, window), dtype=np.float32)
    local_min = cv2.erode(result, kernel)
    candidate_mask &= result <= local_min + 1e-6
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=8
    )
    candidates: list[Point] = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area <= 0:
            continue
        region = result[y : y + h, x : x + w]
        # Two distinct components can have overlapping bounding rectangles even when their pixels
        # are disjoint (non-convex shapes); mask minMaxLoc to this component's own labeled pixels
        # so a nearby component's lower score can't get attributed to the wrong candidate.
        label_region = labels[y : y + h, x : x + w]
        masked_region = np.where(label_region == index, region, 1.0)
        min_value, _, min_location, _ = cv2.minMaxLoc(masked_region)
        if min_value <= max_score:
            candidates.append((int(x + min_location[0]), int(y + min_location[1])))
    return candidates


def _color_screened_scores(
    frame: np.ndarray, template: np.ndarray, mask: np.ndarray | None, pattern: _Pattern,
    name: str, threshold: float, distance: int, integral: np.ndarray, ratio: float,
) -> np.ndarray | None:
    """Score every possible colour-gated match and its competing local minima."""
    height, width = template.shape[:2]
    rows, cols = frame.shape[0] - height + 1, frame.shape[1] - width + 1
    counts = _color_counts(integral, pattern, 0, 0, cols, rows)
    possible = np.asarray(counts / pattern.active_pixels >= ratio, dtype=np.uint8)
    if not cv2.countNonZero(possible):
        return None
    # An ineligible neighbour can still suppress an eligible minimum. Keep its whole kernel.
    radius = max(2, min(distance, rows, cols) // 2 + 1)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    contours, _ = cv2.findContours(cv2.dilate(possible, kernel), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    regions = [cv2.boundingRect(c) for c in contours]
    if sum((rw + width - 1) * (rh + height - 1) for _, _, rw, rh in regions) >= (
        frame.shape[0] * frame.shape[1] // 2
    ):
        return _match_template(frame, template, mask, name, pattern)
    scores = np.ones((rows, cols), np.float32)
    cutoff = 1 - threshold + _PANEL_SCORE_ROUNDOFF
    for left, top, rw, rh in regions:
        right, bottom = left + rw, top + rh
        local = _match_template(frame[top:bottom + height - 1, left:right + width - 1],
                                template, mask, name, pattern)
        if local is None:
            return _match_template(frame, template, mask, name, pattern)
        # A connected plateau on a crop boundary could select a different representative.
        if ((left and local[:, :radius].min() <= cutoff)
                or (right < cols and local[:, -radius:].min() <= cutoff)
                or (top and local[:radius].min() <= cutoff)
                or (bottom < rows and local[-radius:].min() <= cutoff)):
            return _match_template(frame, template, mask, name, pattern)
        scores[top:bottom, left:right] = local
    return scores


def _hsv_range_mask(
    hsv_region: np.ndarray, lower: tuple[int, int, int], upper: tuple[int, int, int]
) -> np.ndarray:
    lower_arr = np.array(lower, dtype=np.uint8)
    upper_arr = np.array(upper, dtype=np.uint8)
    if lower_arr[0] <= upper_arr[0]:
        return cv2.inRange(hsv_region, lower_arr, upper_arr)
    lower_wrap, upper_wrap = lower_arr.copy(), upper_arr.copy()
    lower_wrap[0], upper_wrap[0] = 0, 179
    return cv2.bitwise_or(
        cv2.inRange(hsv_region, lower_arr, upper_wrap),
        cv2.inRange(hsv_region, lower_wrap, upper_arr),
    )


def hsv_ranges_mask(hsv_region: np.ndarray, ranges: tuple[HsvRange, ...]) -> np.ndarray:
    """Mark pixels covered by any of the configured HSV ranges."""
    combined = np.zeros(hsv_region.shape[:2], dtype=np.uint8)
    for hsv_range in ranges:
        combined |= _hsv_range_mask(hsv_region, hsv_range.lower, hsv_range.upper)
    return combined


def _hsv_match_ratio(
    screenshot: np.ndarray,
    template: np.ndarray,
    location: Point,
    mask: np.ndarray | None,
    hsv_gate: HsvGate,
    hsv_frame: np.ndarray | None = None,
) -> float | None:
    """Share of the template's visible pixels whose colour is inside the HSV gate at `location`;
    None when it can't be measured (window falls off the frame, conversion failed, no pixels)."""
    x, y = location
    height, width = template.shape[:2]
    if hsv_frame is not None:
        # The caller supplies a converted frame to avoid converting each candidate.
        hsv_region = hsv_frame[y : y + height, x : x + width]
        if hsv_region.shape[:2] != (height, width):
            return None
    else:
        roi = screenshot[y : y + height, x : x + width]
        if roi.shape[:2] != (height, width):
            return None
        try:
            hsv_region = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        except cv2.error as exc:
            logger.debug("HSV gate conversion failed: %s", exc)
            return None
    active_mask = np.ones((height, width), dtype=bool) if mask is None else mask > 0
    active_count = int(np.count_nonzero(active_mask))
    if active_count <= 0:
        return None
    combined = hsv_ranges_mask(hsv_region, hsv_gate.ranges)
    matched_count = int(np.count_nonzero((combined > 0) & active_mask))
    return matched_count / active_count


def _hsv_median(
    screenshot: np.ndarray, template: np.ndarray, location: Point, mask: np.ndarray | None
) -> tuple[int, int, int] | None:
    """Median (H, S, V) of the template's visible pixels at `location`; None when the window falls
    off the frame, has no visible pixels or can't be converted. Diagnostics only (stall probe)."""
    x, y = location
    height, width = template.shape[:2]
    roi = screenshot[y : y + height, x : x + width]
    if roi.shape[:2] != (height, width):
        return None
    active = np.ones((height, width), dtype=bool) if mask is None else mask > 0
    if not active.any():
        return None
    try:
        hsv_region = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    except cv2.error as exc:
        logger.debug("HSV median conversion failed: %s", exc)
        return None
    hue, saturation, value = (int(np.median(hsv_region[:, :, c][active])) for c in range(3))
    return hue, saturation, value


def _check_hsv_gate(
    screenshot: np.ndarray,
    template: np.ndarray,
    location: Point,
    mask: np.ndarray | None,
    hsv_gate: HsvGate,
    hsv_frame: np.ndarray | None = None,
) -> bool:
    ratio = _hsv_match_ratio(screenshot, template, location, mask, hsv_gate, hsv_frame)
    return ratio is not None and ratio >= hsv_gate.min_match_ratio


def filter_by_template_consensus(
    candidates: list[MatchCandidate],
    min_matches: int,
    iou_threshold: float = _DEFAULT_NMS_IOU_THRESHOLD,
) -> list[MatchCandidate]:
    """Keeps only spots where at least min_matches DISTINCT templates agree, returning the
    highest-confidence candidate per surviving cluster. This is v2's cross-template agreement
    requirement (verified: used for both box and normal-mode red-icon detection), which v1 lacks —
    it suppresses spots that only one template variant happens to like."""
    if min_matches <= 1:
        return sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True)

    clusters: list[list[MatchCandidate]] = []
    for candidate in sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True):
        for cluster in clusters:
            if cluster[0].bounding_box.iou(candidate.bounding_box) > iou_threshold:
                cluster.append(candidate)
                break
        else:
            clusters.append([candidate])

    return [
        cluster[0]
        for cluster in clusters
        if len({member.template_name for member in cluster}) >= min_matches
    ]


class OpenCvTemplateMatcher:
    def __init__(self, threads: int = 1) -> None:
        self._templates: dict[str, tuple[np.ndarray, np.ndarray | None, _Pattern]] = {}
        # cv2.matchTemplate releases the GIL, so a multi-template scan runs its templates side by
        # side (BoxDetectionConfig.match_threads). 1 = no pool and the old sequential loop. The pool
        # starts its threads on first use and lives as long as the matcher (the whole process).
        self._pool = (
            ThreadPoolExecutor(threads, thread_name_prefix="match") if threads > 1 else None
        )

    def load_template(self, template_path: Path) -> tuple[int, int]:
        raw = cv2.imread(str(template_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise DetectionError(f"Template not found: {template_path}")
        mask = None
        if raw.ndim == 3 and raw.shape[2] == 4:
            alpha = raw[:, :, 3]
            if not np.any(alpha > 0):
                raise DetectionError(f"Template has no visible pixels: {template_path}")
            mask = np.zeros_like(alpha)
            mask[alpha > 0] = 255
        pixels = _as_bgr(raw, str(template_path))
        self._templates[template_path.stem] = pixels, mask, _prepare_pattern(pixels, mask)
        return int(raw.shape[1]), int(raw.shape[0])

    def _lookup(self, template_name: str) -> tuple[np.ndarray, np.ndarray | None, _Pattern]:
        if template_name not in self._templates:
            raise DetectionError(f"Template not loaded: {template_name}")
        return self._templates[template_name]

    def _panel_location(
        self, scores: np.ndarray, offset: Point, name: str, threshold: float,
        original: np.ndarray, centers: BoundingBox, padding: int = 0,
    ) -> Point | None:
        value, _, (dx, dy), _ = cv2.minMaxLoc(scores)
        cutoff = 1.0 - threshold
        if value > cutoff + _PANEL_SCORE_ROUNDOFF:
            return None
        # OpenCV correlation round-off depends on the image extent. Resolve a close threshold
        # decision or competing minima on the original search grid to preserve its chosen box.
        if (abs(value - cutoff) <= _PANEL_SCORE_ROUNDOFF
                or np.count_nonzero(scores <= value + _PANEL_SCORE_ROUNDOFF) > 1):
            match = self.find_template(original, name, threshold, search_region=centers).best
            if match is None:
                return None
            return match.bounding_box.x_min - padding, match.bounding_box.y_min - padding
        return offset[0] + dx, offset[1] + dy

    def find_panel_bounds(
        self, frame: np.ndarray, names: tuple[str, ...], threshold: float,
        centers: BoundingBox, padding: int,
    ) -> BoundingBox | None:
        """Prefer any fully visible panel to a clipped one, in configured template order."""
        if not names:
            return None
        height, width = frame.shape[:2]
        radius = max(max(self._lookup(name)[0].shape[:2]) // 2 for name in names)
        outside = max(0, -centers.x_min, -centers.y_min, centers.x_max - width,
                      centers.y_max - height)
        padding = min(padding, radius + outside)
        extended = cv2.copyMakeBorder(
            _as_bgr(frame, "frame"), padding, padding, padding, padding, cv2.BORDER_CONSTANT,
        )
        region = BoundingBox(centers.x_min + padding, centers.y_min + padding,
                             centers.x_max + padding, centers.y_max + padding)
        clipped = None
        for name in names:
            template, mask, pattern = self._lookup(name)
            h, w = template.shape[:2]
            image, x, y = _search_crop(extended, template.shape[:2], region)
            if image.shape[0] < h or image.shape[1] < w:
                continue
            image, dx, dy = _panel_score_crop(image, template, pattern, threshold)
            if not image.size:
                continue
            scores = _match_template(image, template, mask, name, pattern)
            if scores is None:
                continue
            # Each score denotes the top-left of the original, untrimmed panel template.
            x, y = x + dx - padding, y + dy - padding
            left, top = max(0, -x), max(0, -y)
            right, bottom = width - w - x + 1, height - h - y + 1
            if right > left and bottom > top:
                interior = scores[top:bottom, left:right]
                if interior.size:
                    position = self._panel_location(interior, (x + left, y + top), name,
                                                    threshold, frame, centers)
                    if position is not None:
                        x0, y0 = position
                        return BoundingBox(x0, y0, x0 + w, y0 + h)
            if clipped is None:
                position = self._panel_location(scores, (x, y), name, threshold,
                                                extended, region, padding)
                if position is not None:
                    x0, y0 = position
                    left, top = max(0, x0), max(0, y0)
                    right, bottom = min(width, x0 + w), min(height, y0 + h)
                    if left < right and top < bottom:
                        clipped = BoundingBox(left, top, right, bottom)
        return clipped

    def could_match_large_button(self, frame: np.ndarray, name: str, threshold: float) -> bool:
        """Reject an absent opaque button cheaply. A possible hit still uses the full grid."""
        template, mask, pattern = self._lookup(name)
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or not frame.size or frame.dtype != np.uint8):
            return True  # Let the regular matcher convert or diagnose this input.
        height, width = template.shape[:2]
        rows, cols = frame.shape[:2]
        if rows < height or cols < width:
            return False
        if (template.dtype != np.uint8 or pattern.mask is not None
                or pattern.pixels.shape != template.shape or not 0.9 <= threshold <= 1):
            return True

        stride = 8
        blocks_y, blocks_x = (height - stride + 1) // stride, (width - stride + 1) // stride
        if min(blocks_y, blocks_x) < 2:
            return True
        # Full blocks for every possible placement phase, including the last legal edge.
        means = cv2.boxFilter(template, cv2.CV_32F, (stride, stride), anchor=(0, 0))
        phases = [means[y:y + blocks_y * stride:stride, x:x + blocks_x * stride:stride]
                  for y in range(stride) for x in range(stride)]
        reference = np.ascontiguousarray(phases[(stride // 2) * stride + stride // 2])
        phase_error = max(cv2.norm(reference, phase) for phase in phases)
        error = 1 - threshold + _PANEL_SCORE_ROUNDOFF
        norm_ratio = 1 + error / 2 + np.sqrt(error + error * error / 4)
        # Averaging disjoint 8x8 blocks divides the L2 error bound by 8. Allow the
        # worst alignment shift and two intensity levels for rounding the screen averages.
        limit = (cv2.norm(template) * np.sqrt(error * norm_ratio) / stride
                 + phase_error + 2 * np.sqrt(reference.size)) ** 2
        small = cv2.resize(frame[:rows // stride * stride, :cols // stride * stride],
                           (cols // stride, rows // stride), interpolation=cv2.INTER_AREA)
        scores = cv2.matchTemplate(small.astype(np.float32), reference, cv2.TM_SQDIFF)
        legal_rows = (rows - height + stride - 1) // stride + 1
        legal_cols = (cols - width + stride - 1) // stride + 1
        possible = np.asarray(scores[:legal_rows, :legal_cols] <= limit, dtype=np.uint8)
        _, _, regions, _ = cv2.connectedComponentsWithStats(possible)
        for x, y, w, h, _area in regions[1:]:
            left, top = max(0, (x - 1) * stride + 1), max(0, (y - 1) * stride + 1)
            crop = frame[top:(y + h - 1) * stride + height, left:(x + w - 1) * stride + width]
            exact = _match_template(crop, template, mask, name, pattern)
            if exact is None or cv2.minMaxLoc(exact)[0] <= error:
                return True
        return False

    def button_label_matches(self, frame: np.ndarray, name: str, center: Point) -> bool:
        """Read white lettering against blue, allowing the button outline to anchor off-center."""
        template = self._lookup(name)[0]
        height, width = template.shape[:2]
        half_w, half_h = min(26, width // 2), min(12, height // 2)
        x, y = center
        label = template[height // 2 - half_h:height // 2 + half_h,
                         width // 2 - half_w:width // 2 + half_w, 2]
        nearby = frame[max(0, y - half_h - 8):y + half_h + 8,
                       max(0, x - half_w - 8):x + half_w + 8, 2]
        if (not label.size or nearby.shape[0] < label.shape[0] or nearby.shape[1] < label.shape[1]
                or label.min() == label.max()):
            return False
        scores = cv2.matchTemplate(nearby, label, cv2.TM_CCOEFF_NORMED)
        return float(scores.max()) >= 0.78

    def find_template(
        self,
        frame: np.ndarray,
        template_name: str,
        threshold: float,
        hsv_gate: HsvGate | None = None,
        search_region: BoundingBox | None = None,
    ) -> MatchResult:
        template, mask, pattern = self._lookup(template_name)
        frame = _as_bgr(frame, "frame")
        frame, offset_x, offset_y = _search_crop(frame, template.shape[:2], search_region)
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return MatchResult(found=False, best=None)
        result = _match_template(frame, template, mask, template_name, pattern)
        if result is None:
            return MatchResult(found=False, best=None)
        min_value, _, min_location, _ = cv2.minMaxLoc(result)
        confidence = float(1.0 - min_value)
        if not np.isfinite(confidence) or confidence < threshold:
            return MatchResult(found=False, best=None)
        location = (int(min_location[0]), int(min_location[1]))
        if hsv_gate is not None and not _check_hsv_gate(frame, template, location, mask, hsv_gate):
            return MatchResult(found=False, best=None)
        height, width = template.shape[:2]
        location = (location[0] + offset_x, location[1] + offset_y)
        center = (location[0] + width // 2, location[1] + height // 2)
        box = BoundingBox(location[0], location[1], location[0] + width, location[1] + height)
        candidate = MatchCandidate(template_name, confidence, center, box)
        return MatchResult(found=True, best=candidate)

    def explain_template(
        self, frame: np.ndarray, template_name: str, hsv_gate: HsvGate | None = None
    ) -> TemplateExplanation | None:
        """The single best raw match of a template with no threshold or gate applied, plus how
        much of it sits inside `hsv_gate` — what the detector saw when it reported no match.
        Diagnostics only (the stall probe); never used to decide a click."""
        template, mask, pattern = self._lookup(template_name)
        frame = _as_bgr(frame, "frame")
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return None
        result = _match_template(frame, template, mask, template_name, pattern)
        if result is None:
            return None
        min_value, _, min_location, _ = cv2.minMaxLoc(result)
        confidence = float(1.0 - min_value)
        if not np.isfinite(confidence):
            return None
        location = (int(min_location[0]), int(min_location[1]))
        ratio = (
            None
            if hsv_gate is None
            else _hsv_match_ratio(frame, template, location, mask, hsv_gate)
        )
        height, width = template.shape[:2]
        center = (location[0] + width // 2, location[1] + height // 2)
        median = _hsv_median(frame, template, location, mask)
        return TemplateExplanation(template_name, confidence, center, ratio, median)

    def find_template_candidates(
        self,
        frame: np.ndarray,
        template_name: str,
        threshold: float,
        min_distance: int = 15,
        hsv_gate: HsvGate | None = None,
        hsv_frame: np.ndarray | None = None,
        search_region: BoundingBox | None = None,
        hsv_origin: Point = (0, 0),
        *, gate_mask: np.ndarray | None = None, gate_integral: np.ndarray | None = None,
    ) -> list[MatchCandidate]:
        template, mask, pattern = self._lookup(template_name)
        if not (isinstance(frame, np.ndarray) and frame.ndim == 2 and frame.size
                and pattern.gray is not None and hsv_gate is None):
            frame = _as_bgr(frame, "frame")
        frame, offset_x, offset_y = _search_crop(frame, template.shape[:2], search_region)
        x, y = offset_x - hsv_origin[0], offset_y - hsv_origin[1]
        if hsv_frame is not None:
            hsv_frame = hsv_frame[y:y + frame.shape[0], x:x + frame.shape[1]]
        if gate_mask is not None:
            gate_mask = gate_mask[y:y + frame.shape[0], x:x + frame.shape[1]]
        if gate_integral is not None:
            gate_integral = gate_integral[y:y + frame.shape[0] + 1, x:x + frame.shape[1] + 1]
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return []
        original = frame, offset_x, offset_y
        screened = min(frame.shape[:2]) >= 96 and 0 < threshold <= 1
        if (hsv_gate is None and pattern.header_mean is not None and frame.ndim == 3
                and screened):
            frame, dx, dy = _panel_score_crop(frame, template, pattern, threshold)
            if not frame.size:
                return []
            offset_x += dx
            offset_y += dy
        if hsv_gate is not None and screened:
            if gate_mask is None:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if hsv_frame is None else hsv_frame
                gate_mask = hsv_ranges_mask(hsv, hsv_gate.ranges)
            if gate_integral is None:
                gate_integral = cv2.integral(gate_mask >> 7, sdepth=cv2.CV_32S)
            result = _color_screened_scores(frame, template, mask, pattern, template_name,
                                            threshold, min_distance, gate_integral,
                                            hsv_gate.min_match_ratio)
        else:
            result = _match_template(frame, template, mask, template_name, pattern)
        if result is None:
            return []
        height, width = template.shape[:2]
        candidates: list[MatchCandidate] = []
        cutoff = 1 - threshold
        positions = _local_minima_candidates(result, cutoff, min_distance)
        if screened and (hsv_gate is not None or frame is not original[0]):
            # OpenCV DFT rounding depends on crop size. Resolve threshold and ordering ties
            # on the original score grid before choosing a position or confidence.
            ordered = sorted(float(result[y, x]) for x, y in positions)
            if (np.any(np.abs(result - cutoff) <= _PANEL_SCORE_ROUNDOFF)
                    or any(b - a <= _PANEL_SCORE_ROUNDOFF for a, b in pairwise(ordered))):
                frame, offset_x, offset_y = original
                result = _match_template(frame, template, mask, template_name, pattern)
                if result is None:
                    return []
                positions = _local_minima_candidates(result, cutoff, min_distance)
        for x, y in positions:
            confidence = float(1.0 - result[y, x])
            if not np.isfinite(confidence):
                continue
            if hsv_gate is not None:
                if gate_mask is None:
                    if not _check_hsv_gate(frame, template, (x, y), mask, hsv_gate, hsv_frame):
                        continue
                else:
                    patch = gate_mask[y:y + height, x:x + width]
                    matched = cv2.countNonZero(patch if mask is None else cv2.bitwise_and(
                        patch, patch, mask=mask,
                    ))
                    if matched / pattern.active_pixels < hsv_gate.min_match_ratio:
                        continue
            x, y = x + offset_x, y + offset_y
            center = (x + width // 2, y + height // 2)
            box = BoundingBox(x, y, x + width, y + height)
            candidates.append(MatchCandidate(template_name, confidence, center, box))
        candidates.sort(key=lambda candidate: candidate.confidence, reverse=True)
        return candidates

    def find_candidates_across_templates(
        self,
        frame: np.ndarray,
        template_names: tuple[str, ...],
        threshold: float,
        min_distance: int,
        hsv_gate: HsvGate | None,
        *,
        search_region: BoundingBox | None = None,
    ) -> list[MatchCandidate]:
        """Convert the frame to HSV once when gating, and reuse it across templates."""
        if not (isinstance(frame, np.ndarray) and frame.ndim == 2 and frame.size
                and hsv_gate is None):
            frame = _as_bgr(frame, "frame")
        colors = integral = None
        hsv_origin = (0, 0)
        if hsv_gate is not None and template_names:
            pixels = frame
            if search_region is not None:
                sizes = [self._lookup(name)[0].shape for name in template_names]
                support = (max(s[0] for s in sizes), max(s[1] for s in sizes))
                pixels, x, y = _search_crop(frame, support, search_region)
                if not pixels.size:
                    return []
                hsv_origin = (x, y)
            colors = hsv_ranges_mask(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV), hsv_gate.ranges)
            if min(pixels.shape[:2]) >= 96:
                integral = cv2.integral(colors >> 7, sdepth=cv2.CV_32S)

        def one(name: str) -> list[MatchCandidate]:
            return self.find_template_candidates(
                frame, name, threshold, min_distance, hsv_gate, gate_mask=colors,
                search_region=search_region, hsv_origin=hsv_origin, gate_integral=integral,
            )

        return self._collect_candidates(template_names, one)

    def color_gate_at(
        self, frame: np.ndarray, name: str, center: Point, gate: HsvGate,
    ) -> bool:
        template, mask, _ = self._lookup(name)
        height, width = template.shape[:2]
        x, y = center[0] - width // 2, center[1] - height // 2
        return x >= 0 and y >= 0 and _check_hsv_gate(frame, template, (x, y), mask, gate)

    def find_box_candidates(
        self, frame: np.ndarray, names: tuple[str, ...], threshold: float, min_distance: int,
        gate: HsvGate, overlapping: BoundingBox | None, *, include_lids: bool = False,
    ) -> list[MatchCandidate]:
        pixels = _as_bgr(frame, "frame")
        colors = hsv_ranges_mask(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV), gate.ranges)
        integral = cv2.integral(colors >> 7, sdepth=cv2.CV_32S)
        ratio = gate.min_match_ratio
        minimum_color = min(ratio, max(0.23, ratio - _LID_COLOR_MARGIN)) if include_lids else ratio
        if overlapping is not None and not any(
            _possible_box_color(integral, template.shape[:2], pattern, minimum_color,
                                overlapping) for template, _, pattern in map(self._lookup, names)
        ):
            return []

        small = None
        if include_lids and min(pixels.shape[:2]) >= 32 and pixels.dtype == np.uint8:
            small = cv2.resize(cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5,
                               interpolation=cv2.INTER_AREA)

        def one(name: str) -> list[MatchCandidate]:
            found = self.find_template_candidates(pixels, name, threshold, min_distance,
                                                  gate, gate_mask=colors, gate_integral=integral)
            if small is not None and name in ("box1", "box4"):
                template, _, pattern = self._lookup(name)
                if pattern.active_pixels == template.shape[0] * template.shape[1]:
                    found.extend(_crate_lid_candidates(pixels, small, template, name, threshold,
                                                       ratio, integral))
            return found

        return self._collect_candidates(names, one)

    def _collect_candidates(
        self, template_names: tuple[str, ...], one: Callable[[str], list[MatchCandidate]],
    ) -> list[MatchCandidate]:
        # map() yields in template order and re-raises a worker's exception here, so the result and
        # the failure behaviour are exactly those of the sequential loop.
        per_template = (
            list(self._pool.map(one, template_names))
            if self._pool is not None and len(template_names) > 1
            else [one(name) for name in template_names]
        )
        return [candidate for found in per_template for candidate in found]

    def suppress_overlaps(
        self, candidates: list[MatchCandidate], iou_threshold: float = _DEFAULT_NMS_IOU_THRESHOLD
    ) -> list[MatchCandidate]:
        if not candidates:
            return []
        ordered = sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True)
        kept: list[MatchCandidate] = []
        for candidate in ordered:
            if not any(
                candidate.bounding_box.iou(existing.bounding_box) > iou_threshold
                for existing in kept
            ):
                kept.append(candidate)
        return kept
