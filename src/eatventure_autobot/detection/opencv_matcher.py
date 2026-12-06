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
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from eatventure_autobot.domain.errors import DetectionError
from eatventure_autobot.domain.types import (
    BoundingBox,
    HsvGate,
    HsvRange,
    MatchCandidate,
    MatchResult,
    Point,
    TemplateExplanation,
)

logger = logging.getLogger(__name__)

_DEFAULT_NMS_IOU_THRESHOLD = 0.20
# Cropped and full-frame OpenCV correlations can differ slightly in float32.
_SQDIFF_ROUNDOFF = 1e-4
# Near-full rectangles added a second large correlation on recorded Open hits.
_MAX_PREFILTER_CROP_SHARE = 0.85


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
    frame: np.ndarray, template: np.ndarray, region: BoundingBox | None
) -> tuple[np.ndarray, int, int]:
    """Bound candidate centers (half-open), retaining the whole template at frame edges."""
    if region is None:
        return frame, 0, 0
    height, width = template.shape[:2]
    left = max(0, region.x_min - width // 2)
    top = max(0, region.y_min - height // 2)
    right = min(frame.shape[1], region.x_max + width - width // 2 - 1)
    bottom = min(frame.shape[0], region.y_max + height - height // 2 - 1)
    if region.area() == 0 or right <= left or bottom <= top:
        return frame[:0, :0], left, top
    return frame[top:bottom, left:right], left, top


def _match_template(
    screenshot: np.ndarray, template: np.ndarray, mask: np.ndarray | None, template_name: str
) -> np.ndarray | None:
    match_mask = (None if mask is not None and mask.dtype == np.uint8 and np.all(mask)
                  else mask)
    try:
        if (match_mask is not None and match_mask.ndim == 2
                and match_mask.dtype == np.uint8):
            left, top, width, height = cv2.boundingRect(match_mask)
            if width and height:
                frame_height, frame_width = screenshot.shape[:2]
                template_height, template_width = template.shape[:2]
                # Keep the original placement grid while removing zero-mask borders.
                screenshot = screenshot[
                    top:frame_height - template_height + top + height,
                    left:frame_width - template_width + left + width,
                ]
                template = template[top:top + height, left:left + width]
                match_mask = match_mask[top:top + height, left:left + width]
                match_mask = None if np.all(match_mask) else match_mask
        # Identical channels repeat the same normalized score; preserve genuine colour inputs.
        if (screenshot.ndim == template.ndim == 3
                and screenshot.shape[2] == template.shape[2] == 3
                and (match_mask is None or match_mask.ndim == 2)
                and all(np.array_equal(image[..., 0], image[..., channel])
                        for image in (screenshot, template) for channel in (1, 2))):
            screenshot = np.ascontiguousarray(screenshot[..., 0])
            template = np.ascontiguousarray(template[..., 0])
        result = cv2.matchTemplate(screenshot, template, cv2.TM_SQDIFF_NORMED, mask=match_mask)
    except cv2.error as exc:
        logger.warning("[%s] Template matching failed: %s", template_name, exc)
        return None
    if result.size == 0:
        return None
    np.nan_to_num(result, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
    np.clip(result, 0.0, 1.0, out=result)
    return result


def _red_channel_rules_out(
    frame: np.ndarray, template: np.ndarray, mask: np.ndarray | None,
    threshold: float, template_name: str,
) -> bool:
    """Only reject. A tentative match still needs the full colour grid for scores and ties."""
    if (frame.dtype != np.uint8 or template.dtype != np.uint8 or not 0 < threshold <= 1
            or (mask is not None and (mask.ndim != 2 or mask.dtype != np.uint8
                                      or not np.all(mask)))):
        return False
    height, width = template.shape[:2]
    # SSD_red <= SSD_BGR. The normalized colour denominator is ||T|| * ||window||,
    # and no uint8 window can have a norm above 255 * sqrt(number of channel values).
    window_norm_max = 255 * math.sqrt(template.size)
    template_norm = cv2.norm(template, cv2.NORM_L2)
    if not template_norm:
        return False
    limit = (1 - threshold) * template_norm * window_norm_max
    rounding = _SQDIFF_ROUNDOFF * window_norm_max**2
    try:
        errors = cv2.matchTemplate(cv2.extractChannel(frame, 2), cv2.extractChannel(template, 2),
                                   cv2.TM_SQDIFF)
        left, top, span_x, span_y = cv2.boundingRect((errors <= limit + rounding).astype(np.uint8))
    except cv2.error:
        return False
    if not span_x:
        return True
    crop = frame[top:top + span_y + height - 1, left:left + span_x + width - 1]
    if crop.size >= _MAX_PREFILTER_CROP_SHARE * frame.size:
        return False
    scores = _match_template(crop, template, mask, template_name)
    # A passing normalized SSD is <= 1, so ||window|| > ||T||/3 by the reverse triangle
    # inequality. Scale the rounding allowance to this lower denominator for dim templates.
    normalized_rounding = 3 * rounding / template_norm**2
    return scores is not None and float(scores.min()) > 1 - threshold + normalized_rounding


def _local_minima_candidates(
    result: np.ndarray, max_score: float, min_distance: int
) -> list[Point]:
    if result.size == 0 or result.ndim != 2:
        return []
    window = max(3, min(int(result.shape[0]), int(result.shape[1]), max(3, min_distance)))
    if window % 2 == 0:
        window = max(3, window - 1)
    kernel = np.ones((window, window), dtype=np.float32)
    local_min = cv2.erode(result, kernel)
    candidate_mask = (result <= max_score) & (result <= local_min + 1e-6)
    if not np.any(candidate_mask):
        return []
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
        self._templates: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        # cv2.matchTemplate releases the GIL, so a multi-template scan runs its templates side by
        # side (BoxDetectionConfig.match_threads). 1 = no pool and the old sequential loop. The pool
        # starts its threads on first use and lives as long as the matcher (the whole process).
        self._pool = (
            ThreadPoolExecutor(threads, thread_name_prefix="match") if threads > 1 else None
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()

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
        self._templates[template_path.stem] = (_as_bgr(raw, str(template_path)), mask)
        return int(raw.shape[1]), int(raw.shape[0])

    def register_visible_crop(self, template_name: str) -> tuple[str, Point, tuple[int, int]]:
        """Register `template_name` cut to the bounding box of its visible (mask) pixels, as
        `<name>:visible`. A match of the cut scores what the whole template scores at the same
        placement, to rounding (_match_template drops zero-mask borders the same way), but the cut
        can be placed where the whole template's transparent border would hang outside the frame."""
        template, mask = self._lookup(template_name)
        height, width = template.shape[:2]
        left, top = 0, 0
        if mask is not None:
            left, top, width, height = cv2.boundingRect(mask)
            mask = np.ascontiguousarray(mask[top:top + height, left:left + width])
        crop_name = f"{template_name}:visible"
        crop = np.ascontiguousarray(template[top:top + height, left:left + width])
        self._templates[crop_name] = (crop, mask)
        return crop_name, (left, top), (width, height)

    def _lookup(self, template_name: str) -> tuple[np.ndarray, np.ndarray | None]:
        if template_name not in self._templates:
            raise DetectionError(f"Template not loaded: {template_name}")
        return self._templates[template_name]

    def find_template(
        self,
        frame: np.ndarray,
        template_name: str,
        threshold: float,
        hsv_gate: HsvGate | None = None,
        search_region: BoundingBox | None = None,
        *, reject_by_red: bool = False,
    ) -> MatchResult:
        template, mask = self._lookup(template_name)
        frame = _as_bgr(frame, "frame")
        frame, offset_x, offset_y = _search_crop(frame, template, search_region)
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return MatchResult(found=False, best=None)
        if reject_by_red and _red_channel_rules_out(
            frame, template, mask, threshold, template_name,
        ):
            return MatchResult(found=False, best=None)
        result = _match_template(frame, template, mask, template_name)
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
        template, mask = self._lookup(template_name)
        frame = _as_bgr(frame, "frame")
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return None
        result = _match_template(frame, template, mask, template_name)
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
    ) -> list[MatchCandidate]:
        template, mask = self._lookup(template_name)
        frame = _as_bgr(frame, "frame")
        frame, offset_x, offset_y = _search_crop(frame, template, search_region)
        if hsv_frame is not None:
            hsv_frame = hsv_frame[
                offset_y : offset_y + frame.shape[0], offset_x : offset_x + frame.shape[1]
            ]
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return []
        result = _match_template(frame, template, mask, template_name)
        if result is None:
            return []
        height, width = template.shape[:2]
        candidates: list[MatchCandidate] = []
        for x, y in _local_minima_candidates(result, 1.0 - threshold, min_distance):
            confidence = float(1.0 - result[y, x])
            if not np.isfinite(confidence):
                continue
            if hsv_gate is not None and not _check_hsv_gate(
                frame, template, (x, y), mask, hsv_gate, hsv_frame=hsv_frame
            ):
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
        reject_empty_hsv: bool = False,
    ) -> list[MatchCandidate]:
        """Convert the frame to HSV once when gating, and reuse it across templates."""
        frame_bgr = _as_bgr(frame, "frame")
        hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV) if hsv_gate is not None else None
        if (reject_empty_hsv and hsv_frame is not None and hsv_gate is not None
                and not self._hsv_window_possible(hsv_frame, template_names, hsv_gate)):
            return []

        def one(name: str) -> list[MatchCandidate]:
            return self.find_template_candidates(
                frame_bgr, name, threshold, min_distance, hsv_gate, hsv_frame=hsv_frame,
                search_region=search_region,
            )

        # map() yields in template order and re-raises a worker's exception here, so the result and
        # the failure behaviour are exactly those of the sequential loop.
        per_template = (
            list(self._pool.map(one, template_names))
            if self._pool is not None and len(template_names) > 1
            else [one(name) for name in template_names]
        )
        return [candidate for found in per_template for candidate in found]

    def _hsv_window_possible(
        self, hsv: np.ndarray, names: tuple[str, ...], gate: HsvGate,
    ) -> bool:
        """A crate needs the gate's pixel share even inside its own, smaller visible mask."""
        width = height = 0
        visible_counts: list[int] = []
        for name in names:
            template, mask = self._lookup(name)
            rows, cols = template.shape[:2]
            if rows <= hsv.shape[0] and cols <= hsv.shape[1]:
                height, width = max(height, rows), max(width, cols)
                visible_counts.append(rows * cols if mask is None else cv2.countNonZero(mask))
        if not visible_counts:
            return False
        pixels = hsv_ranges_mask(hsv, gate.ranges)
        pixels //= 255
        # Zero padding at right/bottom also covers smaller templates flush against either edge.
        counts = cv2.boxFilter(pixels, cv2.CV_32S, (width, height), anchor=(0, 0),
                               normalize=False, borderType=cv2.BORDER_CONSTANT)
        return float(counts.max()) / min(visible_counts) >= gate.min_match_ratio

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
