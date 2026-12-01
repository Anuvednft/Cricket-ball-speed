"""
Candidate Filter: hard rejection of invalid ball candidates before tracking (Phase 1B).

Two independent stages:
1. GeometricCandidateFilter - per-box rules (coordinates, tile-sized, size, aspect ratio).
   Detector confidence is deliberately ignored: no score can override a geometric rejection.
2. StaticBackgroundFilter - causal temporal rule that rejects a candidate which stays at the
   same pixel position for a long time away from the bowler.

Passing these filters does NOT mean a candidate is a verified cricket ball.

Pixel limits are absolute values in original-frame pixels. They depend on resolution, lens and
camera position, so they are configurable (config/model_config.yaml -> inference.candidate_filter).
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .ball_observations import BallObservation

INVALID_COORDINATES = "INVALID_COORDINATES"
TILE_SIZED_FALSE_POSITIVE = "TILE_SIZED_FALSE_POSITIVE"
OVERSIZED_BBOX = "OVERSIZED_BBOX"
UNDERSIZED_BBOX = "UNDERSIZED_BBOX"
INVALID_ASPECT_RATIO = "INVALID_ASPECT_RATIO"
STATIC_BACKGROUND = "STATIC_BACKGROUND"

REJECTION_REASONS = (
    INVALID_COORDINATES,
    TILE_SIZED_FALSE_POSITIVE,
    OVERSIZED_BBOX,
    UNDERSIZED_BBOX,
    INVALID_ASPECT_RATIO,
    STATIC_BACKGROUND,
)


class GeometricCandidateFilter:
    """
    Hard geometric gate. Each rejected box gets exactly one primary reason, checked in the
    order of REJECTION_REASONS.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_diameter_px: float = 2.5,
        max_diameter_px: float = 90.0,
        max_box_side_px: float = 150.0,
        max_aspect_ratio: float = 3.2,
        tile_sized_ratio: float = 0.75,
    ):
        """
        Args:
            enabled: False disables size/aspect/tile rules. Coordinate validity is always enforced.
            min_diameter_px / max_diameter_px: limits on the mean of box width and height.
            max_box_side_px: limit on the longer side, so a motion-blurred streak is allowed
                to be longer than it is wide without allowing unbounded boxes.
            max_aspect_ratio: longer side / shorter side.
            tile_sized_ratio: a box spanning at least this fraction of the tile width or height
                is treated as a whole-tile false positive.
        """
        self.enabled = bool(enabled)
        self.min_diameter_px = float(min_diameter_px)
        self.max_diameter_px = float(max_diameter_px)
        self.max_box_side_px = float(max_box_side_px)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self.tile_sized_ratio = float(tile_sized_ratio)

    def rejection_reason(
        self,
        bbox: List[float],
        frame_width: int,
        frame_height: int,
        tile_size: Optional[Tuple[int, int]] = None,
    ) -> Optional[str]:
        """Returns the rejection reason for a [x1, y1, x2, y2] box, or None if it passes."""
        if len(bbox) != 4 or not all(math.isfinite(float(c)) for c in bbox):
            return INVALID_COORDINATES

        x1, y1, x2, y2 = (float(c) for c in bbox)
        width, height = x2 - x1, y2 - y1
        if width <= 0.0 or height <= 0.0:
            return INVALID_COORDINATES
        if x2 <= 0.0 or y2 <= 0.0 or x1 >= frame_width or y1 >= frame_height:
            return INVALID_COORDINATES

        if not self.enabled:
            return None

        if tile_size is not None:
            tile_w, tile_h = tile_size
            if width >= self.tile_sized_ratio * tile_w or height >= self.tile_sized_ratio * tile_h:
                return TILE_SIZED_FALSE_POSITIVE

        diameter = (width + height) / 2.0
        if diameter > self.max_diameter_px or max(width, height) > self.max_box_side_px:
            return OVERSIZED_BBOX
        if diameter < self.min_diameter_px:
            return UNDERSIZED_BBOX
        if max(width, height) / min(width, height) > self.max_aspect_ratio:
            return INVALID_ASPECT_RATIO
        return None

    def split(
        self,
        candidates: List[BallObservation],
        frame_width: int,
        frame_height: int,
        tile_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[BallObservation], List[BallObservation]]:
        """Marks each candidate ACCEPTED or REJECTED and returns (accepted, rejected)."""
        accepted: List[BallObservation] = []
        rejected: List[BallObservation] = []
        for cand in candidates:
            reason = self.rejection_reason(cand.bbox, frame_width, frame_height, tile_size)
            if reason is None:
                cand.mark_accepted()
                accepted.append(cand)
            else:
                cand.mark_rejected(reason)
                rejected.append(cand)
        return accepted, rejected

    def thresholds(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_diameter_px": self.min_diameter_px,
            "max_diameter_px": self.max_diameter_px,
            "max_box_side_px": self.max_box_side_px,
            "max_aspect_ratio": self.max_aspect_ratio,
            "tile_sized_ratio": self.tile_sized_ratio,
        }


@dataclass
class _Anchor:
    center: Tuple[float, float]     # first position seen; never moved, so slow drift escapes it
    diameter: float
    first_ts: float
    last_ts: float
    hits: int = 1
    last_frame: int = -1


class StaticBackgroundFilter:
    """
    Rejects candidates that remain at one image position.

    Conservative by design:
    - A rejection needs both min_hits observations and min_duration_sec.
    - Candidates inside the (expanded) bowler box are never counted or rejected, so a ball held
      still in the bowler's hand before release survives.
    - The match radius is small. A moving camera therefore causes fewer rejections, not more.
    - Causal: the first occurrences of a static object pass until the evidence is sufficient.
    """

    def __init__(
        self,
        enabled: bool = True,
        radius_px: float = 4.0,
        radius_diameter_ratio: float = 0.15,
        max_size_ratio: float = 1.5,
        min_hits: int = 8,
        min_duration_sec: float = 0.5,
        max_gap_sec: float = 0.5,
        bowler_margin_ratio: float = 0.20,
    ):
        self.enabled = bool(enabled)
        self.radius_px = float(radius_px)
        self.radius_diameter_ratio = float(radius_diameter_ratio)
        self.max_size_ratio = float(max_size_ratio)
        self.min_hits = int(min_hits)
        self.min_duration_sec = float(min_duration_sec)
        self.max_gap_sec = float(max_gap_sec)
        self.bowler_margin_ratio = float(bowler_margin_ratio)
        self._anchors: List[_Anchor] = []

    def _near_bowler(self, cand: BallObservation, bowler_bbox: Optional[List[float]]) -> bool:
        if bowler_bbox is None:
            return False
        x1, y1, x2, y2 = bowler_bbox
        mx = (x2 - x1) * self.bowler_margin_ratio
        my = (y2 - y1) * self.bowler_margin_ratio
        cx, cy = cand.center
        return (x1 - mx) <= cx <= (x2 + mx) and (y1 - my) <= cy <= (y2 + my)

    def _match(self, cand: BallObservation) -> Optional[_Anchor]:
        diameter = max(0.1, cand.apparent_diameter_px)
        for anchor in self._anchors:
            radius = max(self.radius_px, self.radius_diameter_ratio * anchor.diameter)
            if math.hypot(cand.center[0] - anchor.center[0], cand.center[1] - anchor.center[1]) > radius:
                continue
            if max(diameter, anchor.diameter) / min(diameter, anchor.diameter) > self.max_size_ratio:
                continue
            return anchor
        return None

    def split(
        self,
        candidates: List[BallObservation],
        frame_idx: int,
        timestamp_sec: float,
        bowler_bbox: Optional[List[float]] = None,
    ) -> Tuple[List[BallObservation], List[BallObservation]]:
        """Marks static candidates REJECTED and returns (accepted, rejected)."""
        if not self.enabled:
            return list(candidates), []

        self._anchors = [a for a in self._anchors if timestamp_sec - a.last_ts <= self.max_gap_sec]

        accepted: List[BallObservation] = []
        rejected: List[BallObservation] = []
        for cand in candidates:
            if self._near_bowler(cand, bowler_bbox):
                accepted.append(cand)
                continue

            anchor = self._match(cand)
            if anchor is None:
                self._anchors.append(_Anchor(
                    center=(cand.center[0], cand.center[1]),
                    diameter=max(0.1, cand.apparent_diameter_px),
                    first_ts=timestamp_sec,
                    last_ts=timestamp_sec,
                    last_frame=frame_idx,
                ))
                accepted.append(cand)
                continue

            if anchor.last_frame != frame_idx:
                anchor.hits += 1
                anchor.last_frame = frame_idx
            anchor.last_ts = timestamp_sec

            # 1e-6 absorbs floating point error in timestamp subtraction
            if anchor.hits >= self.min_hits and (timestamp_sec - anchor.first_ts) >= self.min_duration_sec - 1e-6:
                cand.mark_rejected(STATIC_BACKGROUND)
                rejected.append(cand)
            else:
                accepted.append(cand)
        return accepted, rejected

    def thresholds(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "radius_px": self.radius_px,
            "radius_diameter_ratio": self.radius_diameter_ratio,
            "max_size_ratio": self.max_size_ratio,
            "min_hits": self.min_hits,
            "min_duration_sec": self.min_duration_sec,
            "max_gap_sec": self.max_gap_sec,
            "bowler_margin_ratio": self.bowler_margin_ratio,
        }
