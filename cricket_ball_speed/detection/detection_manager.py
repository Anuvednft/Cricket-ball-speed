"""
Detection Manager: Coordinates multi-model AI inference across video frames.
Orchestrates ball detection (full-frame & tiled), bowler tracking, stumps checks,
and maintains complete audit trails for raw candidates and detection sources.

Enforces critical constraints:
1. Low-confidence ball candidates are preserved for temporal trajectory verification.
2. Bowler bounding box is strictly body-level, never confused with release hand landmark.
3. Stumps detection is read-only and never mutates manual 8-point calibration.
"""

from typing import Dict, List, Any, Optional, Tuple
import logging
import cv2
import numpy as np

from ball_processing.ball_observations import BallObservation
from ball_processing.candidate_filter import StaticBackgroundFilter, REJECTION_REASONS, STATIC_BACKGROUND
from .ball_detector import BallDetector
from .tiled_inference import compute_iou
from .bowler_detector import BowlerDetector, BowlerObservation
from .stumps_detector import StumpsDetector, StumpsObservation
from .pitch_detector import PitchDetector
from .model_validator import ModelValidator, ValidationReport

logger = logging.getLogger("CricketBallSpeed.DetectionManager")


class DetectionManager:
    """
    Central coordinator for model inferences.
    Maintains raw candidate histories and provides structured access to observations.
    """

    def __init__(
        self,
        ball_detector: BallDetector,
        bowler_detector: Optional[BowlerDetector] = None,
        stumps_detector: Optional[StumpsDetector] = None,
        pitch_detector: Optional[PitchDetector] = None,
        stumps_interval: int = 10,
        bowler_interval: int = 1,
        static_filter: Optional[StaticBackgroundFilter] = None
    ):
        self.ball_detector = ball_detector
        self.bowler_detector = bowler_detector
        self.stumps_detector = stumps_detector
        self.pitch_detector = pitch_detector
        self.stumps_interval = stumps_interval
        self.bowler_interval = max(1, bowler_interval)
        self._last_bowler: Optional[BowlerObservation] = None
        self.static_filter = static_filter or StaticBackgroundFilter()
        self._ball_inference_ms: List[float] = []
        self._tile_counts: List[int] = []

        # Structured historical stores
        self.raw_ball_observations: Dict[int, List[BallObservation]] = {}
        self.merged_ball_observations: Dict[int, List[BallObservation]] = {}
        self.bowler_observations: Dict[int, BowlerObservation] = {}
        self.stumps_observations: Dict[int, List[StumpsObservation]] = {}
        self.pitch_observations: Dict[int, Dict[str, Any]] = {}

    def validate_system_models(self, raise_on_error: bool = False) -> ValidationReport:
        """Validates all configured models and reported devices."""
        paths = {
            "ball": self.ball_detector.model_path,
            "bowler": self.bowler_detector.model_path if self.bowler_detector else "",
            "stumps": self.stumps_detector.model_path if self.stumps_detector else "",
            "pitch": self.pitch_detector.model_path if self.pitch_detector else ""
        }
        return ModelValidator.validate_models(
            model_paths=paths,
            requested_device=self.ball_detector.device,
            raise_on_error=raise_on_error
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float
    ) -> Dict[str, Any]:
        """
        Executes detector pipeline on a single frame.
        Preserves all raw detections, source tags, and coordinates.
        """
        # 1. Ball candidates (full frame + overlapping tiles)
        merged_balls = self.ball_detector.detect(frame_bgr, frame_idx, timestamp_sec)
        raw_balls = list(self.ball_detector.last_raw_candidates)

        self.raw_ball_observations[frame_idx] = raw_balls
        diag = self.ball_detector.last_diagnostics
        if diag.get("frame_index") == frame_idx:
            self._ball_inference_ms.append(diag["inference_ms"])
            self._tile_counts.append(diag["tile_count"])

        # 2. Bowler candidate
        bowler_cand: Optional[BowlerObservation] = None
        if self.bowler_detector is not None:
            if self.bowler_interval <= 1 or (frame_idx % self.bowler_interval == 0) or (self._last_bowler is None):
                bowler_cand = self.bowler_detector.detect(frame_bgr, frame_idx, timestamp_sec)
                self._last_bowler = bowler_cand
            else:
                bowler_cand = self._last_bowler

            if bowler_cand is not None:
                # Enforce boundary: never hand landmark
                assert bowler_cand.is_hand_landmark is False, (
                    "BowlerDetector output must have is_hand_landmark=False."
                )
                self.bowler_observations[frame_idx] = bowler_cand

        # Static background rejection (needs the bowler box to protect a ball held in hand)
        merged_balls, static_balls = self.static_filter.split(
            merged_balls, frame_idx, timestamp_sec,
            bowler_bbox=bowler_cand.bbox if bowler_cand is not None else None
        )
        # Mark the overlapping-tile duplicates of a static object in the raw audit trail too
        for static in static_balls:
            for raw in raw_balls:
                if raw.acceptance_status != "REJECTED" and compute_iou(raw.bbox, static.bbox) > self.ball_detector.nms_iou:
                    raw.mark_rejected(STATIC_BACKGROUND)

        # Only candidates that passed every rejection stage are exposed to tracking/speed code
        self.merged_ball_observations[frame_idx] = merged_balls

        # 3. Stumps candidate (periodic check for scene drift)
        stumps_cands: List[StumpsObservation] = []
        if self.stumps_detector is not None and (frame_idx % self.stumps_interval == 0 or frame_idx == 0):
            stumps_cands = self.stumps_detector.detect(frame_bgr, frame_idx, timestamp_sec)
            if stumps_cands:
                self.stumps_observations[frame_idx] = stumps_cands

        # 4. Optional pitch detector
        pitch_cand: Optional[Dict[str, Any]] = None
        if self.pitch_detector is not None and frame_idx == 0:
            pitch_cand = self.pitch_detector.detect(frame_bgr, frame_idx)
            if pitch_cand:
                self.pitch_observations[frame_idx] = pitch_cand

        return {
            "frame_idx": frame_idx,
            "timestamp_sec": timestamp_sec,
            "ball_candidates": merged_balls,
            "raw_ball_candidates": raw_balls,
            "bowler": bowler_cand,
            "stumps": stumps_cands,
            "pitch": pitch_cand
        }

    def get_all_ball_observations(self, include_raw: bool = False) -> List[BallObservation]:
        """Returns flattened list of all ball observations (merged or raw)."""
        source_dict = self.raw_ball_observations if include_raw else self.merged_ball_observations
        all_obs: List[BallObservation] = []
        for frame_idx in sorted(source_dict.keys()):
            all_obs.extend(source_dict[frame_idx])
        return all_obs

    def get_candidate_diagnostics(self) -> Dict[str, Any]:
        """
        Candidate filtering audit for the JSON report. Counts refer to raw detector boxes
        (before cross-tile NMS). "Accepted" means the box passed the filters; it does not
        mean it was verified to be a cricket ball.
        """
        raw = self.get_all_ball_observations(include_raw=True)
        by_reason = {reason: 0 for reason in REJECTION_REASONS}
        for obs in raw:
            if obs.acceptance_status == "REJECTED":
                by_reason[obs.rejection_reason] = by_reason.get(obs.rejection_reason, 0) + 1
        rejected = sum(by_reason.values())
        det = self.ball_detector
        ms = self._ball_inference_ms
        return {
            "frames_processed": len(self.raw_ball_observations),
            "total_raw_candidates": len(raw),
            "accepted_raw_candidates": len(raw) - rejected,
            "rejected_raw_candidates": rejected,
            "accepted_after_nms": sum(len(v) for v in self.merged_ball_observations.values()),
            "rejected_by_reason": by_reason,
            "ground_truth_verified": False,
            "model": {
                "path": det.model_path,
                "framework": det._framework,
                "classes": {str(k): v for k, v in det.all_classes.items()},
                "target_class_ids": list(det.target_classes),
                "device": det.device,
                "inference_input_size": list(det.input_size),
            },
            "tiling": {
                "enabled": det.use_tiling,
                "tile_size": [det.tile_w, det.tile_h],
                "overlap": det.tile_overlap,
                "tiles_per_frame": max(self._tile_counts) if self._tile_counts else 0,
            },
            "thresholds": {
                "candidate_confidence": det.min_candidate_conf,
                "nms_iou": det.nms_iou,
                "geometric": det.geometric_filter.thresholds(),
                "static_background": self.static_filter.thresholds(),
            },
            "ball_inference_time": {
                "total_sec": round(sum(ms) / 1000.0, 3),
                "mean_ms_per_frame": round(sum(ms) / len(ms), 1) if ms else 0.0,
            },
        }

    def get_summary(self) -> Dict[str, Any]:
        """Returns statistical overview of detections across all processed frames."""
        total_raw_balls = sum(len(v) for v in self.raw_ball_observations.values())
        total_merged_balls = sum(len(v) for v in self.merged_ball_observations.values())
        frames_with_ball = sum(1 for v in self.merged_ball_observations.values() if len(v) > 0)
        return {
            "total_frames_processed": len(self.raw_ball_observations),
            "total_raw_ball_candidates": total_raw_balls,
            "total_merged_ball_detections": total_merged_balls,
            "frames_with_ball": frames_with_ball,
            "bowler_detected_frames": len(self.bowler_observations),
            "stumps_checked_frames": len(self.stumps_observations)
        }
