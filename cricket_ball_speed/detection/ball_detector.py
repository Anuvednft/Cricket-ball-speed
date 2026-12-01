"""
Ball Detector: High-precision cricket ball detection.
Combines full-frame inference, overlapping tiled inference, optional upscaling for tiny balls,
coordinate restoration to original video pixels, preservation of low-confidence candidates,
and cross-tile duplicate merging.
"""

from typing import List, Optional, Dict, Any, Tuple, Callable
import os
import time
import logging
import cv2
import numpy as np

from ball_processing.ball_observations import BallObservation
from ball_processing.candidate_filter import GeometricCandidateFilter
from .tiled_inference import (
    compute_tiles,
    restore_tile_coordinates,
    apply_nms,
    merge_candidate_observations,
    TiledInferenceEngine
)
from .class_mapper import ModelClassResolver, DEFAULT_BALL_KEYWORDS
from .model_validator import ModelValidator

logger = logging.getLogger("CricketBallSpeed.BallDetector")


class BallDetector:
    """
    Detects cricket ball candidates in video frames.
    Preserves all raw detections, bboxes, apparent diameters, and confidence scores.
    Guarantees that low-confidence candidates are preserved for temporal trajectory verification.
    """

    def __init__(
        self,
        model_path: str = "models/ball.pt",
        confidence_threshold: float = 0.15,
        min_candidate_confidence: float = 0.10,
        nms_iou_threshold: float = 0.35,
        input_size: Tuple[int, int] = (640, 640),
        use_tiling: bool = True,
        tile_size: Tuple[int, int] = (640, 640),
        tile_overlap: float = 0.20,
        upscale_tiles: bool = False,
        upscale_factor: float = 1.0,
        device: str = "auto",
        target_classes: Optional[List[int]] = None,
        class_names: Optional[List[str]] = None,
        mock_predictor: Optional[Callable[[np.ndarray], List[Tuple[List[float], float, int]]]] = None,
        geometric_filter: Optional[GeometricCandidateFilter] = None
    ):
        self.model_path = model_path
        self.conf_thresh = confidence_threshold
        # Preserve low-confidence candidates for ballistic temporal verification
        self.min_candidate_conf = min(min_candidate_confidence, confidence_threshold)
        self.nms_iou = nms_iou_threshold
        self.input_size = input_size
        self.use_tiling = use_tiling
        self.tile_w, self.tile_h = tile_size
        self.tile_overlap = tile_overlap
        self.upscale_tiles = upscale_tiles
        self.upscale_factor = upscale_factor if upscale_tiles else 1.0
        self.explicit_target_classes = target_classes
        self.explicit_class_names = class_names
        self.mock_predictor = mock_predictor

        # Resolved device
        self.device, self.cuda_available, self.gpu_name = ModelValidator.resolve_device(device)

        # Internal model and class mappings
        self._model = None
        self._framework = None
        self.target_classes: List[int] = [0]
        self.all_classes: Dict[int, str] = {}
        self.last_raw_candidates: List[BallObservation] = []
        # Hard geometric gate. Raw candidates are preserved; only accepted ones are returned.
        self.geometric_filter = geometric_filter or GeometricCandidateFilter()
        self.last_rejected_candidates: List[BallObservation] = []
        self._injected_detections: Dict[int, List[BallObservation]] = {}

        # Per-frame diagnostics of the most recent detect() call (logging only)
        self.last_diagnostics: Dict[str, Any] = {}

        # Full-frame overlapping tiled engine: native-resolution tiles covering the whole image
        self.tiled_engine = TiledInferenceEngine(
            tile_width=self.tile_w,
            tile_height=self.tile_h,
            overlap_x=self.tile_overlap,
            overlap_y=self.tile_overlap,
            upscale_factor=self.upscale_factor,
            nms_iou_threshold=self.nms_iou,
            min_confidence=self.min_candidate_conf,
            use_pitch_corridor=False
        )

        self._load_model()
        self._log_model_status()

    def _load_model(self):
        """Loads YOLO model via Ultralytics or Torch checkpoint, resolving class mappings."""
        if self.mock_predictor is not None:
            self._framework = "mock"
            logger.info("BallDetector initialized with mock predictor.")
            return

        if not os.path.isfile(self.model_path):
            logger.warning(f"Ball model file not found at: {self.model_path}. Running in stub/injection mode.")
            self._framework = "stub"
            return

        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            self._framework = "ultralytics"
            logger.info(f"Loaded ball YOLO model from {self.model_path} via Ultralytics.")
        except ImportError:
            try:
                import torch
                checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=False)
                self._model = checkpoint
                self._framework = "torch_checkpoint"
                logger.info(f"Loaded ball model checkpoint from {self.model_path} via PyTorch.")
            except Exception as e:
                logger.warning(f"Could not load ball model weights ({e}). Initialized in fallback mode.")
                self._framework = "stub"

        # Resolve class mappings dynamically from model metadata
        resolution = ModelClassResolver.resolve_classes(
            model=self._model,
            target_keywords=DEFAULT_BALL_KEYWORDS,
            explicit_class_ids=self.explicit_target_classes,
            explicit_class_names=self.explicit_class_names,
            fallback_class_ids=[0],
            entity_name="ball"
        )
        self.target_classes = resolution.target_class_ids
        self.all_classes = resolution.all_model_classes
        logger.info(f"BallDetector configured with target class IDs: {self.target_classes}")

    def _log_model_status(self):
        """Logs whether real inference is active. Reporting only; does not alter behaviour."""
        if self._framework == "ultralytics" and self._model is not None:
            logger.info(
                f"BALL_DIAG model=ACTIVE framework=ultralytics path={self.model_path} "
                f"classes={self.all_classes} target_ids={self.target_classes} device={self.device} "
                f"imgsz={self.input_size} tiling={self.use_tiling} tile={self.tile_w}x{self.tile_h} "
                f"overlap={self.tile_overlap:.2f} conf={self.min_candidate_conf:.2f} nms_iou={self.nms_iou:.2f}"
            )
        elif self._framework != "mock":
            logger.warning(
                f"BALL_DIAG model=NOT_ACTIVE framework={self._framework} path={self.model_path}. "
                f"No ball detections will be produced."
            )

    def _record_diagnostics(
        self,
        frame_idx: int,
        frame_w: int,
        frame_h: int,
        tile_count: int,
        raw: List[BallObservation],
        merged: List[BallObservation],
        inference_sec: float,
        rejected: List[BallObservation]
    ):
        """Stores and logs one summary line per processed frame."""
        boxes = [
            f"{o.width:.1f}x{o.height:.1f}@({o.center[0]:.0f},{o.center[1]:.0f}) conf={o.confidence:.3f}"
            for o in merged
        ]
        self.last_diagnostics = {
            "frame_index": frame_idx,
            "frame_size": (frame_w, frame_h),
            "tile_count": tile_count,
            "raw_detections": len(raw),
            "merged_detections": len(merged),
            "rejected_detections": len(rejected),
            "boxes": boxes,
            "inference_ms": inference_sec * 1000.0,
        }
        # Only the 5 strongest boxes are printed to keep the log small
        logger.info(
            f"BALL_DIAG frame={frame_idx} size={frame_w}x{frame_h} tiles={tile_count} "
            f"raw={len(raw)} rejected={len(rejected)} merged={len(merged)} infer_ms={inference_sec * 1000.0:.0f} "
            f"boxes=[{'; '.join(boxes[:5])}]"
        )

    def inject_detections(self, frame_idx: int, candidates: List[BallObservation]):
        """Allows injecting synthetic or ground-truth detections for automated tests."""
        self._injected_detections[frame_idx] = candidates

    def _predict_raw(self, img_bgr: np.ndarray) -> List[Tuple[List[float], float, int]]:
        """
        Runs model inference on an image (full frame or tile crop).
        Returns list of (bbox_xyxy, confidence, class_id).
        """
        if self.mock_predictor is not None:
            return self.mock_predictor(img_bgr)

        results_list: List[Tuple[List[float], float, int]] = []
        if self._framework == "ultralytics" and self._model is not None:
            # Predict using low candidate threshold to preserve flight candidates
            preds = self._model.predict(
                img_bgr,
                conf=self.min_candidate_conf,
                imgsz=self.input_size,
                device=self.device if self.device != "auto" else None,
                verbose=False
            )
            for res in preds:
                if res.boxes is not None and len(res.boxes) > 0:
                    for box in res.boxes:
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        xyxy = box.xyxy[0].cpu().numpy().tolist()
                        results_list.append((xyxy, conf, cls_id))

        return results_list

    def detect(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float
    ) -> List[BallObservation]:
        """
        Runs complete ball detection on a frame:
        1. Checks for injected synthetic detections (testing).
        2. Overlapping tiled inference over the whole frame when it is larger than one tile.
        3. Otherwise a single full-frame inference.
        4. Coordinate restoration to original video pixel space.
        5. Preserves all raw detections.
        6. Merges overlapping duplicate detections via global NMS.
        7. Returns merged observations while preserving low-confidence candidates.

        Geometrically implausible boxes are removed before NMS. They stay available in
        last_raw_candidates / last_rejected_candidates with a rejection_reason.
        """
        h, w = frame_bgr.shape[:2]

        # Test injection path
        if frame_idx in self._injected_detections:
            injected = self._injected_detections[frame_idx]
            self.last_raw_candidates = list(injected)
            accepted, self.last_rejected_candidates = self.geometric_filter.split(injected, w, h)
            return accepted

        raw_candidates: List[BallObservation] = []

        # Overlapping tiled inference over the whole frame at native resolution.
        # When tiling is active the tiles cover every pixel, so no separate full-frame pass is run.
        tile_count = 0
        tile_dims: Optional[Tuple[int, int]] = None
        start_time = time.perf_counter()
        if self.use_tiling and (w > self.tile_w or h > self.tile_h):
            tile_count = len(self.tiled_engine.get_tiles(w, h))
            tile_dims = (min(self.tile_w, w), min(self.tile_h, h))
            _, tile_raw = self.tiled_engine.process_tiled_frame(
                frame_bgr=frame_bgr,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                predict_fn=self._predict_raw,
                target_classes=self.target_classes
            )
            raw_candidates.extend(tile_raw)
        else:
            full_dets = self._predict_raw(frame_bgr)
            for xyxy, conf, cls_id in full_dets:
                if self.target_classes and cls_id not in self.target_classes:
                    continue
                if conf < self.min_candidate_conf:
                    continue

                obs = BallObservation.from_bbox(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    bbox=xyxy,
                    confidence=conf,
                    detection_source="full_frame"
                )
                raw_candidates.append(obs)

        inference_sec = time.perf_counter() - start_time

        # Store all raw candidates for audit trail before deduplication
        self.last_raw_candidates = list(raw_candidates)

        # Hard geometric rejection (confidence cannot override it)
        accepted, rejected = self.geometric_filter.split(raw_candidates, w, h, tile_dims)
        self.last_rejected_candidates = rejected

        # 3. Merge duplicate detections across full-frame and overlapping tiles
        if len(accepted) > 1:
            merged_candidates = merge_candidate_observations(accepted, iou_threshold=self.nms_iou)
        else:
            merged_candidates = accepted

        self._record_diagnostics(
            frame_idx, w, h, tile_count, raw_candidates, merged_candidates, inference_sec, rejected
        )
        return merged_candidates
