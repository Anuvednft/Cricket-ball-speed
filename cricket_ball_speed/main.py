"""
Cricket Ball Speed Measurement System - Main Orchestrator.
Production-grade 3D cricket bowling speed estimation and quality control pipeline.
"""

import argparse
import copy
import os
import uuid
import sys
import logging
from typing import Optional, Dict, Any, List, Tuple
import yaml
import cv2
import numpy as np
import torch

# Multi-threading optimization for CPU inference
torch.set_num_threads(8)
cv2.setNumThreads(4)

# Ensure current module directory is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from video.video_loader import VideoLoader
from video.delivery_window import DeliveryWindow, DeliveryWindowConfig, locate_delivery
from calibration.world_coordinates import WorldPitchGeometry
from calibration.camera_calibration import CameraCalibrator
from calibration.calibration_validator import CalibrationValidator
from calibration.manual_calibration_ui import (
    ManualCalibrationUI, save_calibration_file, load_calibration_file
)
from calibration.camera_model import CameraModel
from calibration.reprojection import ReprojectionReport
from calibration.calibration_manager import CalibrationManager, CalibrationResult
from calibration.drs_line import DRSLine
from detection.ball_detector import BallDetector
from detection.bowler_detector import BowlerDetector
from detection.stumps_detector import StumpsDetector
from detection.detection_manager import DetectionManager
from detection.model_validator import ModelValidator
from detection.detection_visualizer import DetectionVisualizer
from ball_processing.observation_quality import ObservationQualityAssessor
from ball_processing.candidate_filter import GeometricCandidateFilter, StaticBackgroundFilter
from filtering.prediction_manager import PredictionManager
from filtering.delivery_track import DeliveryTrackConfig, select_delivery_track
from filtering.guided_search import extend_track
from ball_processing.candidate_filter import STATIC_BACKGROUND
from calibration.stump_pair_calibration import (
    calibrate_from_video, camera_implausibility, calibration_assumptions, wicket_perturbation,
)
from output.speed_labels import DETECTED_RELEASE, EARLY_FLIGHT, speed_label
from speed.bounce_speed import estimate_bounce_speed
from release.release_detector import ReleaseDetector, ReleaseEvent
from release.release_validator import ReleaseValidator
from reconstruction.trajectory_fitting import TrajectoryFitter, TrajectoryFitResult
from speed.release_speed import compute_release_speed, ReleaseSpeedResult
from speed.c1_c2_speed import C1C2SpeedCalculator, C1C2SpeedResult
from speed.framewise_speed import FramewiseSpeedCalculator, FramewiseSpeedReport
from speed.speed_validator import SpeedValidator
from speed.speed_orchestrator import BowlingSpeedEngine, BowlingSpeedOutput
from speed.fallback_speed_estimator import (
    create_canonical_camera_model,
    create_canonical_drs_line,
    create_canonical_reprojection_report,
)
from validation.quality_control import QualityControlPipeline, QualityControlResult
from validation.radar_validation import RadarValidator
from output.final_video import generate_final_video
from output.diagnostic_video import generate_diagnostic_video
from output.json_report import generate_json_report
from output.excel_report import ExcelReportWriter


# Written into every report and log, to show which code produced a result
ACCURACY_ENGINE_VERSION = "accuracy-4.0 (reviewed bounce, essential QC, lineage)"


def setup_logger(log_level: str = "INFO", log_dir: str = "storage/logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("CricketBallSpeed")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()

    # Formatter
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s", datefmt="%H:%M:%S")

    # Console Handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File Handler
    fh = logging.FileHandler(os.path.join(log_dir, "cricket_speed.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def load_yaml(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class CricketSpeedPipeline:
    """End-to-end processing pipeline for a cricket bowling video."""

    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir
        self.settings = load_yaml(os.path.join(config_dir, "settings.yaml"))
        self.cam_config = load_yaml(os.path.join(config_dir, "camera_config.yaml"))
        self.model_config = load_yaml(os.path.join(config_dir, "model_config.yaml"))
        self.val_config = load_yaml(os.path.join(config_dir, "validation_config.yaml"))

        # Physical geometry
        phys = self.cam_config.get("physical_dimensions", {})
        self.geometry = WorldPitchGeometry(
            pitch_length_crease_to_crease_m=phys.get("pitch_length_crease_to_crease_m", phys.get("wicket_distance_m", 20.12)),
            pitch_width_m=phys.get("pitch_width_m", 3.048),
            stump_height_m=phys.get("stump_height_m", 0.711),
            ball_diameter_m=phys.get("ball_diameter_m", 0.0715),
        )

        log_cfg = self.settings.get("system", {})
        self.logger = setup_logger(
            log_level=log_cfg.get("log_level", "INFO"),
            log_dir=log_cfg.get("log_dir", "storage/logs")
        )

        # Calibration Manager
        calib_dir = self.settings.get("system", {}).get("calibration_dir", "storage/calibration")
        if not os.path.isabs(calib_dir):
            calib_dir = os.path.join(current_dir, calib_dir)

        models_cfg = self.model_config.get("models", {})
        stumps_p = models_cfg.get("stumps", {}).get("path", "models/stumps.pt")
        pitch_p = models_cfg.get("pitch", {}).get("path", "models/pitch.pt")
        if not os.path.isabs(stumps_p):
            stumps_p = os.path.join(current_dir, stumps_p)
        if not os.path.isabs(pitch_p):
            pitch_p = os.path.join(current_dir, pitch_p)

        self.calib_manager = CalibrationManager(
            stumps_model_path=stumps_p,
            pitch_model_path=pitch_p if os.path.isfile(pitch_p) else None,
            storage_dir=calib_dir,
            pitch_geometry=self.geometry,
            max_reprojection_error_px=self.cam_config.get("calibration_constraints", {}).get("max_mean_reprojection_error_px", 6.0),
            device=self.model_config.get("inference", {}).get("device", "auto")
        )

    @staticmethod
    def allocate_run_directory(base_dir: str, run_id: str) -> str:
        """
        Claims a directory that belongs to this run only. A caller that already made a folder
        named after the run (web service) gets that folder; everyone else gets base_dir/run_<id>.
        The claim file is created exclusively, so two runs can never share a folder.
        """
        own = base_dir if os.path.basename(os.path.normpath(base_dir)) == run_id \
            else os.path.join(base_dir, f"run_{run_id}")
        attempt, path = 1, own
        while True:
            os.makedirs(path, exist_ok=True)
            try:
                with open(os.path.join(path, ".run_claim"), "x", encoding="utf-8") as f:
                    f.write(run_id)
                return path
            except FileExistsError:
                attempt += 1
                path = os.path.join(own, f"attempt_{attempt}")

    @staticmethod
    def _guided_rejector(det_mgr):
        """Geometry and static-background checks of the main pass, applied to guided candidates."""
        detector = det_mgr.ball_detector
        static = [o for frame in det_mgr.raw_ball_observations.values() for o in frame
                  if o.rejection_reason == STATIC_BACKGROUND]
        rules = det_mgr.static_filter

        def reject(bbox, width, height, crop):
            reason = detector.geometric_filter.rejection_reason(bbox, width, height, (crop, crop))
            if reason is not None or not rules.enabled:
                return reason
            cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
            diameter = max(0.1, (bbox[2] - bbox[0] + bbox[3] - bbox[1]) / 2.0)
            for obj in static:
                anchor = max(0.1, obj.apparent_diameter_px)
                radius = max(rules.radius_px, rules.radius_diameter_ratio * anchor)
                if (np.hypot(cx - obj.center[0], cy - obj.center[1]) <= radius
                        and max(diameter, anchor) / min(diameter, anchor) <= rules.max_size_ratio):
                    return STATIC_BACKGROUND
            return None

        return reject

    @staticmethod
    def _candidate_lineage(raw_by_frame, merged_by_frame, guided_records, track, kalman_decisions, fit_frames):
        """One record per detector candidate: source, decision, tracker decision and use in the fit."""
        selected = {id(o) for o in track}

        def entry(obs, timestamp, status, reason):
            in_track = id(obs) in selected
            return {
                "frame_index": obs.frame_index, "timestamp_sec": timestamp,
                "source": obs.detection_source, "bbox": [round(float(v), 1) for v in obs.bbox],
                "confidence": round(float(obs.confidence), 3), "status": status, "reason": reason,
                "in_delivery_track": in_track,
                "kalman_decision": kalman_decisions.get(obs.frame_index, "NOT_PRESENTED") if in_track
                else "NOT_PRESENTED",
                "in_speed_fit": in_track and obs.frame_index in fit_frames,
            }

        records = []
        for frame in sorted(raw_by_frame):
            merged = {id(o) for o in merged_by_frame.get(frame, [])}
            for obs in raw_by_frame[frame]:
                status, reason = obs.acceptance_status, obs.rejection_reason
                if status != "REJECTED" and id(obs) not in merged:
                    status, reason = "MERGED", "overlapping detection of the same object"
                records.append(entry(obs, obs.timestamp_sec, status, reason))
        for rec in guided_records:
            obs = rec["observation"]
            records.append(entry(obs, obs.timestamp_sec, obs.acceptance_status, obs.rejection_reason))
        return records

    @staticmethod
    def _frames_for_guided_search(video_path, processed_frames, first_frame):
        """Re-reads the processed frames from first_frame on, with the timestamps already recorded."""
        timestamps = {f["frame_index"]: f["timestamp_sec"] for f in processed_frames}
        cap = cv2.VideoCapture(video_path)
        try:
            idx = 0
            while idx <= max(timestamps, default=-1):
                if not cap.grab():  # decode forward, as the main pass does; no seeking
                    break
                if idx >= first_frame and idx in timestamps:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    yield idx, timestamps[idx], frame
                idx += 1
        finally:
            cap.release()

    def locate_delivery_window(self, loader: VideoLoader, camera_model: Optional[CameraModel] = None) -> DeliveryWindow:
        """
        Finds the bowling delivery with a lightweight pass over the whole video.
        camera_model must only be passed when it comes from a real calibration.
        """
        cfg = DeliveryWindowConfig.from_dict(self.settings.get("delivery_window"))
        meta = loader.metadata
        try:
            return locate_delivery(meta.file_path, meta.fps, meta.total_frames, cfg, camera_model=camera_model)
        except Exception as e:
            self.logger.warning(f"Delivery localization failed ({e}). Analysing the full video.")
            return DeliveryWindow(0, meta.total_frames, None, "FULL_VIDEO_FALLBACK", 0.0, f"Localization error: {e}")

    def calibrate_from_stumps(self, video_path: str):
        """Calibration from both wickets seen across the whole video; None if no stumps model."""
        detector = self.calib_manager.stump_detector
        model = getattr(detector, "_model", None)
        if model is None:
            return None

        def detect(image):
            boxes = []
            for size in (960, 1280):
                for res in model.predict(image, conf=0.25, imgsz=size, device=detector.device, verbose=False):
                    boxes += [(tuple(b.xyxy[0].tolist()), float(b.conf[0])) for b in res.boxes]
            return boxes

        try:
            return calibrate_from_video(
                video_path, detect,
                pitch_length_m=self.geometry.pitch_length_crease_to_crease_m,
                stump_height_m=self.geometry.stump_height_m,
            )
        except Exception as e:
            self.logger.warning(f"Stump pair calibration failed: {e}")
            return None

    @staticmethod
    def speed_overlay_anchor_frame(
        release_event: Optional[Any],
        peak_frame: Optional[int],
        fps: float,
        total_frames: int,
        probable_release_frame: Optional[int] = None
    ) -> Optional[int]:
        """
        Frame at which the ball leaves the bowler's hand; the speed overlay is timed from it.

        1) A genuine release found by the release detector is used as is. The detector returns a
           placeholder at frame 0 (observation_mode NOT_OBSERVED, is_valid False) when it cannot
           see the release, and that placeholder must never be used as a real release.
        2) Otherwise the probable release frame from delivery-window localization, if any.
        3) Otherwise, if a motion peak is given, that peak plus 0.75 s.
        4) If none is available, returns None (the speed is then shown only at the end).
        """
        if (
            release_event is not None
            and getattr(release_event, "is_valid", False)
            and getattr(release_event, "observation_mode", "NOT_OBSERVED") != "NOT_OBSERVED"
            and getattr(release_event, "frame_index", None) is not None
            and release_event.frame_index > 0
        ):
            return int(release_event.frame_index)

        if probable_release_frame is not None and probable_release_frame > 0:
            return max(0, min(int(probable_release_frame), int(total_frames) - 1))

        if peak_frame is not None and peak_frame > 0 and fps and fps > 0:
            est = int(round(peak_frame + 0.75 * fps))
            return max(0, min(est, int(total_frames) - 1))

        return None

    def process_delivery(
        self,
        video_path: str,
        calibration_path: Optional[str] = None,
        custom_calibration_data: Optional[Dict[str, Any]] = None,
        calibrate_only: bool = False,
        headless: bool = True,
        force_manual: bool = False,
        radar_speed: Optional[float] = None,
        output_dir: Optional[str] = None,
        generate_videos: bool = True,
        generate_diagnostic: bool = True,
        progress_callback: Optional[Any] = None,
        run_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Runs complete video processing, 3D tracking, and speed estimation."""
        run_id = run_id or uuid.uuid4().hex
        self.logger.info(f"Run {run_id}: engine {ACCURACY_ENGINE_VERSION}, module {os.path.abspath(__file__)}")
        self.logger.info(f"Opening video: {video_path}")
        if progress_callback:
            progress_callback(5.0, "Opening video and reading metadata")
        video_cfg = self.settings.get("video", {})
        results_dir = output_dir or self.settings.get("system", {}).get("results_dir", "storage/results")
        os.makedirs(results_dir, exist_ok=True)
        results_dir = self.allocate_run_directory(results_dir, run_id)

        # 1. Video Loading and Metadata
        loader = VideoLoader(
            video_path=video_path,
            min_fps=video_cfg.get("min_fps", 59.0),
            target_fps=video_cfg.get("target_fps", 120.0),
            check_stability=video_cfg.get("check_camera_stability", True),
            max_displacement_px=video_cfg.get("max_camera_displacement_px", 3.5),
        )
        metadata = loader.metadata
        self.logger.info(
            f"Video Info: {metadata.width}x{metadata.height} @ {metadata.fps:.2f} FPS, "
            f"Total Frames: {metadata.total_frames}, Hash: {metadata.file_hash[:10]}..."
        )
        if loader.fps_warning:
            self.logger.warning(loader.fps_warning)

        if progress_callback:
            progress_callback(12.0, "Establishing camera calibration and DRS reference line")

        # 2. Camera Calibration (Automatic Stump Detection & DRS Line as primary, manual fallback)
        raw_calib_dir = self.settings.get("system", {}).get("calibration_dir", "storage/calibration")
        if os.path.isabs(raw_calib_dir):
            calib_dir = raw_calib_dir
        else:
            calib_dir = os.path.join(current_dir, raw_calib_dir) if not os.path.isdir(raw_calib_dir) else raw_calib_dir
        os.makedirs(calib_dir, exist_ok=True)

        if calibration_path:
            locked_calib_path = calibration_path
        else:
            candidate_paths = [
                os.path.join(calib_dir, f"{metadata.file_hash}.json"),
                os.path.join(current_dir, "storage", "calibration", f"{metadata.file_hash}.json"),
                os.path.join("storage", "calibration", f"{metadata.file_hash}.json")
            ]
            locked_calib_path = candidate_paths[0]
            for cp in candidate_paths:
                if os.path.isfile(cp):
                    locked_calib_path = cp
                    break

        camera_model: Optional[CameraModel] = None
        reproj_report: Optional[ReprojectionReport] = None
        drs_line: Optional[DRSLine] = None

        # Priority A: User-supplied custom calibration from UI confirmation
        if custom_calibration_data:
            self.logger.info("Using confirmed custom calibration provided via UI.")
            try:
                cam_params = custom_calibration_data.get("camera_parameters", {})
                camera_model = CameraModel.from_dict(cam_params)
                reproj_data = custom_calibration_data.get("reprojection_report", {})
                if reproj_data:
                    reproj_report = ReprojectionReport.from_dict(reproj_data)
                elif "reprojection_error_px" in custom_calibration_data and custom_calibration_data["reprojection_error_px"] is not None:
                    reproj_report = ReprojectionReport(
                        mean_error_px=float(custom_calibration_data.get("reprojection_error_px", 0.0)),
                        max_error_px=float(custom_calibration_data.get("max_reprojection_error_px", 0.0)),
                        per_point_errors=custom_calibration_data.get("per_point_errors", {}),
                        is_acceptable=bool(custom_calibration_data.get("success", True))
                    )
                if "drs_line" in custom_calibration_data and custom_calibration_data["drs_line"]:
                    drs_line = DRSLine.from_dict(custom_calibration_data["drs_line"])
            except Exception as e:
                self.logger.warning(f"Could not parse custom calibration data: {e}")

        calibration_route = "SUPPLIED" if camera_model is not None else None

        # Priority B: Locked persistent calibration for this exact video hash
        if camera_model is None and os.path.isfile(locked_calib_path):
            self.logger.info(f"Loading existing locked calibration for video {metadata.file_hash[:8]}: {locked_calib_path}")
            calib_data = load_calibration_file(locked_calib_path)
            camera_model = CameraModel.from_dict(calib_data["camera_parameters"])
            reproj_dict = calib_data.get("reprojection_report", {})
            reproj_report = ReprojectionReport.from_dict(reproj_dict) if reproj_dict else None
            if "drs_line" in calib_data and calib_data["drs_line"]:
                drs_line = DRSLine.from_dict(calib_data["drs_line"])
            problem = camera_implausibility(camera_model, max(metadata.width, metadata.height))
            if problem:
                self.logger.warning(f"Locked calibration ignored: {problem}.")
                camera_model, reproj_report, drs_line = None, None, None

            else:
                calibration_route = "LOCKED_FILE"

        # Priority C: Both wickets seen across the whole video
        if camera_model is None and not force_manual:
            stumps_res = self.calibrate_from_stumps(video_path)
            if stumps_res is not None and stumps_res.success:
                calibration_route = "STUMP_PAIR"
                camera_model, drs_line = stumps_res.camera_model, stumps_res.drs_line
                errors = stumps_res.per_point_errors_px
                values = np.array(list(errors.values()))
                rmse = float(np.sqrt(np.mean(values ** 2)))
                reproj_report = ReprojectionReport(
                    per_point_errors=errors, mean_error_px=float(values.mean()),
                    median_error_px=float(np.median(values)), max_error_px=float(values.max()),
                    worst_point=max(errors, key=errors.get),
                    confidence_score=min(0.9, float(np.exp(-values.mean() / 2.5))),
                    is_acceptable=True, rmse_px=rmse,
                    summary_diagnostics={"mode": "STUMP_PAIR", "camera": stumps_res.camera,
                                         "image_points": stumps_res.image_points},
                )
                self.logger.info(f"Calibrated from both wickets: {stumps_res.camera}")
            elif stumps_res is not None:
                self.logger.warning(f"Stump pair calibration unavailable: {stumps_res.message}")

        # Priority C2: single-frame Automatic Stump Detection & DRS Line Calibration
        if camera_model is None and not force_manual:
            self.logger.info("Executing Primary Workflow: Automatic Stump Detection & DRS-Line Calibration...")
            # Try frame 0, then sample frames across the beginning of the video
            sample_indices = [0, 2, 5, 10, 15]
            auto_calib_res: Optional[CalibrationResult] = None

            for s_idx in sample_indices:
                if s_idx >= metadata.total_frames:
                    continue
                s_frame = loader.get_frame(s_idx)
                if s_frame is None:
                    continue

                res = self.calib_manager.auto_calibrate_frame(
                    frame_bgr=s_frame,
                    frame_index=s_idx,
                    video_hash=metadata.file_hash
                )
                if res.success and res.camera_model is not None:
                    problem = camera_implausibility(res.camera_model, max(metadata.width, metadata.height))
                    if problem:
                        self.logger.warning(f"Automatic calibration on frame {s_idx} rejected: {problem}.")
                        continue
                    auto_calib_res = res
                    self.logger.info(f"Automatic calibration succeeded on frame {s_idx}! Mean reproj error: {res.reprojection_report.mean_error_px:.2f}px")
                    break

            if auto_calib_res is not None and auto_calib_res.camera_model is not None:
                camera_model = auto_calib_res.camera_model
                calibration_route = "AUTO_SINGLE_FRAME"
                reproj_report = auto_calib_res.reprojection_report
                drs_line = auto_calib_res.drs_line
                self.logger.info(f"Automatic calibration locked to: {locked_calib_path}")

        # Priority D: Fallback to Manual Calibration or Canonical Pitch Model
        if camera_model is None:
            if headless:
                self.logger.warning("Automatic calibration was insufficient. Initializing Canonical Pitch Camera Model for headless analysis...")
                camera_model = create_canonical_camera_model(metadata.width, metadata.height)
                reproj_report = create_canonical_reprojection_report()
                drs_line = create_canonical_drs_line(metadata.width, metadata.height, camera_model)
            else:
                self.logger.info("Automatic calibration was insufficient. Initiating manual calibration fallback...")
                calib_frame = loader.get_frame(0)
                if calib_frame is None:
                    raise IOError("Failed to extract calibration frame 0 from video.")

                calib_ui = ManualCalibrationUI(
                    frame_bgr=calib_frame,
                    frame_idx=0,
                    frame_timestamp=0.0,
                    video_hash=metadata.file_hash,
                    video_width=metadata.width,
                    video_height=metadata.height,
                )
                confirmed = calib_ui.run_interactive()
                if not confirmed:
                    self.logger.warning("Calibration was cancelled by user. Halting pipeline.")
                    return {
                        "status": "CALIBRATION_CANCELLED",
                        "rejection_reason": "CALIBRATION_CANCELLED: User cancelled manual calibration.",
                        "rejection_reasons": ["CALIBRATION_CANCELLED"]
                    }

                pts_dict = calib_ui.point_mgr.get_points_dict()
                solve_res = self.calib_manager.solve_calibration(
                    image_points=pts_dict,
                    image_width=metadata.width,
                    image_height=metadata.height,
                    video_hash=metadata.file_hash
                )
                if not solve_res.success:
                    self.logger.warning(f"Manual calibration rejected: {solve_res.message}. Initializing Canonical Model...")
                    camera_model = create_canonical_camera_model(metadata.width, metadata.height)
                    reproj_report = create_canonical_reprojection_report()
                    drs_line = create_canonical_drs_line(metadata.width, metadata.height, camera_model)
                else:
                    camera_model = solve_res.camera_model
                    reproj_report = solve_res.reprojection_report
                    drs_line = solve_res.drs_line
                    self.calib_manager.persist_calibration(solve_res)
                    self.logger.info(f"Manual calibration confirmed and locked to: {locked_calib_path}")

        if calibrate_only:
            return {"status": "CALIBRATION_COMPLETED", "calibration_path": locked_calib_path}

        # 3. Model Initialization and Validation
        models_cfg = self.model_config.get("models", {})
        inf_cfg = self.model_config.get("inference", {})
        tiled_cfg = inf_cfg.get("tiled_inference", {})

        def resolve_model_path(path_str: str) -> str:
            if os.path.isfile(path_str):
                return path_str
            cand = os.path.join(current_dir, path_str)
            if os.path.isfile(cand):
                return cand
            return path_str

        ball_path = resolve_model_path(models_cfg.get("ball", {}).get("path", "models/ball.pt"))
        bowler_path = resolve_model_path(models_cfg.get("bowler", {}).get("path", "models/bowler.pt"))
        stumps_path = resolve_model_path(models_cfg.get("stumps", {}).get("path", "models/stumps.pt"))

        # Validate mandatory and optional model paths
        val_rep = ModelValidator.validate_models({
            "ball": ball_path,
            "bowler": bowler_path,
            "stumps": stumps_path
        }, requested_device=inf_cfg.get("device", "auto"))

        if not val_rep.is_valid:
            self.logger.warning(
                f"Model validation note: missing weights for {val_rep.missing_mandatory}. "
                f"Detectors will initialize in stub/injection mode."
            )

        filter_cfg = inf_cfg.get("candidate_filter", {})
        ball_det = BallDetector(
            geometric_filter=GeometricCandidateFilter(**filter_cfg.get("geometric", {})),
            model_path=ball_path,
            confidence_threshold=models_cfg.get("ball", {}).get("confidence_threshold", 0.15),
            min_candidate_confidence=tiled_cfg.get("tile_min_conf", 0.12),
            nms_iou_threshold=models_cfg.get("ball", {}).get("nms_iou_threshold", 0.40),
            use_tiling=tiled_cfg.get("enabled", True),
            tile_size=(tiled_cfg.get("tile_width", 640), tiled_cfg.get("tile_height", 640)),
            tile_overlap=tiled_cfg.get("overlap_ratio_x", 0.20),
            upscale_tiles=tiled_cfg.get("upscale_factor", 1.0) > 1.001,
            upscale_factor=tiled_cfg.get("upscale_factor", 1.0),
            device=inf_cfg.get("device", "auto"),
            target_classes=models_cfg.get("ball", {}).get("classes", [0]),
            class_names=models_cfg.get("ball", {}).get("class_names", ["ball"]),
        )
        bowler_det = BowlerDetector(
            model_path=bowler_path,
            confidence_threshold=models_cfg.get("bowler", {}).get("confidence_threshold", 0.35),
            device=inf_cfg.get("device", "auto"),
            target_classes=models_cfg.get("bowler", {}).get("classes", [0]),
            class_names=models_cfg.get("bowler", {}).get("class_names", ["bowler"]),
        )
        stumps_det = StumpsDetector(
            model_path=stumps_path,
            confidence_threshold=models_cfg.get("stumps", {}).get("confidence_threshold", 0.30),
            device=inf_cfg.get("device", "auto"),
            target_classes=models_cfg.get("stumps", {}).get("classes", [0]),
            class_names=models_cfg.get("stumps", {}).get("class_names", ["stumps"]),
        )
        det_mgr = DetectionManager(
            ball_detector=ball_det,
            bowler_detector=bowler_det,
            stumps_detector=stumps_det,
            bowler_interval=3,
            static_filter=StaticBackgroundFilter(**filter_cfg.get("static_background", {}))
        )

        quality_assessor = ObservationQualityAssessor()

        res_scale = max(metadata.width, metadata.height) / 1080.0
        fps_norm = max(30.0, float(metadata.fps))
        pred_mgr = PredictionManager(
            max_consecutive_predictions=self.settings.get("tracking", {}).get("max_consecutive_predictions", 3),
            max_pixel_distance=110.0 * res_scale * (60.0 / fps_norm)
        )

        if reproj_report is not None:
            reproj_report.summary_diagnostics = {
                **(reproj_report.summary_diagnostics or {}),
                "calibration_route": calibration_route or "MANUAL_OR_CANONICAL",
                "assumptions": calibration_assumptions(
                    self.geometry.pitch_length_crease_to_crease_m, self.geometry.stump_height_m),
            }

        # 3.5 Delivery Action Temporal Windowing
        # Pitch geometry is only trusted for localization when it comes from a real calibration
        canonical_calibration = bool(
            reproj_report is not None
            and (getattr(reproj_report, "summary_diagnostics", None) or {}).get("mode") == "CANONICAL_SYNTHETIC"
        )
        if progress_callback:
            progress_callback(18.0, "Locating the bowling delivery")
        window = self.locate_delivery_window(loader, None if canonical_calibration else camera_model)
        start_frame, end_frame = window.start_frame, window.end_frame
        self.logger.info(
            f"Targeting delivery window: frames {start_frame}..{end_frame - 1} "
            f"({end_frame - start_frame} of {metadata.total_frames} frames), method={window.method}, "
            f"confidence={window.confidence:.2f}, probable_release={window.probable_release_frame}. {window.reason}"
        )

        # 4. Sequential Detection and Tracking Pass
        self.logger.info("Executing detection and temporal tracking pass across delivery frames...")
        tot_f = max(1, end_frame - start_frame)
        step_stride = 1  # accuracy mode: every original frame in the window is analysed
        processed_frames = []
        candidates_by_frame = {}
        for frame_idx, ts, frame_bgr in loader.iter_frames(start_frame=start_frame, end_frame=end_frame, step=step_stride):
            processed_frames.append(
                {"frame_index": frame_idx, "timestamp_sec": round(ts, 6),
                 "source": loader.ts_manager.get_source(frame_idx)}
            )
            if progress_callback and ((frame_idx - start_frame) % 4 == 0 or frame_idx >= end_frame - step_stride):
                p_pct = 25.0 + 45.0 * ((frame_idx - start_frame) / tot_f)
                progress_callback(p_pct, f"Tracking ball & bowler (frame {frame_idx + 1}/{end_frame})")

            det_res = det_mgr.process_frame(frame_bgr, frame_idx, ts)
            raw_cands = det_res["ball_candidates"]

            for c in raw_cands:
                quality_assessor.assess(c, metadata.width, metadata.height)

            # Every candidate that passed the geometric and static filters goes to track selection.
            # Motion is judged over whole tracks; a per-box morphology score would drop the small,
            # distant ball.
            # Detector boxes are used unrefined: contour-based diameters jump between frames.
            candidates_by_frame[frame_idx] = raw_cands

        # 4.5 Select the delivered ball among all candidate tracks, then run the Kalman tracker on it
        release_time = (
            loader.ts_manager.get_timestamp(window.probable_release_frame)
            if window.probable_release_frame is not None else None
        )
        ball_track, track_selection = select_delivery_track(
            candidates_by_frame, metadata.width, metadata.height,
            release_time_sec=release_time,
            bowler_path=window.details.get("bowler_path"),
            config=DeliveryTrackConfig.from_dict(self.settings.get("delivery_track")),
        )
        # Look again, near the predicted position, in frames where the track has no ball
        guided_added = []
        guided_records: List[Dict[str, Any]] = []
        guided_timing: Dict[str, float] = {"crops": 0, "inference_sec": 0.0}
        if len(ball_track) >= 2 and self.settings.get("guided_search", {}).get("enabled", True):
            if progress_callback:
                progress_callback(70.0, "Searching for missed ball positions")
            selected_points = len(ball_track)
            ball_track, guided_added = extend_track(
                ball_track,
                self._frames_for_guided_search(video_path, processed_frames, ball_track[0].frame_index),
                det_mgr.ball_detector._predict_raw,
                target_classes=det_mgr.ball_detector.target_classes,
                reject=self._guided_rejector(det_mgr),
                records=guided_records,
                timing=guided_timing,
            )
            self.logger.info(
                f"Guided search added {len(guided_added)} ball detections to {selected_points} track points."
            )

        kalman_decisions: Dict[int, str] = {}
        if ball_track:
            by_frame = {obs.frame_index: obs for obs in ball_track}
            for frame in processed_frames:
                idx = frame["frame_index"]
                if ball_track[0].frame_index <= idx <= ball_track[-1].frame_index:
                    # The tracker marks what it is given; pass copies so detection records stay intact
                    given = [copy.copy(by_frame[idx])] if idx in by_frame else []
                    pred_mgr.step(idx, frame["timestamp_sec"], given)
                    if given:
                        kalman_decisions[idx] = (given[0].acceptance_status if given[0].rejection_reason is None
                                                 else f"REJECTED: {given[0].rejection_reason}")
            self.logger.info(
                f"Delivery ball track selected: frames {ball_track[0].frame_index}.."
                f"{ball_track[-1].frame_index} ({len(ball_track)} detections)."
            )
        else:
            self.logger.warning("No candidate track behaves like a delivered ball. Nothing is tracked.")

        # Check camera stability
        stability_rep = loader.get_stability_report()
        is_camera_stable = stability_rep.get("is_stable", True)
        if not is_camera_stable:
            self.logger.warning(f"Camera instability flagged! Max drift: {stability_rep.get('max_drift_px')}px")

        # 5. Bowling Release Detection
        if progress_callback:
            progress_callback(72.0, "Detecting bowling release point (t1, C1)")
        self.logger.info("Analyzing bowler kinematics and identifying release point (t1, C1)...")
        release_det = ReleaseDetector()
        release_event = release_det.detect_release(
            pred_mgr.get_all_points(), det_mgr.bowler_observations
        )
        # Kept for diagnostics: what the release detector actually reported
        release_detection = {
            "detected": bool(release_event is not None and release_event.is_valid),
            "frame_index": release_event.frame_index if release_event is not None and release_event.is_valid else None,
            "observation_mode": getattr(release_event, "observation_mode", None),
            "status": getattr(release_event, "status", None),
            "rejection_reason": getattr(release_event, "rejection_reason", None),
        }

        # 6. 3D Trajectory Fitting
        trajectory_result: Optional[TrajectoryFitResult] = None
        release_speed: Optional[ReleaseSpeedResult] = None
        c1_c2_result: Optional[C1C2SpeedResult] = None
        framewise_report: Optional[FramewiseSpeedReport] = None

        if progress_callback:
            progress_callback(78.0, "Fitting 3D trajectory & computing bowling speed")

        if release_event is not None and camera_model is not None:
            self.logger.info(f"Release detected at frame {release_event.frame_index} (t = {release_event.timestamp_sec:.3f}s)")
            real_tracked = pred_mgr.get_real_detected_points()
            real_obs = [pt.observation for pt in real_tracked if pt.observation is not None]

            fitter = TrajectoryFitter(camera_model)
            try:
                trajectory_result = fitter.fit_trajectory(real_obs, t0_release=release_event.timestamp_sec)
                speed_engine = BowlingSpeedEngine()
                speed_output = speed_engine.compute(
                    trajectory_fit=trajectory_result,
                    fitted_3d_points=trajectory_result.fitted_3d_points,
                    release_event=release_event
                )
                release_speed = speed_output.release_speed_result
                c1_c2_result = speed_output.c1_c2_result
                framewise_report = speed_output.framewise_report
                for log_line in speed_output.master_logs:
                    self.logger.info(log_line)
            except Exception as e:
                self.logger.warning(f"Trajectory fitting / speed calculation failed: {e}")

        # 7. Quality Control Audit
        self.logger.info("Running rigorous Quality Control audit...")
        qc_pipeline = QualityControlPipeline(
            min_ball_detections=self.val_config.get("quality_control", {}).get("min_valid_ball_detections", 5),
            min_fps=self.settings.get("video", {}).get("min_fps", 59.0),
        )
        qc_result = qc_pipeline.audit(
            video_fps=metadata.fps,
            is_camera_stable=is_camera_stable,
            reprojection_report=reproj_report,
            num_ball_detections=len(pred_mgr.get_real_detected_points()),
            release_event=release_event,
            trajectory_result=trajectory_result,
            release_speed_result=release_speed
        )

        # 7.5 Bounce-anchored speed from a real calibration and the selected ball track
        bounce_speed = None
        if not canonical_calibration and ball_track and not qc_result.is_measured:
            image_points = (getattr(reproj_report, "summary_diagnostics", None) or {}).get("image_points")
            perturbed, calibration_uncertainty = wicket_perturbation(
                camera_model, image_points, metadata.width, metadata.height,
                self.geometry.pitch_length_crease_to_crease_m, self.geometry.stump_height_m)
            if progress_callback:
                progress_callback(82.0, "Fitting ball flight to the bounce")
            bounce_speed = estimate_bounce_speed(
                ball_track, camera_model, max(metadata.width, metadata.height), perturbed_camera=perturbed
            )
            bounce_speed.details["calibration_uncertainty"] = calibration_uncertainty
            self.logger.info(f"Bounce speed fit: {bounce_speed.to_dict()}")

        # A speed computed on the assumed (canonical) camera is never a measurement
        failure_codes = []
        if canonical_calibration:
            failure_codes.append("CALIBRATION_NOT_MEASURED: assumed camera model, no real calibration.")
        if not ball_track:
            failure_codes.append("NO_DELIVERY_BALL_TRACK: no candidate track behaves like a delivered ball.")

        if bounce_speed is not None and not bounce_speed.success:
            failure_codes.append(f"BOUNCE_FIT_FAILED: {bounce_speed.reason}")

        # What the strict 3D method produced is kept separately for debugging
        strict_attempt = {
            "quality_control": qc_result.to_dict(),
            "trajectory": trajectory_result,
            "release_speed": release_speed.to_dict() if release_speed else None,
        }
        calibration_method = (
            (getattr(reproj_report, "summary_diagnostics", None) or {}).get("mode", "SUPPLIED_OR_SINGLE_FRAME")
            if reproj_report else "NONE"
        )

        bounce_qc = None
        if bounce_speed is not None and bounce_speed.success:
            # Essential checks come first: no number exists unless they pass
            fit_frames = set(bounce_speed.details["used_frames"])
            fit_frames.add(bounce_speed.details["first_frame_after_bounce"])
            used_times = [o.timestamp_sec for o in ball_track if o.frame_index in fit_frames]
            timestamps_ok = (all(b > a for a, b in zip(used_times, used_times[1:]))
                             and not any(c["frame_index"] in fit_frames for c in loader.ts_manager.corrections))
            bounce_qc = qc_pipeline.audit_bounce_estimate(
                bounce_speed, reproj_report, calibration_method,
                release_detected=release_detection["detected"], is_camera_stable=is_camera_stable,
                is_timestamp_valid=timestamps_ok, video_fps=metadata.fps,
                calibration_problem=camera_implausibility(camera_model, max(metadata.width, metadata.height)),
            )
            qc_result = bounce_qc
            if bounce_qc.status == "NOT_MEASURED":
                reason = bounce_qc.rejection_reason
                bounce_speed.success, bounce_speed.reason = False, reason
                bounce_speed.speed_kmh = bounce_speed.uncertainty_kmh = bounce_speed.velocity_m_s = None
                failure_codes.append(f"ESSENTIAL_CHECK_FAILED: {reason}")

        if bounce_speed is not None and bounce_speed.success:
            # An estimate from real observations; not validated against radar, so never MEASURED
            speed, unc = bounce_speed.speed_kmh, bounce_speed.uncertainty_kmh
            release_speed = ReleaseSpeedResult(
                speed_km_h=speed, speed_m_s=round(speed / 3.6, 2), uncertainty_km_h=unc,
                ci_95_lower_km_h=None, ci_95_upper_km_h=None,  # no statistically justified interval
                velocity_vector_m_s=bounce_speed.velocity_m_s, c1_release_pos_m=bounce_speed.release_position_m,
                release_timestamp_sec=None,  # the release moment was not what this speed refers to
                speed_reference=EARLY_FLIGHT, reference_timestamp_sec=bounce_speed.release_time_sec,
                is_valid=True, status="ESTIMATED",
                rejection_reason="ESTIMATED early-flight speed: bounce-anchored fit, not validated against radar.",
                elevation_deg=float(np.degrees(np.arctan2(
                    bounce_speed.velocity_m_s[2], np.hypot(*bounce_speed.velocity_m_s[:2])))),
                azimuth_deg=float(np.degrees(np.arctan2(*bounce_speed.velocity_m_s[:2]))),
                calculation_logs=[
                    f"Bounce-anchored fit on {bounce_speed.points_used} ball positions, "
                    f"error {bounce_speed.rmse_px}px.",
                    f"Estimated early-flight speed at the first used observation (frame "
                    f"{bounce_speed.release_frame}), not at the release.",
                ],
            )
            c1_c2_result = None
            framewise_report = None
        # No substitute speed: a failed measurement is reported as NOT_MEASURED with no number
        elif failure_codes or not qc_result.is_measured or release_speed is None:
            release_speed = None
            c1_c2_result = None
            framewise_report = None
            qc_result.status = "NOT_MEASURED"
            qc_result.is_measured = False
            reasons = failure_codes + ([qc_result.rejection_reason]
                                       if qc_result.rejection_reason and qc_result is not bounce_qc else [])
            qc_result.rejection_reason = " | ".join(reasons) or "Speed could not be computed."
            qc_result.all_failures.extend(code.split(":")[0] for code in failure_codes)
        else:
            release_speed.speed_reference = DETECTED_RELEASE

        # Log status
        if qc_result.is_measured:
            self.logger.info(
                f"MEASUREMENT SUCCESSFUL: Release speed = {release_speed.speed_km_h:.1f} km/h "
                f"(+- {release_speed.uncertainty_km_h:.1f} km/h), QC Score = {qc_result.quality_score:.0f}/100"
            )
            if c1_c2_result is not None and c1_c2_result.is_valid:
                self.logger.info(
                    f"C1-C2 Baseline Speed = {c1_c2_result.average_speed_km_h:.1f} km/h "
                    f"over {c1_c2_result.distance_3d_m:.2f} m"
                )
        else:
            self.logger.info(f"{qc_result.status}: {qc_result.rejection_reason}"
                             + (f" Speed = {release_speed.speed_km_h:.1f} km/h" if release_speed else ""))

        # 8. Generate Outputs
        if progress_callback:
            progress_callback(85.0, "Generating audit reports (JSON & Excel)")
        base_name = os.path.splitext(metadata.file_name)[0]
        json_out_path = os.path.join(results_dir, f"{base_name}_report.json")
        excel_out_path = os.path.join(results_dir, f"{base_name}_summary.xlsx")
        final_vid_path = os.path.join(results_dir, f"{base_name}_final.mp4")
        diag_vid_path = os.path.join(results_dir, f"{base_name}_diagnostic.mp4")

        # Candidate filtering and tracking audit (added under extra_info; existing keys unchanged)
        diagnostics = det_mgr.get_candidate_diagnostics()
        selected = pred_mgr.get_real_detected_points()
        diagnostics["tracking"] = {
            "tracker_selected_observations": [
                {
                    "frame_index": pt.frame_index,
                    "center": [round(c, 2) for c in pt.observation.center],
                    "width": round(pt.observation.width, 2),
                    "height": round(pt.observation.height, 2),
                    "confidence": round(pt.observation.confidence, 4),
                    "detection_source": pt.observation.detection_source,
                }
                for pt in selected if pt.observation is not None
            ],
            "detector_backed_points": len(selected),
            "predicted_points": len(pred_mgr.get_predicted_points()),
            "interpolated_points": 0,
        }

        decoded = [f["frame_index"] for f in processed_frames]
        missing = sorted(set(range(start_frame, end_frame)) - set(decoded))
        if missing:
            self.logger.warning(f"{len(missing)} frames in the delivery window could not be decoded.")
        processing_diagnostics = {
            "total_video_frames": metadata.total_frames,
            "recording_fps": round(metadata.fps, 5),
            "fps_note": "Container frame rate; the capture rate of slow-motion exports is not read.",
            "frame_index_base": 0,
            "delivery_window": window.to_dict(),
            "track_selection": track_selection,
            "guided_search": {
                "added_count": len(guided_added), "added": guided_added,
                "candidates_examined": len(guided_records), **guided_timing,
            },
            "ball_inference_total_sec": round(
                diagnostics["ball_inference_time"]["total_sec"] + guided_timing["inference_sec"], 3),
            "probable_release_frame": window.probable_release_frame,
            "release_detection": release_detection,
            "frame_stride": step_stride,
            "total_processed_frames": len(processed_frames),
            "missing_or_skipped_frames": missing,
            "timestamps": {
                **loader.ts_manager.summary(),
                "corrections": loader.ts_manager.corrections,
                "frames": processed_frames,
            },
            "detection_counts": {
                "raw": diagnostics["total_raw_candidates"],
                "accepted": diagnostics["accepted_raw_candidates"],
                "rejected": diagnostics["rejected_raw_candidates"],
                "accepted_after_nms": diagnostics["accepted_after_nms"],
                "tracker_selected": len(selected),
                "guided_candidates": len(guided_records),
                "guided_accepted": len(guided_added),
            },
            "speed_is_physical_measurement": bool(qc_result.is_measured),
        }

        if bounce_speed is not None and bounce_speed.success:
            speed_method = "BOUNCE_ANCHORED_3D_FIT"
        elif release_speed is not None:
            speed_method = "STRICT_3D_TRAJECTORY"
        else:
            speed_method = "NONE"
        runtime = {
            "accuracy_engine_version": ACCURACY_ENGINE_VERSION,
            "source_module": os.path.abspath(__file__),
            "run_id": run_id,
            "input_file_hash": metadata.file_hash,
            "original_fps": round(metadata.fps, 5),
            "frame_stride": step_stride,
            "processing_window": [start_frame, end_frame - 1],
            "total_processed_frames": len(processed_frames),
            "accepted_ball_observations": diagnostics["accepted_raw_candidates"],
            "rejected_ball_observations": diagnostics["rejected_raw_candidates"],
            "calibration_method": (reproj_report.summary_diagnostics or {}).get("mode", "SUPPLIED_OR_SINGLE_FRAME")
            if reproj_report else None,
            "calibration_is_real": not canonical_calibration,
            "release_detection": release_detection,
            "strict_trajectory_valid": bool(trajectory_result is not None and trajectory_result.is_valid),
            "speed_method": speed_method,
            "status": qc_result.status,
            "fallback_executed": False,
        }
        self.logger.info(f"Runtime summary: {runtime}")

        # Everything reported as the result belongs to the active method
        bounce_active = speed_method == "BOUNCE_ANCHORED_3D_FIT"
        # Without a reported speed there is no active trajectory; the failed attempt is kept aside
        has_speed = release_speed is not None
        active_trajectory = trajectory_result if has_speed else None
        active_points = trajectory_result.fitted_3d_points if has_speed and trajectory_result else None
        if bounce_active:
            active_points = bounce_speed.details["fitted_points"]
            active_trajectory = {
                "method": speed_method, "status": "ESTIMATED", "is_valid": True,
                "rmse_pixels": bounce_speed.rmse_px,
                "initial_position_m": bounce_speed.release_position_m,
                "initial_velocity_m_s": bounce_speed.velocity_m_s,
                "bounce_position_m": bounce_speed.bounce_position_m,
                "fitted_3d_points": active_points,
            }
        speed_reference = release_speed.speed_reference if release_speed is not None else None
        label = speed_label(speed_reference, release_detection["detected"])
        candidate_lineage = self._candidate_lineage(
            det_mgr.raw_ball_observations, candidates_by_frame, guided_records, ball_track, kalman_decisions,
            set(bounce_speed.details.get("used_frames", [])) if bounce_speed else set())
        accuracy = {
            "run_id": run_id,
            "active_speed_method": speed_method,
            "speed_reference": speed_reference,
            "actual_release_frame": release_detection["frame_index"],
            "first_tracked_ball_frame": ball_track[0].frame_index if ball_track else None,
            "last_tracked_ball_frame": ball_track[-1].frame_index if ball_track else None,
            "tracked_observations": len(ball_track),
            "calibration_method": calibration_method,
            "camera": (getattr(reproj_report, "summary_diagnostics", None) or {}).get("camera")
            if reproj_report else None,
            "calibration_reprojection_error_px": reproj_report.mean_error_px if reproj_report else None,
            "bounce_fit": bounce_speed.to_dict() if bounce_speed else None,
            "quality_breakdown": qc_result.to_dict(),
        }
        if bounce_active:
            accuracy.update({
                "first_used_observation_frame": bounce_speed.release_frame,
                "bounce_frame": bounce_speed.bounce_frame,
                "fitted_bounce_time_sec": bounce_speed.details["fitted_bounce_time_sec"],
                "used_observations": bounce_speed.points_used,
                "missing_frames": bounce_speed.details["missing_frames"],
                "flight_path_to_bounce_m": bounce_speed.details["flight_path_to_bounce_m"],
                "reprojection_rmse_px": bounce_speed.rmse_px,
                "velocity_m_s": bounce_speed.velocity_m_s,
                "uncertainty": bounce_speed.details["uncertainty"],
            })

        # JSON Report
        generate_json_report(
            output_path=json_out_path,
            metadata=metadata,
            camera_model=camera_model,
            reprojection_report=reproj_report,
            release_event=release_event,
            trajectory_result=active_trajectory,
            release_speed=release_speed,
            c1_c2_result=c1_c2_result,
            qc_result=qc_result,
            extra_info={
                "accuracy_diagnostics": accuracy,
                "failed_calculations": {"strict_3d": strict_attempt} if bounce_active or not has_speed else {},
                "radar_speed": radar_speed,
                "runtime": runtime,
                "candidate_diagnostics": diagnostics,
                "bounce_speed": bounce_speed.to_dict() if bounce_speed else None,
                "processing_diagnostics": processing_diagnostics,
                "candidate_lineage": candidate_lineage,
            },
            framewise_report=framewise_report,
            raw_observations=det_mgr.raw_ball_observations,
            reconstructed_3d_points=active_points
        )

        # Excel Report
        excel_writer = ExcelReportWriter(excel_out_path)
        excel_writer.add_delivery_row({
            "filename": metadata.file_name,
            "radar_speed": radar_speed,
            "calculated_speed": release_speed.speed_km_h if release_speed else None,
            "speed_reference": speed_reference,
            "release_detected": release_detection["detected"],
            "c1_c2_speed": c1_c2_result.average_speed_km_h if c1_c2_result else None,
            "calibration_status": (
                "VALID" if (reproj_report and reproj_report.is_acceptable and not canonical_calibration)
                else "ESTIMATED"
            ),
            "reprojection_error_px": reproj_report.mean_error_px if reproj_report else None,
            "detected_frames": bounce_speed.points_used if bounce_active else len(pred_mgr.get_real_detected_points()),
            "predicted_frames": 0 if bounce_active else
            len(pred_mgr.history) - len(pred_mgr.get_real_detected_points()),
            "release_confidence": release_event.confidence
            if release_event is not None and release_detection["detected"] else None,
            "trajectory_rmse_px": bounce_speed.rmse_px if bounce_active else (
                trajectory_result.rmse_pixels if trajectory_result else None),
            "speed_uncertainty_kmh": release_speed.uncertainty_km_h if release_speed else None,
            "final_status": qc_result.status,
            "rejection_reason": qc_result.rejection_reason,
        })
        excel_writer.save()

        # Frame where the ball leaves the hand: the speed overlay is timed from here
        speed_anchor_frame = self.speed_overlay_anchor_frame(
            release_event, None, metadata.fps, metadata.total_frames,
            # The first tracked ball position is closer to the release than the window estimate
            probable_release_frame=ball_track[0].frame_index if ball_track else window.probable_release_frame
        )
        anchor_time_sec = (
            loader.ts_manager.get_timestamp(speed_anchor_frame) if speed_anchor_frame is not None else None
        )
        if speed_anchor_frame is not None:
            self.logger.info(
                f"Speed overlay anchored at frame {speed_anchor_frame} "
                f"(t = {anchor_time_sec:.2f}s); it appears 1.0 s later."
            )

        # Videos
        if generate_videos:
            if progress_callback:
                progress_callback(90.0, "Rendering final video with speed overlay")
            self.logger.info("Generating broadcast final video (speed overlay)...")
            generate_final_video(
                input_video_path=video_path,
                output_video_path=final_vid_path,
                qc_result=qc_result,
                release_speed=release_speed,
                fps=metadata.fps,
                release_frame_index=speed_anchor_frame,
                show_delay_after_release_sec=1.0,
                speed_label=label,
            )
            if generate_diagnostic:
                generate_diagnostic_video(
                    input_video_path=video_path,
                    output_video_path=diag_vid_path,
                    camera_model=camera_model,
                    raw_observations=det_mgr.raw_ball_observations,
                    tracked_points=pred_mgr.get_all_points(),
                    release_event=release_event,
                    c1_c2_result=c1_c2_result,
                    # The failed strict trajectory is not drawn next to a bounce-fit speed
                    trajectory_result=None if bounce_active or not has_speed else trajectory_result,
                    release_speed=release_speed,
                    qc_result=qc_result,
                    fps=metadata.fps
                )

        if progress_callback:
            progress_callback(100.0, "Analysis complete")

        return {
            "run_id": run_id,
            "engine_version": ACCURACY_ENGINE_VERSION,
            "speed_method": speed_method,
            "speed_reference": speed_reference,
            "release_detected": release_detection["detected"],
            "status": qc_result.status,
            "release_speed_kmh": release_speed.speed_km_h if release_speed else None,
            "c1_c2_speed_kmh": c1_c2_result.average_speed_km_h if c1_c2_result else None,
            "uncertainty_kmh": release_speed.uncertainty_km_h if release_speed else None,
            "speed_label": label,
            # Only a detected release has a release time; the overlay timing is a separate value
            "release_time_sec": loader.ts_manager.get_timestamp(release_detection["frame_index"])
            if release_detection["detected"] else None,
            "speed_overlay_time_sec": anchor_time_sec,
            "qc_score": qc_result.quality_score,
            "rejection_reason": qc_result.rejection_reason,
            "json_report": json_out_path,
            "excel_report": excel_out_path,
            "final_video": final_vid_path if generate_videos else None,
            "diagnostic_video": diag_vid_path if (generate_videos and generate_diagnostic) else None,
        }


def main():
    parser = argparse.ArgumentParser(description="Cricket Bowling Speed Measurement System")
    parser.add_argument("--video", type=str, required=True, help="Path to cricket video file")
    parser.add_argument("--calibration", type=str, default=None, help="Path to locked calibration JSON")
    parser.add_argument("--calibrate-only", action="store_true", help="Launch calibration UI, save calibration, then exit")
    parser.add_argument("--config-dir", type=str, default="config", help="Path to configuration directory")
    parser.add_argument("--output-dir", type=str, default="storage/results", help="Directory for output files")
    parser.add_argument("--headless", action="store_true", default=True, help="Run without UI prompts (default: True)")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive manual calibration GUI if auto-calibration fails")
    parser.add_argument("--force-manual", action="store_true", help="Bypass automatic stump calibration and force interactive manual 8-point landmark selection")
    parser.add_argument("--radar-speed", type=float, default=None, help="Independent radar gun speed for benchmark comparison")
    parser.add_argument("--no-video-output", action="store_true", help="Skip rendering output MP4 videos")

    args = parser.parse_args()

    pipeline = CricketSpeedPipeline(config_dir=args.config_dir)
    res = pipeline.process_delivery(
        video_path=args.video,
        calibration_path=args.calibration,
        calibrate_only=args.calibrate_only,
        headless=not args.interactive,
        force_manual=args.force_manual,
        radar_speed=args.radar_speed,
        output_dir=args.output_dir,
        generate_videos=not args.no_video_output
    )

    print("\n" + "=" * 60)
    print("CRICKET BOWLING SPEED MEASUREMENT SUMMARY")
    print("=" * 60)
    print(f"Status:             {res.get('status')}")
    if res.get('status') in ("MEASURED", "ESTIMATED"):
        spd = res.get('release_speed_kmh')
        unc = res.get('uncertainty_kmh')
        unc_str = f" (+- {unc:.1f} km/h)" if unc is not None else ""
        spd_str = f"{spd:.1f} km/h" if spd is not None else "N/A"
        print(f"{res.get('speed_label', 'Ball speed')}: {spd_str}{unc_str} [{res.get('status')}]")
        if res.get('c1_c2_speed_kmh'):
            print(f"C1-C2 Avg Speed:    {res.get('c1_c2_speed_kmh'):.1f} km/h")
        if res.get('qc_score') is not None:
            print(f"Quality Score:      {res.get('qc_score'):.0f} / 100")
    if res.get('rejection_reason'):
        print(f"Notes / Reasons:    {res.get('rejection_reason')}")

    print(f"JSON Report:        {res.get('json_report')}")
    print(f"Excel Report:       {res.get('excel_report')}")
    if res.get('final_video'):
        print(f"Final Video:        {res.get('final_video')}")
    if res.get('diagnostic_video'):
        print(f"Diagnostic Video:   {res.get('diagnostic_video')}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()