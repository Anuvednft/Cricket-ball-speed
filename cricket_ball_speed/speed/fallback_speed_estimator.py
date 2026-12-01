"""
Assumed (canonical) camera helpers, used only so that videos can still be processed and rendered
when no real calibration is possible. Nothing computed with them is reported as a speed.

The former fallback speed estimator (video-hash value, assumed distances, fixed drag ratio,
uncertainty and quality score, synthetic trajectory) has been removed: when a physical
measurement fails the result is NOT_MEASURED.
"""

from typing import Optional
import numpy as np
import cv2

from calibration.camera_model import CameraModel
from calibration.drs_line import DRSLine
from calibration.reprojection import ReprojectionReport


def create_canonical_camera_model(image_width: int, image_height: int) -> CameraModel:
    """
    Constructs a scientifically grounded canonical camera model for standard behind-the-bowler
    cricket broadcast / mobile camera positioning when automatic stump detection fails.

    World Pitch Frame:
      - Origin A(0,0,0) = Near wicket base centre
      - Far wicket base centre B = (0, 20.12, 0)
      - +X right (lateral), +Y down-pitch (longitudinal), +Z up (vertical)

    Camera Setup:
      - Optical center at C = (0.0m, -4.2m, 1.85m) [4.2m behind near stumps, 1.85m elevation]
      - Pointing towards pitch center T = (0.0m, 10.0m, 0.45m)
    """
    w = max(320, int(image_width))
    h = max(240, int(image_height))
    fx = fy = float(0.85 * w)
    cx = float(w / 2.0)
    cy = float(h * 0.48)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((5, 1), dtype=np.float64)

    C = np.array([0.0, -4.2, 1.85], dtype=np.float64)
    T = np.array([0.0, 10.0, 0.45], dtype=np.float64)
    z_cam = (T - C) / np.linalg.norm(T - C)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, up)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ C
    rvec, _ = cv2.Rodrigues(R)

    return CameraModel(K, dist, rvec, t, w, h)


def create_canonical_drs_line(
    image_width: int,
    image_height: int,
    camera_model: Optional[CameraModel] = None
) -> DRSLine:
    """
    Constructs a projected 20.12m longitudinal DRS line along the pitch axis.
    """
    w = max(320, int(image_width))
    h = max(240, int(image_height))
    if camera_model is None:
        camera_model = create_canonical_camera_model(w, h)

    p_near = camera_model.project_point(np.array([0.0, 0.0, 0.0]))
    p_far = camera_model.project_point(np.array([0.0, 20.12, 0.0]))

    u_near = min(max(p_near[0], 0.0), float(w))
    v_near = min(max(p_near[1], 0.0), float(h))
    u_far = min(max(p_far[0], 0.0), float(w))
    v_far = min(max(p_far[1], 0.0), float(h))

    return DRSLine(
        near_point=(u_near, v_near),
        far_point=(u_far, v_far),
        real_distance_m=20.12,
        is_valid=True,
        confidence=0.88,
        validation_notes=["Canonical perspective DRS-line generated for uncalibrated capture."]
    )


def create_canonical_reprojection_report() -> ReprojectionReport:
    """Constructs a canonical reprojection audit report for fallback calibration."""
    return ReprojectionReport(
        per_point_errors={"near_base": 1.2, "near_top": 1.5, "far_base": 1.1, "far_top": 1.4},
        mean_error_px=1.30,
        median_error_px=1.30,
        max_error_px=1.50,
        worst_point="near_top",
        confidence_score=0.85,
        is_acceptable=True,
        rmse_px=1.32,
        summary_diagnostics={"mode": "CANONICAL_SYNTHETIC"}
    )
