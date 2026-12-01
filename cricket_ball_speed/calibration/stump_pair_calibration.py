"""
Stump Pair Calibration: calibrates a static behind-the-bowler camera from both wickets.

1. Stumps are detected on several full frames spread over the whole video.
2. Detections touching the image border are ignored, and a wicket must be seen repeatedly at the
   same place, so one-off false boxes cannot become a wicket.
3. The top and bottom of each wicket are refined from the white stump pixels.
4. A pinhole camera (focal length, position, yaw, pitch) is solved from the four points.
5. Four points fit almost any wicket pair with a tiny reprojection error, so a solution is accepted
   only if the camera itself is plausible for a behind-the-bowler recording. Candidate pairs are
   tried from the most persistent detections to weaker ones.

Assumptions: camera static and level (no roll), principal point at the image centre, no lens
distortion, white stumps 0.711 m high, wickets 20.12 m apart.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import math
import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera_model import CameraModel
from .drs_line import DRSLine

Box = Tuple[float, float, float, float]


@dataclass
class StumpPairResult:
    success: bool
    message: str
    camera_model: Optional[CameraModel] = None
    drs_line: Optional[DRSLine] = None
    image_points: Optional[Dict[str, Tuple[float, float]]] = None
    mean_error_px: Optional[float] = None
    camera: Optional[Dict[str, float]] = None
    per_point_errors_px: Optional[Dict[str, float]] = None


def build_camera(params: np.ndarray, width: int, height: int) -> CameraModel:
    """params = [focal_px, x, y, z, yaw, pitch_down]; world +X right, +Y down-pitch, +Z up."""
    f, x, y, z, yaw, pitch = (float(p) for p in params)
    forward = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
    right = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    down = np.cross(forward, right)
    R = np.vstack([right, down, forward])
    t = -R @ np.array([x, y, z])
    rvec, _ = cv2.Rodrigues(R)
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
    return CameraModel(K, np.zeros((5, 1)), rvec, t, width, height)


def solve_camera(
    points: np.ndarray, width: int, height: int,
    pitch_length_m: float = 20.12, stump_height_m: float = 0.711
) -> Tuple[np.ndarray, np.ndarray]:
    """points: near top, near base, far top, far base. Returns (params, per-point error px)."""
    world = np.array([[0, 0, stump_height_m], [0, 0, 0],
                      [0, pitch_length_m, stump_height_m], [0, pitch_length_m, 0]], dtype=float)

    def residuals(p):
        cam = build_camera(p, width, height)
        return (np.array([cam.project_point(w) for w in world]) - points).ravel()

    long_side = float(max(width, height))
    sol = least_squares(
        residuals, [long_side, 0.0, -5.0, 1.5, 0.0, 0.05],
        bounds=([0.3 * long_side, -8.0, -40.0, 0.3, -0.6, -0.5], [5.0 * long_side, 8.0, -0.5, 8.0, 0.6, 0.8]),
        x_scale=[500.0, 1.0, 1.0, 0.5, 0.05, 0.05],
    )
    return sol.x, np.linalg.norm(sol.fun.reshape(4, 2), axis=1)


def camera_implausibility(camera: CameraModel, long_side: float) -> Optional[str]:
    """
    Reason why a camera cannot be a hand-held or tripod camera behind the bowler, else None.
    World origin is the near wicket base; +Y points down the pitch.
    """
    x, y, z = (float(v) for v in camera.optical_centre)
    focal = float(camera.fx) / float(long_side)
    if not 0.5 <= focal <= 2.0:
        return f"focal length is {focal:.2f} x the frame size (expected 0.5 to 2.0)"
    if not 1.0 <= -y <= 12.0:
        return f"camera is {-y:.1f} m behind the near wicket (expected 1 to 12)"
    if not 0.6 <= z <= 3.5:
        return f"camera height is {z:.2f} m (expected 0.6 to 3.5)"
    if abs(x) > 3.0:
        return f"camera is {abs(x):.1f} m to the side of the wickets (expected at most 3)"
    return None


def calibration_assumptions(pitch_length_m: float, stump_height_m: float) -> Dict[str, Any]:
    """What a behind-the-bowler wicket calibration takes as given. None of this is measured."""
    return {
        "wicket_to_wicket_m": pitch_length_m,
        "stump_height_m": stump_height_m,
        "principal_point": "image centre",
        "square_pixels": True,
        "lens_distortion": "none",
        "camera_roll": "zero",
        "ground": "level plane",
        "camera": "static",
        "wickets": "both centred on the pitch axis",
        "note": "A small residual on the fitted wicket points does not show that depth is accurate.",
    }


def wicket_perturbation(
    camera: CameraModel, image_points: Optional[Dict[str, Tuple[float, float]]],
    width: int, height: int, pitch_length_m: float = 20.12, stump_height_m: float = 0.711,
    noise_ratio: float = 0.0008, max_mean_error_px: float = 6.0,
) -> Tuple[Optional[Callable[[np.random.Generator], CameraModel]], Dict[str, Any]]:
    """
    Calibration uncertainty, the same way for every calibration route: the vertical image position
    of the four wicket points is perturbed and a camera re-solved. Points detected by the
    calibration are used when available, otherwise they are projected with the active camera.
    Returns (None, info) when a camera cannot be re-solved from those points.
    """
    names = ["near_top", "near_base", "far_top", "far_base"]
    if image_points and all(n in image_points for n in names):
        base, source = np.array([image_points[n] for n in names], dtype=float), "detected wicket points"
    else:
        world = ([0, 0, stump_height_m], [0, 0, 0], [0, pitch_length_m, stump_height_m], [0, pitch_length_m, 0])
        base = np.array([camera.project_point(np.array(w, dtype=float)) for w in world], dtype=float)
        source = "wicket points projected with the active camera"
    sigma = noise_ratio * max(width, height)
    info = {"point_source": source, "vertical_noise_px": round(sigma, 2), "assessed": False}
    if not np.all(np.isfinite(base)):
        return None, {**info, "reason": "wicket points are not finite"}
    _, errors = solve_camera(base, width, height, pitch_length_m, stump_height_m)
    if float(errors.mean()) > max_mean_error_px:
        return None, {**info, "reason": f"a camera re-solved from these points misses them by {errors.mean():.1f}px"}

    def perturbed(rng: np.random.Generator) -> CameraModel:
        noisy = base + rng.normal(0.0, sigma, base.shape) * [0, 1]
        params, _ = solve_camera(noisy, width, height, pitch_length_m, stump_height_m)
        return build_camera(params, width, height)

    return perturbed, {**info, "assessed": True}


def _iou(a: Box, b: Box) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def cluster_boxes(per_frame: List[List[Tuple[Box, float]]], min_frames: int) -> List[Dict[str, Any]]:
    """
    Groups boxes found at the same place on different frames; keeps persistent groups.
    Occlusion only shortens a wicket, so each frame contributes its tallest box
    and the group extent comes from the tallest consistent frames.
    """
    clusters: List[Dict[str, Any]] = []
    for f_i, detections in enumerate(per_frame):
        for box, conf in sorted(detections, key=lambda d: d[0][3] - d[0][1], reverse=True):
            match = next((c for c in clusters if _iou(c["box"], box) >= 0.5), None)
            if match is None:
                clusters.append({"box": box, "by_frame": {f_i: (box, conf)}})
            elif f_i not in match["by_frame"]:
                match["by_frame"][f_i] = (box, conf)
    kept = []
    for c in clusters:
        if len(c["by_frame"]) < min_frames:
            continue
        frames = sorted(c["by_frame"])
        boxes = np.array([c["by_frame"][f][0] for f in frames], dtype=float)
        heights = boxes[:, 3] - boxes[:, 1]
        full = heights >= 0.93 * np.percentile(heights, 90)
        c["box"] = tuple(np.median(boxes[full], axis=0))
        c["full_frames"] = [f for f, keep in zip(frames, full) if keep]
        c["score"] = len(frames) * float(np.mean([c["by_frame"][f][1] for f in frames]))
        kept.append(c)
    return kept


def wicket_pairs(clusters: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(near, far) pairs, best first: far wicket clearly smaller, higher in the image, roughly in line."""
    pairs = []
    for near in clusters:
        for far in clusters:
            nx1, ny1, nx2, ny2 = near["box"]
            fx1, fy1, fx2, fy2 = far["box"]
            if (ny2 - ny1) < 1.8 * (fy2 - fy1) or fy2 >= ny2:
                continue
            if abs((nx1 + nx2) / 2 - (fx1 + fx2) / 2) > 1.5 * (ny2 - ny1):
                continue
            pairs.append((near, far))
    return sorted(pairs, key=lambda p: p[0]["score"] * p[1]["score"], reverse=True)


def refine_extent(frame: np.ndarray, box: Box) -> Tuple[float, float, float]:
    """
    Returns (centre_x, top_y, bottom_y) of the white stumps inside a detector box.
    Falls back to the box edges when the white pixels do not give a plausible extent.
    """
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    bh = y2 - y1
    pad = max(2, int(0.04 * bh))
    x1, x2 = max(0, x1), min(w_img, x2)
    top, bottom = max(0, y1 - pad), min(h_img, y2 + pad)
    fallback = ((x1 + x2) / 2.0, float(y1), float(y2))
    crop = frame[top:bottom, x1:x2]
    if crop.size == 0:
        return fallback
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Stumps are brighter than the background on the same image row, whether that is grass or a
    # pale pitch; a painted crease brightens its whole row and therefore ends the stump.
    value = hsv[:, :, 2].astype(np.float32)
    white = (value - np.percentile(value, 40, axis=1, keepdims=True) >= 18.0) & (hsv[:, :, 1] <= 70)
    columns = np.nonzero(white[int(0.35 * len(hsv)):int(0.65 * len(hsv))].mean(axis=0) >= 0.7)[0]
    if columns.size == 0:
        return fallback
    tops, bottoms = [], []
    centre = len(hsv) // 2
    max_hole = max(1, int(0.02 * bh))
    for c in columns:
        rows = np.nonzero(white[:, c])[0]
        runs = np.split(rows, np.nonzero(np.diff(rows) > max_hole + 1)[0] + 1)
        run = next((r for r in runs if r.size and r[0] <= centre <= r[-1]), None)
        if run is not None:
            tops.append(run[0])
            bottoms.append(run[-1] + 1)
    if not tops:
        return fallback
    t, b = top + float(np.median(tops)), top + float(np.median(bottoms))
    if not 0.70 * bh <= b - t <= 1.02 * bh:
        return fallback
    return (x1 + x2) / 2.0, t, b


def calibrate_from_video(
    video_path: str,
    detect: Callable[[np.ndarray], List[Tuple[Box, float]]],
    pitch_length_m: float = 20.12,
    stump_height_m: float = 0.711,
    sample_frames: int = 12,
    min_confidence: float = 0.50,
    max_mean_error_px: float = 6.0,
) -> StumpPairResult:
    """detect(image) must return [(xyxy, confidence)] for stumps in image coordinates."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wanted = sorted(set(np.linspace(0, max(0, total - 1), sample_frames).astype(int).tolist()))
    frames, idx = [], 0
    while wanted and idx <= wanted[-1]:
        if not cap.grab():
            break
        if idx in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(frame)
        idx += 1
    cap.release()
    if len(frames) < 3:
        return StumpPairResult(False, "Too few frames for stump calibration.")

    def usable(box: Box, conf: float, threshold: float) -> bool:
        x1, y1, x2, y2 = box
        edge = 0.005 * max(width, height)
        return (conf >= threshold and y2 - y1 >= 1.2 * (x2 - x1)
                and x1 > edge and x2 < width - edge and y1 > edge and y2 < height - edge)

    detections = [detect(f) for f in frames]
    persistent = max(3, int(math.ceil(0.3 * len(frames))))
    names = ["near_top", "near_base", "far_top", "far_base"]
    rejected: Optional[StumpPairResult] = None

    # Strict first; a distant wicket may be found only on a few frames or with lower confidence
    for threshold, min_frames in ((min_confidence, persistent), (min_confidence, 3), (min_confidence / 2, 3)):
        found = [[d for d in per_frame if usable(*d, threshold)] for per_frame in detections]
        for pair in wicket_pairs(cluster_boxes(found, min_frames)):
            points = []
            for wicket in pair:
                extents = np.array([refine_extent(frames[i], wicket["box"]) for i in wicket["full_frames"]])
                cx, top, bottom = np.median(extents, axis=0)
                points += [(float(cx), float(top)), (float(cx), float(bottom))]
            pts = np.array(points)

            params, errors = solve_camera(pts, width, height, pitch_length_m, stump_height_m)
            mean_err = float(errors.mean())
            camera = dict(zip(["focal_px", "x_m", "y_m", "height_m", "yaw_rad", "pitch_rad"],
                              (round(float(p), 4) for p in params)))
            image_points = dict(zip(names, points))
            model = build_camera(params, width, height)
            problem = (f"reprojection error {mean_err:.1f}px is too high" if mean_err > max_mean_error_px
                       else camera_implausibility(model, max(width, height)))
            if problem:
                rejected = rejected or StumpPairResult(False, f"Wicket pair rejected: {problem}.",
                                                       image_points=image_points, mean_error_px=mean_err,
                                                       camera=camera)
                continue
            drs = DRSLine(near_point=image_points["near_base"], far_point=image_points["far_base"],
                          real_distance_m=pitch_length_m, is_valid=True, confidence=0.9,
                          validation_notes=["DRS line from stump pair calibration."])
            return StumpPairResult(True, "Calibrated from both wickets.", model, drs, image_points,
                                   mean_err, camera, dict(zip(names, (float(e) for e in errors))))

    return rejected or StumpPairResult(False, "Both wickets were not seen consistently.")
