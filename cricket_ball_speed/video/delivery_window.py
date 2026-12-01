"""
Delivery Window Localizer: finds the part of a video that contains the bowling delivery.

Lightweight first pass on downscaled frames (no YOLO). It looks for a person-shaped moving
region that TRAVELS through the scene (run-up and follow-through), so that a person who only
moves on the spot (radar operator, umpire, bystander) does not select the window. Inside that
track, frames with a raised arm give the probable release region.

This is a heuristic, not pose estimation and not release detection. Whenever the evidence is
weak or ambiguous the whole video is returned.

Assumptions: the camera is static, and the bowler is separable from the static background.
"""

from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple
import math
import cv2
import numpy as np

METHOD_BOWLER_ARM = "TRAVELLING_BOWLER_ARM_RAISE"
METHOD_FULL_VIDEO = "FULL_VIDEO_FALLBACK"


@dataclass
class DeliveryWindowConfig:
    pre_release_sec: float = 1.0
    post_release_sec: float = 1.5
    min_confidence: float = 0.50
    force_full_video: bool = False

    analysis_long_side_px: int = 480
    analysis_rate_hz: float = 30.0
    background_samples: int = 60
    foreground_threshold: int = 25

    # Track qualification. "Heights" means multiples of the region's own median height.
    min_blob_height_ratio: float = 0.08     # of the analysis frame height
    min_track_duration_sec: float = 0.50
    min_travel_heights: float = 0.80        # net travel of the feet
    min_travel_speed_heights: float = 0.50  # net travel per second
    min_directness: float = 0.55            # net travel / path length
    min_median_aspect: float = 1.10         # height / width (upright person)
    ambiguity_ratio: float = 0.70           # second best score / best score
    min_arm_extension: float = 0.10         # arm above shoulders, share of region height

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "DeliveryWindowConfig":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


@dataclass
class DeliveryWindow:
    start_frame: int                        # inclusive
    end_frame: int                          # exclusive
    probable_release_frame: Optional[int]
    method: str
    confidence: float
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["end_frame_exclusive"] = d.pop("end_frame")
        d["end_frame_inclusive"] = self.end_frame - 1
        return d


@dataclass
class _Blob:
    frame: int
    ts: float
    x: float
    y: float
    w: float
    h: float
    arm: float

    @property
    def foot(self) -> Tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h


def _arm_extension(mask: np.ndarray) -> float:
    """
    Share of the region height taken by a narrow part above the shoulders.
    The head alone gives a small value; an arm held overhead gives a larger one.
    """
    widths = mask.sum(axis=1).astype(np.float64)
    if widths.size < 8 or widths.max() <= 0:
        return 0.0
    body = np.nonzero(widths >= 0.5 * np.percentile(widths, 90))[0]
    return float(body[0]) / widths.size if body.size else 0.0


def _preprocess(frame: np.ndarray, long_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(1.0, long_side / float(max(h, w)))
    if s < 1.0:
        frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def _sampled_frames(video_path: str, step: int, cfg: DeliveryWindowConfig, fps: float):
    """Yields (frame_index, timestamp_sec, small_gray) for every step-th frame, read in order."""
    cap = cv2.VideoCapture(video_path)
    idx = 0
    last_ts = -1.0
    try:
        while cap.grab():
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if not math.isfinite(ts) or ts <= last_ts:
                        ts = max(idx / fps, last_ts + step / fps)
                    last_ts = ts
                    yield idx, ts, _preprocess(frame, cfg.analysis_long_side_px)
            idx += 1
    finally:
        cap.release()


def _blobs(gray: np.ndarray, background: np.ndarray, idx: int, ts: float,
           cfg: DeliveryWindowConfig) -> List[_Blob]:
    mask = (cv2.absdiff(gray, background) > cfg.foreground_threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_h = cfg.min_blob_height_ratio * gray.shape[0]
    found = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if h < min_h or w < 4 or area < 0.15 * w * h:
            continue
        found.append(_Blob(idx, ts, x, y, w, h, _arm_extension(labels[y:y + h, x:x + w] == k)))
    return found


def _link_tracks(per_sample: List[List[_Blob]], max_gap_sec: float = 0.20) -> List[List[_Blob]]:
    """Greedy nearest-neighbour linking with limits on position and size change."""
    tracks: List[List[_Blob]] = []
    for blobs in per_sample:
        if not blobs:
            continue
        ts = blobs[0].ts
        pairs = []
        for t_i, track in enumerate(tracks):
            last = track[-1]
            if ts - last.ts > max_gap_sec:
                continue
            for b_i, b in enumerate(blobs):
                ratio = b.h / last.h
                if not 0.65 <= ratio <= 1.55:
                    continue
                dist = math.hypot((b.x + b.w / 2) - (last.x + last.w / 2),
                                  (b.y + b.h / 2) - (last.y + last.h / 2))
                if dist > 0.45 * max(b.h, last.h):
                    continue
                pairs.append((dist / max(b.h, last.h) + abs(math.log(ratio)), t_i, b_i))
        used_t, used_b = set(), set()
        for _, t_i, b_i in sorted(pairs):
            if t_i in used_t or b_i in used_b:
                continue
            tracks[t_i].append(blobs[b_i])
            used_t.add(t_i)
            used_b.add(b_i)
        tracks.extend([b] for i, b in enumerate(blobs) if i not in used_b)
    return tracks


def _smooth_feet(track: List[_Blob], half: int = 2) -> np.ndarray:
    feet = np.array([b.foot for b in track])
    return np.array([np.median(feet[max(0, i - half):i + half + 1], axis=0) for i in range(len(feet))])


def _score_track(track: List[_Blob], cfg: DeliveryWindowConfig) -> Optional[Dict[str, Any]]:
    """Returns track measurements if it looks like a travelling upright person, else None."""
    duration = track[-1].ts - track[0].ts
    if len(track) < 5 or duration < cfg.min_track_duration_sec:
        return None
    med_h = float(np.median([b.h for b in track]))
    aspect = float(np.median([b.h / b.w for b in track]))
    feet = _smooth_feet(track)
    net = float(np.linalg.norm(feet[-1] - feet[0]))
    path = float(np.sum(np.linalg.norm(np.diff(feet, axis=0), axis=1)))
    travel = net / med_h
    speed = travel / duration
    directness = net / path if path > 0 else 0.0
    if (aspect < cfg.min_median_aspect or travel < cfg.min_travel_heights
            or speed < cfg.min_travel_speed_heights or directness < cfg.min_directness):
        return None
    return {
        "track": track,
        "score": travel * directness * min(1.5, speed),
        "start_frame": track[0].frame,
        "end_frame": track[-1].frame,
        "travel_heights": round(travel, 3),
        "travel_speed_heights_per_sec": round(speed, 3),
        "directness": round(directness, 3),
        "median_aspect": round(aspect, 3),
    }


def _arm_raise_peaks(track: List[_Blob], cfg: DeliveryWindowConfig) -> List[Tuple[int, float]]:
    """
    (frame, extension) of raised-arm peaks while the bowler is still large enough to measure
    (at least 40 % of the largest size seen in the track).
    """
    max_h = max(b.h for b in track)
    arm = [b.arm for b in track]
    smooth = [float(np.median(arm[max(0, i - 1):i + 2])) for i in range(len(arm))]
    peaks = []
    for i, b in enumerate(track):
        lo, hi = max(0, i - 3), i + 4
        if b.h >= 0.40 * max_h and smooth[i] >= cfg.min_arm_extension and smooth[i] == max(smooth[lo:hi]):
            if not peaks or b.frame - peaks[-1][0] > (track[1].frame - track[0].frame) * 3:
                peaks.append((b.frame, smooth[i]))
    return peaks


def _on_pitch_share(track: List[_Blob], scale: float, camera_model: Any) -> Optional[float]:
    """Share of foot points whose ground projection lies on or near the pitch."""
    inside = 0
    for b in track:
        u, v = b.foot
        origin, direction = camera_model.back_project_ray(u / scale, v / scale)
        if abs(direction[2]) < 1e-6:
            continue
        lam = -origin[2] / direction[2]
        if lam <= 0:
            continue
        x, y = origin[0] + lam * direction[0], origin[1] + lam * direction[1]
        if abs(x) <= 3.5 and -8.0 <= y <= 25.0:
            inside += 1
    return inside / len(track) if track else None


def locate_delivery(
    video_path: str,
    fps: float,
    total_frames: int,
    config: Optional[DeliveryWindowConfig] = None,
    camera_model: Optional[Any] = None,
    timestamp_to_frame: Optional[Callable[[float], int]] = None,
) -> DeliveryWindow:
    """
    Locates the delivery window. camera_model must only be passed when it comes from a real
    calibration; it is then used to ignore movement away from the pitch.
    """
    cfg = config or DeliveryWindowConfig()
    fps = fps if fps and fps > 0 else 30.0

    def full(reason: str, confidence: float = 0.0, details: Optional[Dict[str, Any]] = None) -> DeliveryWindow:
        return DeliveryWindow(0, total_frames, None, METHOD_FULL_VIDEO, confidence, reason, details or {})

    if cfg.force_full_video:
        return full("Full-video analysis requested by configuration.")
    if total_frames <= int(round((cfg.pre_release_sec + cfg.post_release_sec) * fps)):
        return full("Video is not longer than the delivery window.")

    step = max(1, int(round(fps / cfg.analysis_rate_hz)))

    # Pass 1: static background = per-pixel median of frames spread over the whole video
    bg_every = step * max(1, int(math.ceil(total_frames / float(step * cfg.background_samples))))
    bg_frames = [g for _, _, g in _sampled_frames(video_path, bg_every, cfg, fps)]
    if len(bg_frames) < 5:
        return full("Too few decodable frames to build a background.")
    background = np.median(np.stack(bg_frames), axis=0).astype(np.uint8)
    del bg_frames

    # Pass 2: moving regions over the whole timeline
    per_sample: List[List[_Blob]] = []
    times: Dict[int, float] = {}
    for idx, ts, gray in _sampled_frames(video_path, step, cfg, fps):
        per_sample.append(_blobs(gray, background, idx, ts, cfg))
        times[idx] = ts

    candidates = [c for c in (_score_track(t, cfg) for t in _link_tracks(per_sample)) if c]

    pitch_check = "SKIPPED_NO_REAL_CALIBRATION"
    if camera_model is not None and candidates:
        pitch_check = "APPLIED"
        cap = cv2.VideoCapture(video_path)
        full_long = max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        scale = min(1.0, cfg.analysis_long_side_px / float(full_long))
        for c in candidates:
            c["on_pitch_share"] = _on_pitch_share(c["track"], scale, camera_model)
        candidates = [c for c in candidates if (c["on_pitch_share"] or 0.0) >= 0.5]

    candidates.sort(key=lambda c: c["score"], reverse=True)
    details: Dict[str, Any] = {
        "analysis_frame_step": step,
        "pitch_geometry_check": pitch_check,
        "candidates": [
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k != "track"}
            for c in candidates[:5]
        ],
    }
    if not candidates:
        return full("No travelling person-shaped movement found.", details=details)

    best = candidates[0]
    # Bowler silhouette boxes as shares of the frame size, used to check where a ball track starts
    ah, aw = background.shape[:2]
    bowler_path = [
        {"frame": b.frame, "x": round(b.x / aw, 4), "y": round(b.y / ah, 4),
         "w": round(b.w / aw, 4), "h": round(b.h / ah, 4)}
        for b in best["track"]
    ]
    # A second, separate movement of comparable strength makes the choice ambiguous
    rival = next((c for c in candidates[1:]
                  if c["score"] >= cfg.ambiguity_ratio * best["score"]
                  and (c["start_frame"] > best["end_frame"] or c["end_frame"] < best["start_frame"])), None)
    if rival is not None:
        return full("Two separate movements of similar strength; delivery is ambiguous.", 0.3, details)

    peaks = _arm_raise_peaks(best["track"], cfg)
    details["arm_raise_peaks"] = [{"frame": f, "extension": round(e, 3)} for f, e in peaks]
    if not peaks:
        return full("Travelling person found but no raised-arm movement.", 0.35, details)

    release = max(peaks, key=lambda p: p[1])[0]
    # Heuristic score, deliberately capped: this is not a verified release detection
    travel_term = min(1.0, best["travel_heights"] / 1.5)
    arm_term = min(1.0, max(e for _, e in peaks) / 0.25)
    confidence = round(min(0.75, 0.25 + 0.20 * travel_term + 0.15 * best["directness"] + 0.20 * arm_term), 3)
    if confidence < cfg.min_confidence:
        return full(f"Delivery confidence {confidence:.2f} is below {cfg.min_confidence:.2f}.", confidence, details)

    # The window covers every raised-arm candidate, not only the strongest one
    first_ts = times[min(f for f, _ in peaks)] - cfg.pre_release_sec
    last_ts = times[max(f for f, _ in peaks)] + cfg.post_release_sec

    def to_frame(t: float) -> int:
        if timestamp_to_frame is not None:
            return timestamp_to_frame(t)
        sampled = sorted(times)
        stamps = [times[i] for i in sampled]
        if t <= stamps[-1]:
            return int(round(float(np.interp(t, stamps, sampled))))
        return int(round(sampled[-1] + (t - stamps[-1]) * fps))

    start = max(0, to_frame(first_ts))
    end = min(total_frames, to_frame(last_ts) + 1)
    details["bowler_path"] = bowler_path
    return DeliveryWindow(
        start, end, int(release), METHOD_BOWLER_ARM, confidence,
        "Window covers all raised-arm positions of the travelling bowler, with margins.", details
    )
