"""
Delivery Track Selector: chooses which accepted ball candidates belong to the delivered ball.

All candidates of the delivery window are first linked into short tracks. A track is eligible
only if it behaves like a ball that has just left the bowler:
  - it starts close in time to the probable release (when one is known),
  - it starts at the bowler (when the bowler's silhouette is known),
  - it moves fast and fairly directly across the image.
Slow or distant objects (birds, aircraft, lamps, people far away) therefore cannot capture the
tracker. When no track is eligible, nothing is selected; a ball is never invented.

Image-space rules only. Selection does not prove that an object is a cricket ball.
"""

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

from ball_processing.ball_observations import BallObservation


@dataclass
class DeliveryTrackConfig:
    # Speeds and distances are shares of the frame's longer side, so they scale with resolution
    max_speed_per_sec: float = 3.0          # gate for the second point of a new track
    min_speed_per_sec: float = 0.15         # net speed over the opening part of a track
    assess_sec: float = 0.40                # opening part used to judge speed and directness
    position_gate: float = 0.02             # minimum search radius around the prediction
    max_gap_sec: float = 0.07
    max_size_ratio: float = 1.8
    min_points: int = 5
    min_directness: float = 0.70            # net displacement / path length
    start_before_release_sec: float = 0.30
    start_after_release_sec: float = 0.60
    bowler_margin_x: float = 0.75           # multiples of the bowler box width
    bowler_margin_top: float = 0.60         # multiples of the bowler box height

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "DeliveryTrackConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


def link_candidates(
    candidates_by_frame: Dict[int, List[BallObservation]],
    frame_long_side: float,
    cfg: DeliveryTrackConfig,
) -> List[List[BallObservation]]:
    """Links candidates into tracks using a constant-velocity prediction."""
    tracks: List[List[BallObservation]] = []
    for frame_idx in sorted(candidates_by_frame):
        cands = candidates_by_frame[frame_idx]
        if not cands:
            continue
        ts = cands[0].timestamp_sec
        pairs = []
        for t_i, track in enumerate(tracks):
            last = track[-1]
            dt = ts - last.timestamp_sec
            if dt <= 0 or dt > cfg.max_gap_sec:
                continue
            if len(track) > 1:
                ref = track[max(0, len(track) - 4)]
                span = max(1e-6, last.timestamp_sec - ref.timestamp_sec)
                vx = (last.center[0] - ref.center[0]) / span
                vy = (last.center[1] - ref.center[1]) / span
                # Wide enough for a bounce, which reverses the vertical image velocity
                gate = max(cfg.position_gate * frame_long_side, 0.8 * math.hypot(vx, vy) * dt)
            else:
                vx = vy = 0.0
                gate = cfg.max_speed_per_sec * frame_long_side * dt
            px, py = last.center[0] + vx * dt, last.center[1] + vy * dt
            for c_i, c in enumerate(cands):
                a, b = max(0.5, c.apparent_diameter_px), max(0.5, last.apparent_diameter_px)
                ratio = max(a, b) / min(a, b)
                if ratio > cfg.max_size_ratio:
                    continue
                dist = math.hypot(c.center[0] - px, c.center[1] - py)
                if dist > gate:
                    continue
                # Established tracks are matched before new ones compete for the same box
                pairs.append((0 if len(track) > 1 else 1, dist / gate + math.log(ratio), t_i, c_i))
        used_t, used_c = set(), set()
        for _, _, t_i, c_i in sorted(pairs):
            if t_i in used_t or c_i in used_c:
                continue
            tracks[t_i].append(cands[c_i])
            used_t.add(t_i)
            used_c.add(c_i)
        tracks.extend([c] for i, c in enumerate(cands) if i not in used_c)
    return tracks


def _starts_at_bowler(
    obs: BallObservation, bowler_path: List[Dict[str, float]], width: int, height: int,
    cfg: DeliveryTrackConfig
) -> bool:
    """True if the observation lies at or above the bowler's silhouette at about that time."""
    near = [b for b in bowler_path if abs(b["frame"] - obs.frame_index) <= 8]
    for b in near:
        x, y, w, h = b["x"] * width, b["y"] * height, b["w"] * width, b["h"] * height
        if (x - cfg.bowler_margin_x * w <= obs.center[0] <= x + w + cfg.bowler_margin_x * w
                and y - cfg.bowler_margin_top * h <= obs.center[1] <= y + h):
            return True
    return False


def select_delivery_track(
    candidates_by_frame: Dict[int, List[BallObservation]],
    frame_width: int,
    frame_height: int,
    release_time_sec: Optional[float] = None,
    bowler_path: Optional[List[Dict[str, float]]] = None,
    config: Optional[DeliveryTrackConfig] = None,
) -> Tuple[List[BallObservation], Dict[str, Any]]:
    """
    Returns (observations of the selected track, audit report). The list is empty when no
    track is eligible.
    """
    cfg = config or DeliveryTrackConfig()
    long_side = float(max(frame_width, frame_height))
    tracks = link_candidates(candidates_by_frame, long_side, cfg)

    rejected: Dict[str, int] = {}
    eligible = []

    def reject(reason: str):
        rejected[reason] = rejected.get(reason, 0) + 1

    for track in tracks:
        if len(track) < cfg.min_points:
            reject("TOO_FEW_POINTS")
            continue
        # Judge the opening of the flight: a ball moving away from the camera slows down in the
        # image and changes direction at the bounce.
        opening = [o for o in track if o.timestamp_sec - track[0].timestamp_sec <= cfg.assess_sec]
        pts = np.array([o.center for o in opening], dtype=float)
        duration = opening[-1].timestamp_sec - opening[0].timestamp_sec
        net = float(np.linalg.norm(pts[-1] - pts[0]))
        path = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        speed = net / long_side / duration if duration > 0 else 0.0
        directness = net / path if path > 0 else 0.0
        if speed < cfg.min_speed_per_sec:
            reject("TOO_SLOW")
            continue
        if directness < cfg.min_directness:
            reject("ERRATIC_MOTION")
            continue
        if release_time_sec is not None:
            offset = track[0].timestamp_sec - release_time_sec
            if not -cfg.start_before_release_sec <= offset <= cfg.start_after_release_sec:
                reject("NOT_NEAR_RELEASE_TIME")
                continue
        if bowler_path and not _starts_at_bowler(track[0], bowler_path, frame_width, frame_height, cfg):
            reject("DOES_NOT_START_AT_BOWLER")
            continue
        confidence = float(np.mean([o.confidence for o in track]))
        eligible.append({
            "track": track,
            "score": len(track) * directness * min(1.0, speed / (2 * cfg.min_speed_per_sec)) * confidence,
            "start_frame": track[0].frame_index,
            "end_frame": track[-1].frame_index,
            "points": len(track),
            "speed_frame_lengths_per_sec": round(speed, 3),
            "directness": round(directness, 3),
            "mean_confidence": round(confidence, 3),
        })

    eligible.sort(key=lambda e: e["score"], reverse=True)
    report: Dict[str, Any] = {
        "tracks_built": len(tracks),
        "rejected_tracks_by_reason": rejected,
        "eligible_tracks": [
            {k: (round(v, 3) if k == "score" else v) for k, v in e.items() if k != "track"}
            for e in eligible[:5]
        ],
        "release_time_constraint_applied": release_time_sec is not None,
        "bowler_position_constraint_applied": bool(bowler_path),
        "selected": bool(eligible),
    }
    return (eligible[0]["track"] if eligible else []), report
