"""
Guided Search: a second look for the ball where the delivery track predicts it.

The full-frame pass cuts each frame into fixed tiles, and the model can miss a ball that is
clearly visible in its tile. For frames without a track point, a small crop around the predicted
position is given to the same model. A detection is accepted only if it has a ball class, passes
the caller's box checks (geometry, static background), is close to the prediction and similar in
size to the last accepted ball. Nothing is interpolated: every added point is a real model
detection. Every candidate examined can be recorded with its decision.
"""

import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from ball_processing.ball_observations import BallObservation

SOURCE = "guided_search"
WRONG_CLASS = "WRONG_CLASS"
OUTSIDE_PREDICTION_GATE = "OUTSIDE_PREDICTION_GATE"
SIZE_MISMATCH = "SIZE_MISMATCH"
NOT_CLOSEST_TO_PREDICTION = "NOT_CLOSEST_TO_PREDICTION"


def extend_track(
    track: List[BallObservation],
    frames: Iterable[Tuple[int, float, np.ndarray]],
    predict: Callable[[np.ndarray], List[Tuple[List[float], float, int]]],
    crop_size: int = 320,
    max_misses: int = 6,
    velocity_points: int = 4,
    gate_px: float = 40.0,
    gate_px_per_missed_frame: float = 20.0,
    max_gate_px: float = 90.0,
    min_size_ratio: float = 0.5,
    max_size_ratio: float = 1.6,
    target_classes: Optional[Sequence[int]] = None,
    reject: Optional[Callable[[List[float], int, int, int], Optional[str]]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    timing: Optional[Dict[str, float]] = None,
) -> Tuple[List[BallObservation], List[Dict[str, Any]]]:
    """
    frames: (frame_index, timestamp_sec, image) in order, starting at or before the first track
    point. predict(image) -> [(xyxy, confidence, class_id)] in crop coordinates.
    reject(bbox, frame_width, frame_height, crop_size) -> rejection reason or None.
    records receives one entry per candidate; timing receives crop count and inference seconds.
    Motion is predicted from elapsed timestamps. Gates are given for a frame 2160 px wide and
    scale with the frame width; a "missed frame" is one nominal frame interval of elapsed time.
    Returns (extended track, description of the added points). Existing points are kept unchanged.
    Frames before the track are not searched. After the last original point the search ends once
    more than max_misses frames in a row give nothing.
    """
    if len(track) < 2:
        return list(track), []
    known = {o.frame_index: o for o in track}
    first, last_known = track[0].frame_index, track[-1].frame_index
    intervals = [(b.timestamp_sec - a.timestamp_sec) / (b.frame_index - a.frame_index)
                 for a, b in zip(track, track[1:]) if b.frame_index > a.frame_index]
    nominal = float(np.median(intervals))
    out: List[BallObservation] = []
    added: List[Dict[str, Any]] = []
    stats = {"crops": 0, "inference_sec": 0.0}
    misses = 0

    for idx, timestamp, image in frames:
        if idx < first:
            continue
        if idx in known:
            out.append(known[idx])
            misses = 0
            continue
        if len(out) < 2:
            continue

        height, width = image.shape[:2]
        scale = width / 2160.0
        last, ref = out[-1], out[-min(velocity_points, len(out))]
        span = last.timestamp_sec - ref.timestamp_sec
        if span <= 0:
            continue
        velocity = (np.array(last.center) - np.array(ref.center)) / span      # px per second
        elapsed = timestamp - last.timestamp_sec
        guess = np.array(last.center) + velocity * elapsed
        missed = max(0.0, elapsed / nominal - 1.0)

        size = min(crop_size, width, height)
        x0 = int(min(max(guess[0] - size / 2, 0), width - size))
        y0 = int(min(max(guess[1] - size / 2, 0), height - size))
        limit = min(gate_px + gate_px_per_missed_frame * missed, max_gate_px) * scale

        started = time.perf_counter()
        detections = predict(image[y0:y0 + size, x0:x0 + size])
        stats["inference_sec"] += time.perf_counter() - started
        stats["crops"] += 1

        examined = []   # (observation, reason, distance)
        for (x1, y1, x2, y2), confidence, class_id in detections:
            bbox = [float(x1 + x0), float(y1 + y0), float(x2 + x0), float(y2 + y0)]
            observation = BallObservation.from_bbox(
                frame_idx=idx, timestamp_sec=timestamp, bbox=bbox, confidence=confidence,
                detection_source=SOURCE)
            ratio = ((x2 - x1) + (y2 - y1)) / max(1.0, last.width + last.height)
            distance = float(np.linalg.norm(np.array(observation.center) - guess))
            if target_classes and class_id not in target_classes:
                reason = WRONG_CLASS
            else:
                reason = reject(bbox, width, height, size) if reject else None
            if reason is None and distance > limit:
                reason = OUTSIDE_PREDICTION_GATE
            if reason is None and not min_size_ratio <= ratio <= max_size_ratio:
                reason = SIZE_MISMATCH
            examined.append((observation, reason, distance))

        passing = [e for e in examined if e[1] is None]
        best = min(passing, key=lambda e: e[2]) if passing else None
        for observation, reason, distance in examined:
            if best is not None and observation is best[0]:
                observation.mark_accepted()
            else:
                observation.mark_rejected(reason or NOT_CLOSEST_TO_PREDICTION)
            if records is not None:
                records.append({**observation.to_dict(), "timestamp_sec": timestamp,
                                "distance_from_prediction_px": round(distance, 1), "observation": observation})

        if best is None:
            misses += 1
            if misses > max_misses and idx > last_known:
                break
            continue

        out.append(best[0])
        added.append({"frame_index": idx, "timestamp_sec": timestamp,
                      "bbox": [round(v, 1) for v in best[0].bbox],
                      "confidence": round(float(best[0].confidence), 3),
                      "distance_from_prediction_px": round(best[2], 1)})
        misses = 0

    if timing is not None:
        timing.update(crops=stats["crops"], inference_sec=round(stats["inference_sec"], 3))
    # Original points after the end of the supplied frames are kept
    end = out[-1].frame_index if out else -1
    out += [o for o in track if o.frame_index > end]
    return out, added
