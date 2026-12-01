"""
Timestamp Manager: Tracks and validates actual frame presentation timestamps (PTS).
Detects variable frame rate (VFR), dropped frames, and timestamp jitter.
"""

from bisect import bisect_left
import math
from typing import List, Optional, Dict, Any
import numpy as np


class TimestampManager:
    """
    Manages presentation timestamps for all decoded video frames.
    Speed calculations require accurate, verified delta-time measurements.
    """

    def __init__(self, nominal_fps: float):
        self.nominal_fps = nominal_fps if nominal_fps > 0 else 60.0
        self.nominal_dt = 1.0 / self.nominal_fps
        self._timestamps: List[float] = [] # timestamps in seconds, ordered by frame index
        self._frame_indices: List[int] = [] # original video frame indices (sorted)
        self._sources: Dict[int, str] = {}
        self._corrections: List[Dict[str, Any]] = []
        self._is_vfr: bool = False
        self._jitter_std: float = 0.0

    # A presentation timestamp further than this from the expected spacing is treated as corrupt.
    # Generous on purpose, so genuine variable-frame-rate gaps are kept.
    MAX_JUMP_SEC = 2.0

    SOURCE_PTS = "PTS"
    SOURCE_EXTRAPOLATED = "EXTRAPOLATED_FROM_NEIGHBOUR"
    SOURCE_NOMINAL = "FRAME_INDEX_OVER_FPS"

    def add_timestamp(self, frame_idx: int, pts_msec: Optional[float] = None) -> float:
        """
        Records the timestamp for an original video frame index.

        pts_msec must belong to this frame, i.e. be read AFTER the frame was decoded.
        Zero is a valid timestamp for frame 0 only. A missing, non-monotonic or implausible
        value is replaced by (nearest known timestamp + frame index difference / fps), or by
        frame_idx / fps when nothing is known yet.
        """
        frame_idx = int(frame_idx)
        pos = bisect_left(self._frame_indices, frame_idx)
        exists = pos < len(self._frame_indices) and self._frame_indices[pos] == frame_idx
        prev_i = pos - 1 if pos > 0 else None
        nxt = pos + 1 if exists else pos
        next_i = nxt if nxt < len(self._frame_indices) else None

        reason = None
        ts_sec = None
        if pts_msec is None or not math.isfinite(pts_msec) or pts_msec < 0 or (pts_msec == 0 and frame_idx != 0):
            reason = "MISSING"
        else:
            ts_sec = pts_msec / 1000.0
            if prev_i is not None:
                gap = (frame_idx - self._frame_indices[prev_i]) * self.nominal_dt
                if ts_sec <= self._timestamps[prev_i]:
                    reason = "NON_MONOTONIC"
                elif ts_sec - self._timestamps[prev_i] > gap + self.MAX_JUMP_SEC:
                    reason = "IMPLAUSIBLE_JUMP"
            # A later frame already recorded (backward seek) with real PTS must stay later
            if reason is None and next_i is not None and ts_sec >= self._timestamps[next_i] \
                    and self._sources.get(self._frame_indices[next_i]) == self.SOURCE_PTS:
                reason = "NON_MONOTONIC"

        source = self.SOURCE_PTS
        if reason is not None:
            raw = ts_sec
            anchor = prev_i if prev_i is not None else next_i
            if anchor is None:
                source = self.SOURCE_NOMINAL
                ts_sec = frame_idx * self.nominal_dt
            else:
                source = self.SOURCE_EXTRAPOLATED
                ts_sec = self._timestamps[anchor] + (frame_idx - self._frame_indices[anchor]) * self.nominal_dt
                ts_sec = max(0.0, ts_sec)
                if prev_i is not None and next_i is not None and ts_sec >= self._timestamps[next_i]:
                    ts_sec = (self._timestamps[prev_i] + self._timestamps[next_i]) / 2.0
            self._corrections.append({
                "frame_index": frame_idx,
                "reason": reason,
                "raw_timestamp_sec": None if raw is None else round(raw, 6),
                "used_timestamp_sec": round(ts_sec, 6),
                "source": source,
            })

        if exists:
            self._timestamps[pos] = ts_sec
        else:
            self._frame_indices.insert(pos, frame_idx)
            self._timestamps.insert(pos, ts_sec)
        self._sources[frame_idx] = source
        return ts_sec

    def set_all_timestamps(self, timestamps: List[float]):
        """Sets timestamps directly (e.g. from container demuxer or pre-scanned PTS)."""
        self._timestamps = list(timestamps)
        self._frame_indices = list(range(len(timestamps)))
        self._sources = {i: self.SOURCE_PTS for i in self._frame_indices}
        self._corrections = []
        self._analyze_stability()

    def get_timestamp(self, frame_idx: int) -> float:
        """
        Timestamp of an original frame index. Unrecorded frames are interpolated between
        recorded neighbours, or extrapolated from the nearest one at nominal spacing.
        """
        if not self._frame_indices:
            return frame_idx * self.nominal_dt
        first, last = self._frame_indices[0], self._frame_indices[-1]
        if frame_idx < first:
            return max(0.0, self._timestamps[0] - (first - frame_idx) * self.nominal_dt)
        if frame_idx > last:
            return self._timestamps[-1] + (frame_idx - last) * self.nominal_dt
        return float(np.interp(frame_idx, self._frame_indices, self._timestamps))

    def get_source(self, frame_idx: int) -> Optional[str]:
        """How the timestamp of a recorded frame was obtained; None if not recorded."""
        return self._sources.get(frame_idx)

    @property
    def corrections(self) -> List[Dict[str, Any]]:
        return list(self._corrections)

    def get_delta_time(self, frame_start: int, frame_end: int) -> float:
        """
        Computes accurate elapsed time between two frames.
        Returns positive duration in seconds.
        """
        t_start = self.get_timestamp(frame_start)
        t_end = self.get_timestamp(frame_end)
        dt = abs(t_end - t_start)
        if dt <= 1e-6:
            # Fallback to nominal delta if timestamps coincide
            dt = abs(frame_end - frame_start) * self.nominal_dt
        return dt

    def _analyze_stability(self):
        """Analyzes timestamp intervals for variable frame rate or dropped frames."""
        if len(self._timestamps) < 3:
            return
        # Interval per original frame, so skipped frame indices do not look like jitter
        diffs = np.diff(self._timestamps) / np.diff(self._frame_indices)
        mean_dt = float(np.mean(diffs))
        std_dt = float(np.std(diffs))
        self._jitter_std = std_dt
        # If standard deviation of inter-frame spacing is > 10% of mean, flag as VFR
        self._is_vfr = (std_dt / max(mean_dt, 1e-6)) > 0.10

    @property
    def is_vfr(self) -> bool:
        return self._is_vfr

    @property
    def jitter_std(self) -> float:
        return self._jitter_std

    def summary(self) -> Dict[str, Any]:
        self._analyze_stability()
        sources: Dict[str, int] = {}
        for src in self._sources.values():
            sources[src] = sources.get(src, 0) + 1
        return {
            "sources": sources,
            "corrections_count": len(self._corrections),
            "total_timestamps": len(self._timestamps),
            "nominal_fps": round(self.nominal_fps, 2),
            "nominal_dt_sec": round(self.nominal_dt, 5),
            "is_vfr": self._is_vfr,
            "jitter_std_sec": round(self._jitter_std, 6),
        }
