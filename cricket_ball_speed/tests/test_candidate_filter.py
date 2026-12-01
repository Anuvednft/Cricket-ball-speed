"""
Tests for Phase 1B candidate rejection: geometric gate, static background filter,
coordinate restoration, tracking-input protection and diagnostics.
"""

import json
import os
import sys
import unittest

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from ball_processing.ball_observations import BallObservation
from ball_processing.candidate_filter import (
    GeometricCandidateFilter, StaticBackgroundFilter,
    INVALID_COORDINATES, TILE_SIZED_FALSE_POSITIVE, OVERSIZED_BBOX,
    UNDERSIZED_BBOX, INVALID_ASPECT_RATIO, STATIC_BACKGROUND,
)
from detection.ball_detector import BallDetector
from detection.detection_manager import DetectionManager
from filtering.prediction_manager import PredictionManager

TILE = (640, 640)


def box(cx, cy, w, h):
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


def obs(cx, cy, w=20.0, h=20.0, frame=0, ts=0.0, conf=0.9):
    return BallObservation.from_bbox(frame, ts, box(cx, cy, w, h), conf)


class TestGeometricFilter(unittest.TestCase):

    def reason(self, bbox, w=2160, h=3840, tile=TILE):
        return GeometricCandidateFilter().rejection_reason(bbox, w, h, tile)

    def test_invalid_coordinates(self):
        for bad in ([float("nan"), 0, 10, 10], [0, 0, float("inf"), 10], [10, 10, 10, 30],
                    [30, 10, 10, 30], [-50, -50, -10, -10], [2200, 10, 2220, 30], [1, 2, 3]):
            self.assertEqual(self.reason(bad), INVALID_COORDINATES, bad)

    def test_tile_sized(self):
        self.assertEqual(self.reason(box(320, 320, 620, 632)), TILE_SIZED_FALSE_POSITIVE)
        self.assertEqual(self.reason(box(320, 900, 624, 164)), TILE_SIZED_FALSE_POSITIVE)

    def test_oversized(self):
        self.assertEqual(self.reason(box(500, 500, 120, 120)), OVERSIZED_BBOX)
        self.assertEqual(self.reason(box(500, 500, 160, 15)), OVERSIZED_BBOX)
        self.assertEqual(self.reason(box(500, 500, 400, 400), tile=None), OVERSIZED_BBOX)

    def test_undersized_and_aspect(self):
        self.assertEqual(self.reason(box(500, 500, 2, 2)), UNDERSIZED_BBOX)
        self.assertEqual(self.reason(box(500, 500, 60, 12)), INVALID_ASPECT_RATIO)

    def test_genuine_small_and_blurred_balls_survive(self):
        for w, h in ((4, 4), (17, 18), (42, 42), (79, 79), (70, 26)):
            self.assertIsNone(self.reason(box(500, 500, w, h)), (w, h))

    def test_partially_outside_frame_is_not_a_coordinate_error(self):
        self.assertIsNone(self.reason([-3, 100, 17, 120]))

    def test_portrait_and_landscape(self):
        self.assertIsNone(self.reason(box(1000, 3700, 20, 20), 2160, 3840))
        self.assertIsNone(self.reason(box(3700, 1000, 20, 20), 3840, 2160))

    def test_confidence_cannot_override(self):
        cand = obs(500, 500, 620, 620, conf=1.0)
        accepted, rejected = GeometricCandidateFilter().split([cand], 2160, 3840, TILE)
        self.assertEqual((accepted, len(rejected)), ([], 1))
        self.assertEqual(cand.acceptance_status, "REJECTED")

    def test_configurable_and_disable_keeps_coordinate_check(self):
        self.assertIsNone(GeometricCandidateFilter(max_diameter_px=200, max_box_side_px=250)
                          .rejection_reason(box(500, 500, 150, 150), 2160, 3840, TILE))
        off = GeometricCandidateFilter(enabled=False)
        self.assertIsNone(off.rejection_reason(box(320, 320, 620, 620), 2160, 3840, TILE))
        self.assertEqual(off.rejection_reason([5, 5, 5, 9], 2160, 3840, TILE), INVALID_COORDINATES)

    def test_empty_input(self):
        self.assertEqual(GeometricCandidateFilter().split([], 2160, 3840, TILE), ([], []))
        self.assertEqual(StaticBackgroundFilter().split([], 0, 0.0), ([], []))

    def test_yaml_matches_constructor_arguments(self):
        with open(os.path.join(ROOT, "config", "model_config.yaml")) as f:
            cfg = yaml.safe_load(f)["inference"]["candidate_filter"]
        self.assertEqual(GeometricCandidateFilter(**cfg["geometric"]).thresholds(),
                         GeometricCandidateFilter().thresholds())
        self.assertEqual(StaticBackgroundFilter(**cfg["static_background"]).thresholds(),
                         StaticBackgroundFilter().thresholds())


class TestStaticFilter(unittest.TestCase):

    def run_track(self, positions, bowler=None, step=1.0 / 30.0):
        filt = StaticBackgroundFilter()
        flags = []
        for i, (x, y) in enumerate(positions):
            _, rejected = filt.split([obs(x, y, frame=i, ts=i * step)], i, i * step, bowler)
            flags.append(bool(rejected))
        return flags

    def test_static_object_rejected_only_after_enough_evidence(self):
        flags = self.run_track([(900 + (i % 2), 700) for i in range(30)])
        self.assertFalse(any(flags[:15]))
        self.assertTrue(all(flags[15:]))

    def test_moving_ball_never_rejected(self):
        self.assertFalse(any(self.run_track([(900 + 19 * i, 700 + 11 * i) for i in range(30)])))

    def test_slow_drift_along_optical_axis_never_rejected(self):
        self.assertFalse(any(self.run_track([(900 + 0.8 * i, 700 + 0.8 * i) for i in range(60)])))

    def test_ball_held_still_by_bowler_is_preserved(self):
        self.assertFalse(any(self.run_track([(900, 700)] * 60, bowler=[800, 600, 1100, 1500])))

    def test_short_pause_not_rejected(self):
        self.assertFalse(any(self.run_track([(900, 700)] * 10)))


class TestPipelineProtection(unittest.TestCase):

    def make_detector(self, boxes):
        return BallDetector(
            mock_predictor=lambda crop: [(b, c, 0) for b, c in boxes],
            use_tiling=False,
        )

    def test_rejected_boxes_never_reach_merged_or_tracker(self):
        det = self.make_detector([([0.0, 0.0, 620.0, 630.0], 0.99), ([100.0, 100.0, 120.0, 120.0], 0.2)])
        mgr = DetectionManager(det)
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        pred = PredictionManager()
        for i in range(5):
            res = mgr.process_frame(frame, i, i / 60.0)
            pred.step(i, i / 60.0, res["ball_candidates"])
            self.assertEqual(len(res["ball_candidates"]), 1)
            self.assertEqual(len(res["raw_ball_candidates"]), 2)
        self.assertTrue(all(o.width < 90 for v in mgr.merged_ball_observations.values() for o in v))
        self.assertTrue(all(p.observation.width < 90 for p in pred.get_real_detected_points()))

    def test_all_rejected_gives_empty_tracker(self):
        mgr = DetectionManager(self.make_detector([([0.0, 0.0, 620.0, 630.0], 0.99)]))
        res = mgr.process_frame(np.zeros((640, 640, 3), dtype=np.uint8), 0, 0.0)
        pred = PredictionManager()
        pred.step(0, 0.0, res["ball_candidates"])
        self.assertEqual(res["ball_candidates"], [])
        self.assertEqual(pred.get_all_points(), [])

    def test_injected_detections_are_gated(self):
        det = self.make_detector([])
        det.inject_detections(3, [obs(300, 300, 500, 500, frame=3)])
        self.assertEqual(det.detect(np.zeros((640, 640, 3), dtype=np.uint8), 3, 0.05), [])
        self.assertEqual(len(det.last_raw_candidates), 1)

    def test_tiled_coordinates_restored_before_gating(self):
        calls = []

        def predictor(crop):
            calls.append(crop.shape)
            return [([620.0, 620.0, 640.0, 640.0], 0.5, 0)]

        det = BallDetector(mock_predictor=predictor)
        out = det.detect(np.zeros((3840, 2160, 3), dtype=np.uint8), 0, 0.0)
        self.assertEqual(len(calls), 32)
        self.assertEqual(max(o.bbox[2] for o in out), 2160.0)
        self.assertEqual(max(o.bbox[3] for o in out), 3840.0)

    def test_diagnostics_counts_and_json_serialisable(self):
        det = self.make_detector([([0.0, 0.0, 620.0, 630.0], 0.9), ([100.0, 100.0, 120.0, 120.0], 0.5),
                                  ([200.0, 200.0, 260.0, 210.0], 0.5)])
        mgr = DetectionManager(det)
        mgr.process_frame(np.zeros((640, 640, 3), dtype=np.uint8), 0, 0.0)
        diag = mgr.get_candidate_diagnostics()
        self.assertEqual((diag["total_raw_candidates"], diag["accepted_raw_candidates"],
                          diag["rejected_raw_candidates"]), (3, 1, 2))
        self.assertEqual(diag["rejected_by_reason"][OVERSIZED_BBOX], 1)
        self.assertEqual(diag["rejected_by_reason"][INVALID_ASPECT_RATIO], 1)
        self.assertEqual(diag["rejected_by_reason"][STATIC_BACKGROUND], 0)
        self.assertFalse(diag["ground_truth_verified"])
        json.dumps(diag)


if __name__ == "__main__":
    unittest.main()
