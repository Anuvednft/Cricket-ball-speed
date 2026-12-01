"""Regression tests for the verified review findings (accuracy-4.0)."""

import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from ball_processing.ball_observations import BallObservation
from calibration.stump_pair_calibration import build_camera, wicket_perturbation
from filtering.guided_search import (
    OUTSIDE_PREDICTION_GATE, WRONG_CLASS, extend_track,
)
from main import CricketSpeedPipeline
from output.excel_report import ExcelReportWriter
from release.release_detector import ReleaseDetector
from speed import bounce_speed as bs
from speed.fallback_speed_estimator import create_canonical_reprojection_report
from validation.quality_control import QualityControlPipeline
from test_phase2_timing_window import TestBounceSpeed

# Saved clip02 ball centres around the bounce: frame -> (timestamp_sec, image row)
CLIP02 = {258: (4.3043, 1867.75), 259: (4.320983, 1883.62), 260: (4.337667, 1897.15), 261: (4.35435, 1911.38),
          262: (4.371033, 1924.4), 263: (4.387717, 1937.93), 264: (4.4044, 1951.24), 265: (4.421083, 1963.57),
          266: (4.437767, 1974.65), 267: (4.45445, 1954.55), 268: (4.471133, 1937.62), 269: (4.487817, 1919.25),
          270: (4.5045, 1905.15), 271: (4.521183, 1888.65), 272: (4.537867, 1874.6), 273: (4.55455, 1863.35),
          274: (4.571233, 1851.9)}


class TestBounceSelection(unittest.TestCase):
    def setUp(self):
        self.frames = sorted(CLIP02)
        self.t = np.array([CLIP02[f][0] for f in self.frames])
        self.v = np.array([CLIP02[f][1] for f in self.frames])
        self.lowest = self.frames.index(266)

    def unconstrained(self, n):
        before, after = slice(n - 6, n), slice(n, n + 6)
        fall, rise = np.polyfit(self.t[before], self.v[before], 1), np.polyfit(self.t[after], self.v[after], 1)
        meet = (rise[1] - fall[1]) / (fall[0] - rise[0])
        error = np.sum((np.polyval(fall, self.t[before]) - self.v[before]) ** 2) \
            + np.sum((np.polyval(rise, self.t[after]) - self.v[after]) ** 2)
        return meet, error

    def test_out_of_interval_intersection_with_smaller_error_does_not_win(self):
        inside, outside = self.unconstrained(self.lowest), self.unconstrained(self.lowest + 1)
        # Preconditions of the defect: the later candidate fits "better" only because its lines
        # meet before its own interval
        self.assertLess(outside[1], inside[1])
        self.assertLess(outside[0], self.t[self.lowest])
        self.assertTrue(self.t[self.lowest - 1] <= inside[0] <= self.t[self.lowest])

        found = bs.locate_bounce(self.t, self.v, self.lowest)
        self.assertEqual(found.n_before, self.lowest)          # frames up to 265 precede the bounce
        self.assertLess(found.time, self.t[self.lowest])       # not clamped onto frame 266
        for c in found.candidates:
            self.assertTrue(c["interval_sec"][0] <= c["time_sec"] <= c["interval_sec"][1])

    def test_indistinguishable_candidates_stay_ambiguous(self):
        t = np.arange(14) / 60.0
        v = 1000.0 - 600.0 * np.abs(t - t[7])           # bounce exactly on a sample
        v += np.random.default_rng(1).normal(0, 1.5, len(t))
        found = bs.locate_bounce(t, v, int(np.argmax(v)))
        self.assertTrue(found.ambiguous)
        self.assertLess(found.plausible_times[0], t[7])
        self.assertGreater(found.plausible_times[1], t[7])


class TestSolverValidation(unittest.TestCase):
    camera = TestBounceSpeed.CAMERA

    def track(self):
        return TestBounceSpeed().flight(105.0)

    def patched(self, fail_after):
        real, calls = bs._fit, []

        def fake(*args, **kwargs):
            sol = real(*args, **kwargs)
            calls.append(1)
            if len(calls) > fail_after:
                sol.success, sol.status = False, 0
            return sol

        return mock.patch.object(bs, "_fit", fake)

    def test_unconverged_central_fit_gives_no_speed(self):
        with self.patched(0):
            res = bs.estimate_bounce_speed(self.track(), self.camera, 3840, uncertainty_samples=4)
        self.assertFalse(res.success)
        self.assertIsNone(res.speed_kmh)
        self.assertFalse(res.details["solver"]["converged"])

    def test_failed_trials_are_recorded_and_too_few_block_the_result(self):
        with self.patched(3):
            res = bs.estimate_bounce_speed(self.track(), self.camera, 3840, uncertainty_samples=12)
        self.assertFalse(res.success)
        self.assertIsNone(res.speed_kmh)
        self.assertIsNone(res.uncertainty_kmh)
        trials = res.details["uncertainty_trials"]
        self.assertLess(trials["valid"], trials["required_valid"])
        self.assertEqual(trials["valid"] + len(trials["failed"]), 12)
        self.assertIn("converge", trials["failed"][0]["reason"])

    def test_converged_result_reports_diagnostics(self):
        res = bs.estimate_bounce_speed(self.track(), self.camera, 3840, uncertainty_samples=12)
        self.assertTrue(res.success, res.reason)
        self.assertTrue(res.details["solver"]["converged"])
        self.assertGreaterEqual(res.details["uncertainty_trials"]["valid"], 10)
        self.assertFalse(res.details["uncertainty"]["is_statistical_confidence_interval"])


class TestEssentialQuality(unittest.TestCase):
    def audit(self, change=None, **kw):
        res = bs.estimate_bounce_speed(TestBounceSpeed().flight(105.0), TestBounceSpeed.CAMERA, 3840,
                                       uncertainty_samples=6)
        if change:
            change(res)
        args = dict(calibration_method="STUMP_PAIR", release_detected=False, is_camera_stable=True,
                    is_timestamp_valid=True, video_fps=59.94)
        args.update(kw)
        return QualityControlPipeline().audit_bounce_estimate(res, create_canonical_reprojection_report(), **args)

    def test_limitations_keep_estimated(self):
        qc = self.audit()
        self.assertEqual(qc.status, "ESTIMATED")
        self.assertFalse(qc.audit_checks["release_detection"])
        self.assertEqual(qc.diagnostics["total_gates"], 11)    # no extra gates to raise the score
        self.assertLessEqual(qc.quality_score, 49.0)

    def test_essential_failures_remove_the_estimate(self):
        cases = [dict(is_timestamp_valid=False), dict(is_camera_stable=False), dict(video_fps=30.0),
                 dict(calibration_problem="camera 23 m behind the wicket"),
                 dict(change=lambda r: setattr(r, "rmse_px", 7.3)),
                 dict(change=lambda r: r.details["solver"].update(converged=False))]
        for case in cases:
            qc = self.audit(**case)
            self.assertEqual(qc.status, "NOT_MEASURED", case)
            self.assertIn("NOT_MEASURED:", qc.rejection_reason)


class TestReleaseTiming(unittest.TestCase):
    def test_estimated_release_frame_uses_real_timestamps(self):
        from types import SimpleNamespace

        class Hand:
            def estimate_hand_position(self, bowler):
                return 940.0, 800.0, 0.9

        points = [SimpleNamespace(frame_index=100 + i, timestamp_sec=(100 + i) / 60.0, u=1000.0 + 20 * i,
                                  v=800.0, is_real_detection=True) for i in range(6)]
        bowlers = {99: SimpleNamespace(frame_index=99, bbox=[0, 0, 1, 1], confidence=0.9,
                                       timestamp_sec=99 / 60.0)}
        detector = ReleaseDetector(hand_estimator=Hand(), max_attached_hand_distance_px=10.0)
        with mock.patch("release.release_detector.BowlerAnalyzer") as analyzer:
            analyzer.return_value.find_delivery_window.return_value = (0, 200)
            event = detector.detect_release(points, bowlers)
        self.assertEqual(event.observation_mode, "TEMPORALLY_ESTIMATED")
        # 0.04 s before frame 100 at 60 FPS is 2.4 frames (the old 120 FPS constant gave 95)
        self.assertEqual(event.frame_index, 98)


class TestGuidedValidation(unittest.TestCase):
    def track(self, times):
        return [BallObservation.from_bbox(frame_idx=i, timestamp_sec=times[i], confidence=0.9,
                                          bbox=[990, 790 + 1200 * times[i], 1010, 810 + 1200 * times[i]])
                for i in range(3)]

    def run_search(self, times, y_of, class_id=0, **kw):
        frames = [(i, times[i], np.zeros((3840, 2160, 3), np.uint8)) for i in range(len(times))]
        state = {"i": 2}

        def predict(crop):
            state["i"] += 1
            i = state["i"]
            y = y_of(i)
            x0, y0 = int(1000 - 160), int(self.guesses.get(i, y) - 160)
            return [([1000 - x0 - 10, y - y0 - 10, 1000 - x0 + 10, y - y0 + 10], 0.8, class_id)]

        self.guesses = {i: 800 + 1200 * times[i] for i in range(len(times))}
        records = []
        out, added = extend_track(self.track(times), frames, predict, records=records,
                                  target_classes=[0], **kw)
        return out, added, records

    def test_prediction_follows_elapsed_time(self):
        times = [0.000, 0.016, 0.032, 0.080, 0.096]     # a 48 ms interval in the middle
        out, added, records = self.run_search(times, lambda i: 800 + 1200 * times[i])
        self.assertEqual([a["frame_index"] for a in added], [3, 4])
        self.assertLess(records[0]["distance_from_prediction_px"], 2.0)
        self.assertEqual(records[0]["detection_source"], "guided_search")

    def test_wrong_class_and_custom_rejection_are_recorded(self):
        times = [i / 60.0 for i in range(4)]
        _, added, records = self.run_search(times, lambda i: 800 + 1200 * times[i], class_id=3)
        self.assertEqual((added, records[0]["rejection_reason"]), ([], WRONG_CLASS))
        _, added, records = self.run_search(times, lambda i: 800 + 1200 * times[i],
                                            reject=lambda *a: "STATIC_BACKGROUND")
        self.assertEqual((added, records[0]["acceptance_status"]), ([], "REJECTED"))
        self.assertEqual(records[0]["rejection_reason"], "STATIC_BACKGROUND")

    def test_rejected_candidate_never_enters_track(self):
        times = [i / 60.0 for i in range(4)]
        out, added, records = self.run_search(times, lambda i: 800 + 1200 * times[i] + 150)
        self.assertEqual((added, len(out)), ([], 3))
        self.assertEqual(records[0]["rejection_reason"], OUTSIDE_PREDICTION_GATE)


class TestCalibrationAndOutputs(unittest.TestCase):
    def test_perturbation_available_without_detected_points(self):
        camera = build_camera(np.array([3600.0, 0.0, -4.8, 1.35, 0.0, 0.06]), 2160, 3840)
        perturbed, info = wicket_perturbation(camera, None, 2160, 3840)
        self.assertTrue(info["assessed"])
        self.assertIn("projected", info["point_source"])
        other = perturbed(np.random.default_rng(0))
        self.assertFalse(np.allclose(other.optical_centre, camera.optical_centre))

    def test_excel_title_follows_speed_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = ExcelReportWriter(os.path.join(tmp, "a.xlsx"))
            writer.add_delivery_row({"filename": "a.mp4", "calculated_speed": None, "final_status": "NOT_MEASURED",
                                     "speed_reference": None, "release_detected": False})
            writer.add_delivery_row({"filename": "b.mp4", "calculated_speed": 101.0, "final_status": "ESTIMATED",
                                     "speed_reference": "EARLY_FLIGHT_AT_FIRST_USED_OBSERVATION",
                                     "release_detected": False})
            self.assertEqual(writer.ws.cell(1, 4).value, "Estimated Early-Flight Speed (km/h)")
            self.assertEqual(writer.ws.cell(2, 4).value, "NOT_MEASURED")


class TestRunDirectories(unittest.TestCase):
    def test_concurrent_runs_never_share_a_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            for run_ids in ([f"r{i}" for i in range(12)], ["same"] * 12):
                got, barrier = [], threading.Barrier(12)

                def worker(run_id):
                    barrier.wait()
                    got.append(CricketSpeedPipeline.allocate_run_directory(tmp, run_id))

                threads = [threading.Thread(target=worker, args=(r,)) for r in run_ids]
                [t.start() for t in threads]
                [t.join() for t in threads]
                self.assertEqual(len(set(got)), 12)


if __name__ == "__main__":
    unittest.main()
