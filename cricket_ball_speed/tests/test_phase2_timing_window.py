"""
Regression tests: frame/timestamp association, delivery-window localization,
delivery ball track selection and overlay anchoring.
"""

import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from video.timestamp_manager import TimestampManager
from video.frame_decoder import FrameDecoder
from ball_processing.ball_observations import BallObservation
from filtering.delivery_track import select_delivery_track
from filtering.guided_search import extend_track
from calibration.stump_pair_calibration import (
    build_camera, calibrate_from_video, camera_implausibility, solve_camera,
)
from speed.bounce_speed import estimate_bounce_speed, DRAG_PER_METRE, BALL_RADIUS_M
from speed.release_speed import ReleaseSpeedResult
from speed.fallback_speed_estimator import create_canonical_reprojection_report
from validation.quality_control import QualityControlPipeline
from video.delivery_window import (
    DeliveryWindowConfig, locate_delivery, METHOD_BOWLER_ARM, METHOD_FULL_VIDEO
)

FPS = 60.0
DT = 1.0 / FPS


def write_video(path, frames, fps=FPS, size=(320, 240)):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for frame in frames:
        writer.write(frame)
    writer.release()


def coded_frame(i):
    """Frame carrying its own index as six black/white blocks (survives lossy encoding)."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for bit in range(6):
        if i >> bit & 1:
            frame[80:160, bit * 50 + 10:bit * 50 + 50] = 255
    return frame


def read_code(frame):
    return sum(1 << bit for bit in range(6) if frame[100:140, bit * 50 + 20:bit * 50 + 40].mean() > 127)


class TestDecoderTimestamps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "coded.mp4")
        write_video(cls.path, [coded_frame(i) for i in range(40)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, start=0, end=None, step=1, decoder=None):
        dec = decoder or FrameDecoder(self.path)
        out = []
        for idx, ts, frame in dec.iter_frames(start, end, step):
            self.assertAlmostEqual(ts, idx * DT, delta=0.001)
            self.assertEqual(read_code(frame), idx)
            self.assertEqual(dec.ts_manager.get_source(idx), "PTS")
            out.append(idx)
        return out, dec

    def test_sequential(self):
        idx, dec = self.check()
        self.assertEqual(idx, list(range(40)))
        self.assertEqual(dec.ts_manager.corrections, [])

    def test_skipped_indices(self):
        idx, dec = self.check(step=2)
        self.assertEqual(idx, list(range(0, 40, 2)))
        self.assertAlmostEqual(dec.ts_manager.get_delta_time(0, 2), 2 * DT, delta=0.001)
        self.assertAlmostEqual(dec.ts_manager.get_timestamp(3), 3 * DT, delta=0.001)
        self.assertFalse(dec.ts_manager.summary()["is_vfr"])

    def test_non_zero_start(self):
        idx, dec = self.check(start=17, end=25)
        self.assertEqual(idx, list(range(17, 25)))
        self.assertAlmostEqual(dec.ts_manager.get_timestamp(20), 20 * DT, delta=0.001)
        self.assertEqual(dec.ts_manager.corrections, [])

    def test_seek_backwards_and_forwards(self):
        _, dec = self.check(start=25, end=30)
        self.check(start=5, end=10, decoder=dec)
        self.check(start=32, end=36, decoder=dec)
        self.assertEqual(dec.ts_manager.corrections, [])


class TestTimestampManager(unittest.TestCase):
    def test_zero_is_valid_only_for_frame_zero(self):
        tm = TimestampManager(FPS)
        self.assertEqual(tm.add_timestamp(0, 0.0), 0.0)
        self.assertAlmostEqual(tm.add_timestamp(1, 0.0), DT)
        self.assertEqual(tm.corrections[0]["reason"], "MISSING")

    def test_constant_frame_rate_fallback(self):
        tm = TimestampManager(FPS)
        self.assertAlmostEqual(tm.add_timestamp(288, None), 4.8)
        self.assertEqual(tm.get_source(288), "FRAME_INDEX_OVER_FPS")
        self.assertAlmostEqual(tm.add_timestamp(290, None), 4.8 + 2 * DT)

    def test_missing_value_follows_pts_timeline(self):
        tm = TimestampManager(FPS)
        tm.add_timestamp(100, 5000.0)
        self.assertAlmostEqual(tm.add_timestamp(102, None), 5.0 + 2 * DT)

    def test_non_monotonic_and_jump(self):
        tm = TimestampManager(FPS)
        tm.add_timestamp(10, 1000.0)
        self.assertAlmostEqual(tm.add_timestamp(11, 900.0), 1.0 + DT)
        self.assertAlmostEqual(tm.add_timestamp(12, 99000.0), 1.0 + 2 * DT)
        self.assertEqual([c["reason"] for c in tm.corrections], ["NON_MONOTONIC", "IMPLAUSIBLE_JUMP"])
        self.assertAlmostEqual(tm.add_timestamp(13, 1050.0), 1.05)

    def test_variable_frame_rate_is_preserved(self):
        tm = TimestampManager(FPS)
        for i, msec in enumerate([0.0, 16.7, 33.3, 83.3, 133.3, 183.3]):
            self.assertAlmostEqual(tm.add_timestamp(i, msec), msec / 1000.0)
        self.assertTrue(tm.summary()["is_vfr"])
        self.assertEqual(tm.corrections, [])


def delivery_frames(n=360, runner=True):
    """Synthetic scene: a stationary person who fidgets, and optionally a receding runner."""
    frames = []
    for i in range(n):
        f = np.full((480, 270, 3), 190, dtype=np.uint8)
        sway = 6 if 20 <= i < 70 and (i // 6) % 2 else 0
        cv2.rectangle(f, (190 + sway, 220), (240 + sway, 470), (40, 90, 150), -1)
        if runner and 180 <= i < 300:
            p = (i - 180) / 120.0
            h = int(220 - 140 * p)
            x, foot = int(20 + 110 * p), int(440 - 150 * p)
            w = max(8, h // 5)
            cv2.rectangle(f, (x, foot - h), (x + w, foot), (30, 30, 30), -1)
            if 216 <= i < 232:      # raised arm
                cv2.rectangle(f, (x + w - 6, foot - h - h // 3), (x + w, foot - h), (30, 30, 30), -1)
        frames.append(f)
    return frames


class TestDeliveryWindow(unittest.TestCase):
    def run_scene(self, frames, **cfg):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scene.mp4")
            write_video(path, frames, size=(270, 480))
            return locate_delivery(path, FPS, len(frames), DeliveryWindowConfig.from_dict(cfg))

    def test_runner_selected_over_stationary_person(self):
        w = self.run_scene(delivery_frames())
        self.assertEqual(w.method, METHOD_BOWLER_ARM)
        self.assertTrue(216 <= w.probable_release_frame <= 234, w.probable_release_frame)
        self.assertTrue(140 <= w.start_frame <= 180, w.start_frame)
        self.assertTrue(300 <= w.end_frame <= 330, w.end_frame)

    def test_stationary_movement_only_uses_full_video(self):
        w = self.run_scene(delivery_frames(runner=False))
        self.assertEqual(w.method, METHOD_FULL_VIDEO)
        self.assertEqual((w.start_frame, w.end_frame, w.probable_release_frame), (0, 360, None))

    def test_low_confidence_uses_full_video(self):
        w = self.run_scene(delivery_frames(), min_confidence=0.99)
        self.assertEqual(w.method, METHOD_FULL_VIDEO)
        self.assertEqual(w.end_frame, 360)

    def test_short_video_and_forced_full(self):
        self.assertEqual(self.run_scene(delivery_frames(100)).method, METHOD_FULL_VIDEO)
        self.assertEqual(self.run_scene(delivery_frames(), force_full_video=True).end_frame, 360)

def ball(frame, x, y, size=24.0, conf=0.5):
    return BallObservation.from_bbox(
        frame_idx=frame, timestamp_sec=frame * DT,
        bbox=[x - size / 2, y - size / 2, x + size / 2, y + size / 2], confidence=conf)


class TestDeliveryTrack(unittest.TestCase):
    W, H = 2160, 3840
    PATH = [{"frame": f, "x": 0.25, "y": 0.38, "w": 0.15, "h": 0.25} for f in range(280, 341, 2)]

    def scene(self, with_ball=True):
        frames = {f: [ball(f, 400 + 3.4 * (f - 240), 250, 17)] for f in range(240, 380)}   # slow sky object
        if with_ball:
            for f in range(315, 345):
                frames[f].append(ball(f, 700 + 12 * (f - 315), 1480 + 17 * (f - 315), 50 - (f - 315)))
        return frames

    def select(self, frames, **kw):
        args = dict(release_time_sec=302 * DT, bowler_path=self.PATH)
        args.update(kw)
        return select_delivery_track(frames, self.W, self.H, **args)

    def test_ball_chosen_over_earlier_slow_object(self):
        track, report = self.select(self.scene())
        self.assertEqual((track[0].frame_index, track[-1].frame_index), (315, 344))
        self.assertTrue(all(o.center[1] > 1000 for o in track))
        self.assertTrue(report["selected"])

    def test_nothing_selected_without_a_ball(self):
        track, report = self.select(self.scene(with_ball=False))
        self.assertEqual(track, [])
        self.assertFalse(report["selected"])

    def test_fast_object_away_from_bowler_or_release_rejected(self):
        frames = {f: [ball(f, 100 + 25 * (f - 315), 200)] for f in range(315, 340)}
        self.assertEqual(self.select(frames)[0], [])
        late = {f + 200: [ball(f + 200, 700 + 12 * (f - 315), 1480 + 17 * (f - 315))] for f in range(315, 345)}
        self.assertEqual(self.select(late, bowler_path=None)[0], [])

    def test_short_detection_gaps_are_bridged(self):
        frames = self.scene()
        for f in (321, 325, 326, 327, 336):
            frames[f] = frames[f][:1]
        track, _ = self.select(frames)
        self.assertEqual((track[0].frame_index, track[-1].frame_index, len(track)), (315, 344, 25))

class TestGuidedSearch(unittest.TestCase):
    """The ball falls 20 px per frame; the fake model sees a white square inside the crop."""

    @staticmethod
    def position(i):
        return 1000, 800 + 20 * i

    def frames(self, visible, extra=()):
        for i in range(30):
            img = np.zeros((3840, 2160, 3), np.uint8)
            spots = ([self.position(i)] if i in visible else []) + [p for f, p in extra if f == i]
            for x, y in spots:
                img[y - 10:y + 10, x - 10:x + 10] = 255
            yield i, i / 60.0, img

    @staticmethod
    def predict(crop):
        count, _, stats, _ = cv2.connectedComponentsWithStats((crop[:, :, 0] > 200).astype(np.uint8))
        return [([x, y, x + w, y + h], 0.9, 0) for x, y, w, h, _ in stats[1:count]]

    def track(self, frames):
        return [BallObservation.from_bbox(frame_idx=i, timestamp_sec=i / 60.0, confidence=0.9,
                                          bbox=[x - 10, y - 10, x + 10, y + 10])
                for i, (x, y) in ((i, self.position(i)) for i in frames)]

    def test_fills_gaps_and_extends(self):
        track = self.track([0, 1, 2, 5])
        out, added = extend_track(track, self.frames(set(range(15))), self.predict)
        self.assertEqual([o.frame_index for o in out], list(range(15)))
        self.assertEqual(len(added), 11)
        self.assertIs(out[5], track[3])

    def test_rejects_objects_away_from_prediction(self):
        extra = [(i, (1120, 800 + 20 * i)) for i in range(3, 10)]
        out, added = extend_track(self.track([0, 1, 2]), self.frames({0, 1, 2}, extra), self.predict)
        self.assertEqual(added, [])
        self.assertEqual(len(out), 3)

    def test_stops_after_repeated_misses(self):
        visible = {0, 1, 2} | set(range(12, 20))
        out, added = extend_track(self.track([0, 1, 2]), self.frames(visible), self.predict, max_misses=4)
        self.assertEqual(added, [])


class TestBounceSpeed(unittest.TestCase):
    """Synthetic flight with known speed, projected through a known camera."""
    CAMERA = build_camera(np.array([3600.0, 0.0, -4.8, 1.35, 0.0, 0.06]), 2160, 3840)

    def flight(self, speed_kmh, seconds=0.75):
        start = np.array([-0.4, 0.8, 2.05])
        direction = np.array([0.01, 1.0, -0.09])
        velocity = direction / np.linalg.norm(direction) * speed_kmh / 3.6
        track, x, v = [], start.copy(), velocity.copy()
        for i in range(int(seconds * FPS)):
            u, w = self.CAMERA.project_point(x)
            track.append(ball(300 + i, u, w))
            for _ in range(10):
                step = DT / 10
                a = np.array([0.0, 0.0, -9.80665]) - DRAG_PER_METRE * np.linalg.norm(v) * v
                x = x + v * step + 0.5 * a * step * step
                v = v + a * step
                if x[2] <= BALL_RADIUS_M and v[2] < 0:      # bounce
                    v = v * np.array([0.9, 0.9, -0.6])
        return track

    def test_recovers_known_speeds(self):
        for true_speed in (80.0, 105.0, 135.0):
            res = estimate_bounce_speed(self.flight(true_speed), self.CAMERA, 3840, uncertainty_samples=6)
            self.assertTrue(res.success, res.reason)
            self.assertAlmostEqual(res.speed_kmh, true_speed, delta=3.0)

    def test_lowest_sample_after_bounce_is_not_used_as_flight(self):
        for true_speed in (92.0, 97.0, 103.0, 108.0, 114.0):    # different sub-frame bounce phases
            track = self.flight(true_speed)
            res = estimate_bounce_speed(track, self.CAMERA, 3840, uncertainty_samples=4)
            self.assertTrue(res.success, res.reason)
            d = res.details
            self.assertTrue(d["last_frame_before_bounce"] <= d["bounce_frame_exact"] <= d["first_frame_after_bounce"])
            self.assertNotIn(d["first_frame_after_bounce"], d["used_frames"])
            self.assertAlmostEqual(res.speed_kmh, true_speed, delta=3.0)

    def test_no_speed_when_bounce_is_not_observed(self):
        res = estimate_bounce_speed(self.flight(105.0), self.CAMERA, 3840, uncertainty_samples=4)
        gap = range(res.details["last_frame_before_bounce"] - 2, res.details["first_frame_after_bounce"] + 4)
        track = [o for o in self.flight(105.0) if o.frame_index not in gap]
        res = estimate_bounce_speed(track, self.CAMERA, 3840, uncertainty_samples=4)
        self.assertFalse(res.success)
        self.assertIsNone(res.speed_kmh)

    def test_no_speed_without_bounce(self):
        res = estimate_bounce_speed(self.flight(105.0)[:14], self.CAMERA, 3840)
        self.assertFalse(res.success)
        self.assertIsNone(res.speed_kmh)

    def test_no_speed_for_a_path_that_is_not_a_ball_flight(self):
        track = [ball(300 + i, 700 + 10 * i, 1400 + 300 * np.sin(i / 3.0)) for i in range(40)]
        res = estimate_bounce_speed(track, self.CAMERA, 3840)
        self.assertFalse(res.success)
        self.assertIsNone(res.speed_kmh)


class TestBounceQuality(unittest.TestCase):
    CAMERA = TestBounceSpeed.CAMERA

    def estimate(self, drop=()):
        track = [o for o in TestBounceSpeed().flight(105.0) if o.frame_index not in drop]
        return estimate_bounce_speed(track, self.CAMERA, 3840, uncertainty_samples=6)

    def audit(self, res, **kw):
        args = dict(calibration_method="STUMP_PAIR", release_detected=False, is_camera_stable=True,
                    is_timestamp_valid=True)
        args.update(kw)
        return QualityControlPipeline().audit_bounce_estimate(res, create_canonical_reprojection_report(), **args)

    def test_never_measured_and_uses_own_data(self):
        res = self.estimate()
        qc = self.audit(res, release_detected=True)
        self.assertEqual((qc.status, qc.is_measured), ("ESTIMATED", False))
        self.assertLessEqual(qc.quality_score, 49.0)
        self.assertFalse(qc.audit_checks["independent_validation"])
        self.assertEqual(qc.check_details["observation_count"]["measured"], res.points_used)
        self.assertEqual(qc.check_details["reprojection_error"]["rmse_px"], res.rmse_px)

    def test_missing_frames_reach_quality_control(self):
        res = self.estimate(drop=range(305, 310))
        self.assertEqual(res.details["max_consecutive_missing_frames"], 5)
        self.assertFalse(self.audit(res).audit_checks["observation_gaps"])

    def test_interval_is_omitted(self):
        speed = ReleaseSpeedResult(100.0, 27.8, 5.0, None, None, (0, 27.8, 0), (0, 1, 2), 1.0, status="ESTIMATED")
        self.assertIsNone(speed.to_dict()["ci_95_km_h"])
        self.assertFalse(res_is_ci(self.estimate()))


def res_is_ci(res):
    return res.details["uncertainty"]["is_statistical_confidence_interval"]


class TestStumpPairCalibration(unittest.TestCase):
    def test_solver_recovers_camera(self):
        truth = np.array([3600.0, 0.1, -4.8, 1.35, 0.004, 0.06])
        camera = build_camera(truth, 2160, 3840)
        points = np.array([camera.project_point(np.array(p)) for p in
                           ([0, 0, 0.711], [0, 0, 0], [0, 20.12, 0.711], [0, 20.12, 0])])
        params, errors = solve_camera(points, 2160, 3840)
        self.assertLess(errors.max(), 0.5)
        self.assertAlmostEqual(params[0], truth[0], delta=150)
        self.assertAlmostEqual(params[2], truth[2], delta=0.25)
        self.assertAlmostEqual(params[3], truth[3], delta=0.08)


class TestCalibrationPlausibility(unittest.TestCase):
    NEAR = (968.0, 2157.0, 1145.0, 2690.0)
    FAR = (1040.0, 1773.0, 1084.0, 1878.0)
    TALL_STRUCTURE = (1094.0, 1403.0, 1147.0, 1690.0)  # background object detected as a wicket

    def test_camera_checks(self):
        good = build_camera(np.array([3600.0, 0.0, -4.8, 1.35, 0.0, 0.06]), 2160, 3840)
        far_behind = build_camera(np.array([17500.0, 0.2, -23.0, 2.9, 0.0, 0.08]), 2160, 3840)
        self.assertIsNone(camera_implausibility(good, 3840))
        self.assertIsNotNone(camera_implausibility(far_behind, 3840))

    def calibrate(self, far_boxes):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "blank.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (2160, 3840))
            for _ in range(12):
                writer.write(np.zeros((3840, 2160, 3), np.uint8))
            writer.release()
            calls = []

            def detect(_):
                i = len(calls)
                calls.append(i)
                return [(self.NEAR, 0.9)] + [(box, conf) for box, conf, count in far_boxes if i < count]

            return calibrate_from_video(path, detect)

    def test_skips_persistent_false_wicket(self):
        res = self.calibrate([(self.TALL_STRUCTURE, 0.8, 12), (self.FAR, 0.35, 3)])
        self.assertTrue(res.success, res.message)
        self.assertAlmostEqual(res.image_points["far_base"][1], 1878.0, delta=2)

    def test_no_calibration_when_only_false_wicket(self):
        res = self.calibrate([(self.TALL_STRUCTURE, 0.8, 12)])
        self.assertFalse(res.success)
        self.assertIsNone(res.camera_model)


class TestOverlayAnchor(unittest.TestCase):
    def test_probable_release_used_without_detected_release(self):
        from main import CricketSpeedPipeline
        anchor = CricketSpeedPipeline.speed_overlay_anchor_frame
        self.assertEqual(anchor(None, None, FPS, 480, probable_release_frame=302), 302)
        self.assertIsNone(anchor(None, None, FPS, 480))
        self.assertEqual(anchor(None, 288, FPS, 480), 333)


if __name__ == "__main__":
    unittest.main()
