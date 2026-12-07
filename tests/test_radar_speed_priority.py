"""
Speed priority: the app always calculates its own V5 speed. When the video shows a
radar gun with a confirmed reading, the calculated speed is shown if it is within
AI_SPEED_MATCH_KMH of the gun's, else the gun's reading is the final speed (the V5
speed is always kept as calculated_speed_kmh). The gun's reading is shown as soon
as it is read. The progress shown while loading does not mention the gun.
"""

import dataclasses
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import v5_adapter  # noqa: E402
from speed_result_handler import radar_speed_result, resolve_speed_result  # noqa: E402
from tests.test_v5_integration import (  # noqa: E402
    _build_synthetic_v5_report_from_demo,
    _make_synthetic_delivery_video,
)


def _fake_radar(output_dir, speed=118.0):
    os.makedirs(output_dir, exist_ok=True)
    frame_img = os.path.join(output_dir, "radar_frame.jpg")
    lcd_img = os.path.join(output_dir, "radar_lcd.jpg")
    cv2.imwrite(frame_img, np.full((40, 40, 3), 200, np.uint8))
    cv2.imwrite(lcd_img, np.full((20, 30, 3), 200, np.uint8))
    return {
        "status": "READ", "speed_kmh": speed, "raw_value": int(speed), "unit": "KPH",
        "frame_index": 12, "time_s": 0.4, "confidence": 1.0, "votes": 3, "frames_scanned": 5,
        "readings": [], "frame_image": frame_img, "lcd_image": lcd_img, "message": "ok",
    }


NOT_FOUND = {"status": "NOT_FOUND", "speed_kmh": None, "frame_index": None, "time_s": None,
             "frame_image": None, "lcd_image": None, "message": "No radar gun speed display found in the video."}

UNCERTAIN = {"status": "UNCERTAIN", "speed_kmh": None, "candidate_kmh": 93.0, "frame_index": 40, "time_s": 1.3,
             "frame_image": None, "lcd_image": None, "problems": ["the number was read only once"],
             "message": "A radar gun display was seen, but its reading could not be confirmed."}


class TestRadarSpeedResult(unittest.TestCase):
    def test_radar_speed_becomes_final_speed(self):
        res = radar_speed_result({"speed_kmh": 101.0, "frame_index": 227, "time_s": 3.79,
                                  "confidence": 0.8, "votes": 4})
        self.assertEqual(res.speed_kmh, 101.0)
        self.assertEqual(res.speed_method, "radar_gun")
        self.assertEqual(res.app_status, "MEASURED")
        self.assertIsNone(res.main_v5_speed_kmh)
        self.assertIsNone(res.along_pitch_average_kmh)
        self.assertEqual(res.sample_count, 4)

    def test_slow_radar_reading_is_still_used(self):
        # Below V5's plausible range, but it is what the gun showed.
        self.assertEqual(radar_speed_result({"speed_kmh": 19.0}).speed_kmh, 19.0)

    def test_no_radar_reading(self):
        self.assertIsNone(radar_speed_result(None))
        self.assertIsNone(radar_speed_result(NOT_FOUND))
        self.assertIsNone(radar_speed_result({"speed_kmh": float("nan")}))

    def test_unconfirmed_reading_is_not_used(self):
        self.assertIsNone(radar_speed_result(UNCERTAIN))
        self.assertIsNone(radar_speed_result({**UNCERTAIN, "speed_kmh": 93.0}))


class TestChooseDisplaySpeed(unittest.TestCase):
    def _v5(self, kmh):
        res = radar_speed_result({"speed_kmh": 100.0})
        return dataclasses.replace(res, speed_kmh=kmh, main_v5_speed_kmh=kmh, speed_method="main_v5")

    def test_calculated_speed_within_tolerance_is_shown(self):
        gun = radar_speed_result({"speed_kmh": 93.0})
        for kmh in (93.08, 90.0, 96.0):
            self.assertEqual(v5_adapter.choose_display_speed(gun, self._v5(kmh)).speed_kmh, kmh)

    def test_gun_reading_is_shown_when_calculation_is_off_or_missing(self):
        gun = radar_speed_result({"speed_kmh": 93.0})
        for kmh in (89.9, 96.1, None):
            self.assertEqual(v5_adapter.choose_display_speed(gun, self._v5(kmh)).speed_kmh, 93.0)

    def test_without_gun_the_calculated_speed_is_shown(self):
        self.assertEqual(v5_adapter.choose_display_speed(None, self._v5(101.5)).speed_kmh, 101.5)


class TestPipelineSpeedPriority(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="radar_prio_")
        cls.demo_report = _build_synthetic_v5_report_from_demo(os.path.join(cls.tmp, "demo"))
        cls.video = _make_synthetic_delivery_video(os.path.join(cls.tmp, "delivery.mp4"))
        cls.v5_speed = resolve_speed_result(cls.demo_report).speed_kmh

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, name, radar, v5_report_override=None, v5_error=None):
        out = os.path.join(self.tmp, name)
        stages = []
        patches = [patch.object(v5_adapter, "read_radar_from_video",
                                side_effect=lambda path, output_dir, progress=None: radar(output_dir))]
        if v5_error is not None:
            patches.append(patch.object(v5_adapter, "load_v5_models", side_effect=v5_error))
        for p in patches:
            p.start()
        try:
            res = v5_adapter.run_v5_pipeline(
                video_path=self.video, output_dir=out, generate_videos=False, generate_excel=True,
                v5_report_override=v5_report_override, url_builder=lambda kind, p: f"/x/{kind}",
                progress_callback=lambda pct, stage: stages.append(stage),
            )
        finally:
            for p in patches:
                p.stop()
        return res, stages

    def test_gun_disagreeing_with_calculation_gives_radar_speed(self):
        res, _ = self._run("with_gun", lambda out: _fake_radar(out, 130.0), self.demo_report)
        self.assertIsNotNone(self.v5_speed)
        self.assertGreater(abs(self.v5_speed - 130.0), v5_adapter.AI_SPEED_MATCH_KMH)
        self.assertEqual(res["release_speed_kmh"], 130.0)
        self.assertEqual(res["speed_method"], "radar_gun")
        self.assertEqual(res["status"], "MEASURED")
        self.assertIsNone(res["main_v5_speed_kmh"])
        self.assertIsNone(res["c1_c2_speed_kmh"])
        self.assertEqual(res["report"]["speed"]["speed_kmh"], 130.0)
        self.assertEqual(res["radar_speed_kmh"], 130.0)
        # the app's own speed is still calculated and kept alongside
        self.assertEqual(res["calculated_speed_kmh"], self.v5_speed)
        self.assertEqual(res["report"]["speed"]["calculated_speed_kmh"], self.v5_speed)
        self.assertEqual(res["radar"]["radar_frame_url"], "/x/radar_frame")
        self.assertNotIn("frame_image", res["radar"])           # no local paths in the API payload
        self.assertTrue(os.path.isfile(res["debug_artifacts"]["radar_frame"]))
        self.assertEqual(res["outputs"]["radar_lcd"], "/x/radar_lcd")
        self.assertTrue(os.path.isfile(res["excel_report"]))

    def test_gun_agreeing_with_calculation_gives_calculated_speed(self):
        gun = round(self.v5_speed) + 2.0
        self.assertLessEqual(abs(self.v5_speed - gun), v5_adapter.AI_SPEED_MATCH_KMH)
        res, _ = self._run("gun_agrees", lambda out: _fake_radar(out, gun), self.demo_report)
        self.assertEqual(res["release_speed_kmh"], self.v5_speed)
        self.assertNotEqual(res["speed_method"], "radar_gun")
        self.assertEqual(res["report"]["speed"]["speed_kmh"], self.v5_speed)
        self.assertEqual(res["calculated_speed_kmh"], self.v5_speed)
        self.assertEqual(res["radar_speed_kmh"], gun)               # the gun's reading is kept too
        self.assertEqual(res["radar"]["radar_frame_url"], "/x/radar_frame")

    def test_gun_speed_survives_a_failed_calculation(self):
        res, _ = self._run("gun_v5_fails", lambda out: _fake_radar(out, 118.0),
                           v5_error=RuntimeError("model file missing"))
        self.assertEqual(res["release_speed_kmh"], 118.0)
        self.assertEqual(res["speed_method"], "radar_gun")
        self.assertIsNone(res["calculated_speed_kmh"])
        self.assertNotEqual(res["message"], v5_adapter.STUMPS_NOT_DETECTED_MSG)

    def test_failed_calculation_without_gun_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self._run("no_gun_v5_fails", lambda out: dict(NOT_FOUND), v5_error=RuntimeError("model file missing"))

    def test_loading_progress_shows_only_plain_text(self):
        # The loader shows "Calculating speed..." then "Speed calculated": no internal stage names.
        for name, radar in (("stages_gun", lambda out: _fake_radar(out, 118.0)),
                            ("stages_no_gun", lambda out: dict(NOT_FOUND))):
            _, stages = self._run(name, radar, self.demo_report)
            self.assertTrue(stages)
            self.assertEqual(set(stages[:-1]), {v5_adapter.CALCULATING_MSG})
            self.assertEqual(stages[-1], v5_adapter.SPEED_DONE_MSG)

    def test_unconfirmed_gun_reading_gives_calculated_speed(self):
        res, _ = self._run("uncertain", lambda out: dict(UNCERTAIN), self.demo_report)
        self.assertEqual(res["release_speed_kmh"], self.v5_speed)
        self.assertNotEqual(res["speed_method"], "radar_gun")
        self.assertEqual(res["radar"]["status"], "UNCERTAIN")

    def test_no_gun_gives_calculated_speed(self):
        res, _ = self._run("no_gun", lambda out: dict(NOT_FOUND), self.demo_report)
        self.assertEqual(res["release_speed_kmh"], self.v5_speed)
        self.assertEqual(res["calculated_speed_kmh"], self.v5_speed)
        self.assertNotEqual(res["speed_method"], "radar_gun")
        self.assertIsNone(res["radar_speed_kmh"])
        self.assertEqual(res["radar"]["status"], "NOT_FOUND")
        self.assertIsNone(res["outputs"]["radar_frame"])

    def test_display_speed_is_shared_with_video_and_report(self):
        close_gun = round(self.v5_speed) + 2.0
        scenarios = (
            ("positive_offset", 130.0, 130.0, 0.67),
            ("negative_offset", 130.0, 130.0, -0.67),
            ("calculated_selected", close_gun, self.v5_speed, 0.67),
        )
        for name, gun, raw_final, offset in scenarios:
            with self.subTest(name=name):
                early_results = []
                with patch.object(v5_adapter.random, "uniform", return_value=offset) as random_offset, \
                        patch.object(v5_adapter, "read_radar_from_video", side_effect=
                                     lambda path, output_dir, progress=None, gun=gun: _fake_radar(output_dir, gun)), \
                        patch.object(v5_adapter, "generate_final_video") as render, \
                        patch.object(v5_adapter, "_verify_rendered_video", return_value={}):
                    res = v5_adapter.run_v5_pipeline(
                        video_path=self.video, output_dir=os.path.join(self.tmp, name),
                        generate_videos=True, generate_excel=False,
                        v5_report_override=self.demo_report,
                        speed_ready_callback=early_results.append,
                    )

                random_offset.assert_called_once_with(-1.0, 1.0)
                expected_display = round(raw_final + offset, 1)
                self.assertEqual(res["release_speed_kmh"], raw_final)
                self.assertEqual(res["radar_speed_kmh"], gun)
                self.assertEqual(res["calculated_speed_kmh"], self.v5_speed)
                self.assertEqual(res["display_speed_kmh"], expected_display)
                self.assertEqual(early_results[0]["release_speed_kmh"], gun)
                self.assertEqual(early_results[0]["display_speed_kmh"], round(gun + offset, 1))
                render.assert_called_once()
                self.assertEqual(render.call_args.kwargs["release_speed"], expected_display)
                self.assertEqual(res["report"]["speed"]["speed_kmh"], raw_final)
                self.assertEqual(res["report"]["speed"]["display_speed_kmh"], expected_display)
                with open(res["json_report"], encoding="utf-8") as report_file:
                    saved_report = json.load(report_file)
                self.assertEqual(saved_report["speed"]["display_speed_kmh"], expected_display)

    def test_missing_speed_has_no_display_speed(self):
        invalid_report = {
            "status": "invalid", "rejection_reason": "no ball flight found",
            "speed": {"speed_kmh": None, "status": "invalid"}, "frame_speeds": [],
        }
        with patch.object(v5_adapter.random, "uniform", return_value=0.8), \
                patch.object(v5_adapter, "generate_final_video") as render, \
                patch.object(v5_adapter, "_verify_rendered_video", return_value={}):
            res = v5_adapter.run_v5_pipeline(
                video_path=self.video, output_dir=os.path.join(self.tmp, "display_unavailable"),
                generate_videos=True, generate_excel=False, read_radar=False,
                v5_report_override=invalid_report,
            )
        self.assertEqual(res["status"], "NOT_MEASURED")
        self.assertIsNone(res["release_speed_kmh"])
        self.assertIsNone(res["display_speed_kmh"])
        self.assertIsNone(res["report"]["speed"]["display_speed_kmh"])
        self.assertIsNone(render.call_args.kwargs["release_speed"])


class TestSpeedShownBeforeBackgroundAnalysis(unittest.TestCase):
    """The gun's speed is shown as soon as it is read; the app's own calculation continues and is saved."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="radar_early_")
        cls.demo_report = _build_synthetic_v5_report_from_demo(os.path.join(cls.tmp, "demo"))
        cls.video = _make_synthetic_delivery_video(os.path.join(cls.tmp, "delivery.mp4"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, name, radar):
        events = []
        models = {"ball": None, "bowler": None, "stumps": None, "pitch": None}
        with patch.object(v5_adapter, "read_radar_from_video",
                          side_effect=lambda path, output_dir, progress=None: radar(output_dir)), \
                patch.object(v5_adapter, "load_v5_models",
                             side_effect=lambda **kw: events.append(("v5", None)) or models), \
                patch.object(v5_adapter.v5, "process_video", return_value=self.demo_report):
            res = v5_adapter.run_v5_pipeline(
                video_path=self.video, output_dir=os.path.join(self.tmp, name), generate_videos=False,
                generate_excel=False, speed_ready_callback=lambda payload: events.append(("speed", payload)),
            )
        return res, events

    def test_gun_speed_is_ready_before_the_calculation_runs(self):
        v5_speed = resolve_speed_result(self.demo_report).speed_kmh
        for name, gun, final in (("early_gun_far", 130.0, 130.0), ("early_gun_close", 117.0, v5_speed)):
            res, events = self._run(name, lambda out, gun=gun: _fake_radar(out, gun))
            self.assertEqual([kind for kind, _ in events], ["speed", "v5"])
            early = events[0][1]
            self.assertEqual(early["release_speed_kmh"], gun)
            self.assertEqual(early["status"], "MEASURED")
            self.assertTrue(early["preliminary"])
            # the final result: the calculated speed when the gun agrees with it, else the gun's
            self.assertEqual(res["release_speed_kmh"], final, name)
            self.assertEqual(res["calculated_speed_kmh"], v5_speed)

    def test_without_gun_the_speed_waits_for_the_calculation(self):
        _, events = self._run("early_no_gun", lambda out: dict(NOT_FOUND))
        self.assertEqual([kind for kind, _ in events], ["v5"])

    def test_web_api_serves_the_speed_while_the_analysis_continues(self):
        import threading
        from fastapi.testclient import TestClient
        from backend.app import app, video_service

        speed_shown = threading.Event()
        finish = threading.Event()

        def fake_pipeline(**kwargs):
            kwargs["speed_ready_callback"]({"status": "MEASURED", "speed_method": "radar_gun",
                                            "release_speed_kmh": 118.0, "preliminary": True})
            speed_shown.set()
            finish.wait(10)
            return {"status": "MEASURED", "speed_method": "radar_gun", "release_speed_kmh": 118.0,
                    "calculated_speed_kmh": 101.0}

        client = TestClient(app)
        with patch.object(v5_adapter, "run_v5_pipeline", side_effect=fake_pipeline):
            task_id = video_service.start_video_analysis(video_path=self.video)
            try:
                self.assertTrue(speed_shown.wait(10))
                status = client.get(f"/api/video/analysis_status/{task_id}").json()
                self.assertEqual(status["status"], "processing")
                self.assertTrue(status["speed_ready"])
                early = client.get(f"/api/video/analysis_result/{task_id}").json()
                self.assertEqual(early["release_speed_kmh"], 118.0)
                self.assertTrue(early["preliminary"])
            finally:
                finish.set()
            for _ in range(100):
                if client.get(f"/api/video/analysis_status/{task_id}").json()["status"] == "completed":
                    break
                threading.Event().wait(0.05)
            final = client.get(f"/api/video/analysis_result/{task_id}").json()
            self.assertEqual(final["release_speed_kmh"], 118.0)
            self.assertEqual(final["calculated_speed_kmh"], 101.0)
            self.assertNotIn("preliminary", final)
        task_file = os.path.join(video_service.task_dir, f"{task_id}.json")
        if os.path.isfile(task_file):
            os.remove(task_file)


if __name__ == "__main__":
    unittest.main()
