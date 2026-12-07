"""
Tests for radar_reader: reading the radar gun's speed display from a video.

Synthetic footage stands in for real video: a seven-segment LCD like the
radar gun's (slanted digits, faint unlit "ghost" segments, a KPH label) is
drawn into the last frames, the way the gun is held up to the camera after a
delivery.
"""

import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import radar_reader  # noqa: E402

W, H, FPS, N_FRAMES = 720, 1280, 30.0, 60

LCD_BG = (200, 212, 205)
LIT = (30, 30, 30)
GHOST = (178, 190, 184)

# segment end points in a 1 x 2 digit cell
# (with small gaps between segments, as on the real LCD)
_SEGMENTS = {
    "a": ((0.05, 0.0), (0.95, 0.0)), "b": ((1.0, 0.2), (1.0, 0.8)), "c": ((1.0, 1.2), (1.0, 1.8)),
    "d": ((0.05, 2.0), (0.95, 2.0)), "e": ((0.0, 1.2), (0.0, 1.8)), "f": ((0.0, 0.2), (0.0, 0.8)),
    "g": ((0.05, 1.0), (0.95, 1.0)),
}
_LIT_SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg",
                 "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg", " ": ""}


def _draw_seven_segment(img, text, x, y, digit_h=120, slant=0.12, ghosts=True):
    """Draw right-aligned digits in three LCD cells, slanted like the gun's display."""
    cell_w = digit_h * 0.45
    pitch = digit_h * 0.62
    thick = max(3, int(digit_h * 0.09))
    text = text.rjust(3)
    for i, ch in enumerate(text):
        ox = x + i * pitch
        for name, (p0, p1) in _SEGMENTS.items():
            lit = name in _LIT_SEGMENTS[ch]
            if not lit and not ghosts:
                continue
            pts = []
            for px, py in (p0, p1):
                yy = py * digit_h / 2.0
                pts.append((int(ox + px * cell_w + slant * (digit_h - yy)), int(y + yy)))
            cv2.line(img, pts[0], pts[1], LIT if lit else GHOST, thick)


def _draw_gun(frame, text, unit="KPH", x=170, y=420, digit_h=120):
    lcd_w, lcd_h = int(digit_h * 2.9), int(digit_h * 1.5)
    cv2.rectangle(frame, (x - 30, y - 30), (x + lcd_w + 30, y + lcd_h + 90), (55, 55, 55), -1)   # gun body
    cv2.rectangle(frame, (x, y), (x + lcd_w, y + lcd_h), LCD_BG, -1)                            # LCD
    _draw_seven_segment(frame, text, x + int(digit_h * 0.25), y + int(digit_h * 0.22), digit_h)
    if unit:
        cv2.putText(frame, unit, (x + int(digit_h * 2.2), y + int(digit_h * 1.2)),
                    cv2.FONT_HERSHEY_SIMPLEX, digit_h / 140.0, LIT, 2, cv2.LINE_AA)
    cv2.ellipse(frame, (x + lcd_w // 2, y + lcd_h + 45), (int(digit_h * 0.35), int(digit_h * 0.12)),
                0, 0, 360, (0, 140, 255), -1)                                                    # orange button


def _write_video(path, draw):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(N_FRAMES):
        frame = np.full((H, W, 3), (110, 150, 100), dtype=np.uint8)   # grass-ish background
        draw(frame, i)
        writer.write(frame)
    writer.release()


@unittest.skipUnless(radar_reader.ocr_available(), "rapidocr_onnxruntime not installed")
class TestRadarReaderVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_reads_speed_and_saves_frame(self):
        video = os.path.join(self.tmp, "gun.mp4")
        _write_video(video, lambda f, i: _draw_gun(f, "128") if i >= 35 else None)
        out = os.path.join(self.tmp, "out_gun")
        res = radar_reader.read_radar_speed(video, output_dir=out)
        self.assertEqual(res["status"], "READ", res)
        self.assertEqual(res["speed_kmh"], 128.0)
        self.assertEqual(res["unit"], "KPH")
        self.assertGreaterEqual(res["frame_index"], 35)
        self.assertAlmostEqual(res["time_s"], res["frame_index"] / FPS, places=2)
        self.assertGreaterEqual(res["votes"], 2)
        for key in ("frame_image", "lcd_image"):
            self.assertTrue(res[key] and os.path.isfile(res[key]), key)
            self.assertIsNotNone(cv2.imread(res[key]))

    def test_latest_reading_wins_over_previous_delivery(self):
        # The gun still shows the previous delivery (101) early on, then the new speed (94).
        def draw(f, i):
            _draw_gun(f, "101" if i < 20 else "94")
        video = os.path.join(self.tmp, "stale.mp4")
        _write_video(video, draw)
        res = radar_reader.read_radar_speed(video)
        self.assertEqual(res["status"], "READ", res)
        self.assertEqual(res["speed_kmh"], 94.0)
        self.assertIsNone(res["frame_image"])   # no output_dir: nothing saved

    def test_mph_display_is_converted_to_kmh(self):
        video = os.path.join(self.tmp, "mph.mp4")
        _write_video(video, lambda f, i: _draw_gun(f, "80", unit="MPH") if i >= 35 else None)
        res = radar_reader.read_radar_speed(video)
        self.assertEqual(res["status"], "READ", res)
        self.assertEqual(res["unit"], "MPH")
        self.assertEqual(res["raw_value"], 80)
        self.assertAlmostEqual(res["speed_kmh"], 128.7, places=1)

    def test_video_without_radar_gun(self):
        video = os.path.join(self.tmp, "plain.mp4")
        _write_video(video, lambda f, i: None)
        res = radar_reader.read_radar_speed(video)
        self.assertEqual(res["status"], "NOT_FOUND")
        self.assertIsNone(res["speed_kmh"])
        self.assertGreater(res["frames_scanned"], 0)


class TestSevenSegmentDecoder(unittest.TestCase):
    def _decode(self, text, ghosts=True, slant=0.12):
        img = np.full((260, 520, 3), LCD_BG, np.uint8)
        _draw_seven_segment(img, text, 60, 70, digit_h=120, slant=slant, ghosts=ghosts)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray < 100)
        # an OCR text box is a little larger than the lit strokes
        h = float(ys.max() - ys.min())
        box = (xs.min() - 0.1 * h, ys.min() - 0.12 * h, xs.max() + 0.1 * h, ys.max() + 0.12 * h)
        return radar_reader.decode_seven_segment(gray, box)

    def test_decodes_two_and_three_digit_speeds(self):
        for text in ("94", "25", "101", "138", "67", "100"):
            self.assertEqual(self._decode(text), text, text)

    def test_unlit_ghost_segments_are_ignored(self):
        self.assertEqual(self._decode("19", ghosts=True), "19")

    def test_upright_digits(self):
        self.assertEqual(self._decode("95", slant=0.0), "95")


def _reading(frame, kmh, evidence="lcd", agree=False, source="segments", score=0.8):
    box = (0, 0, 10, 10)
    return radar_reader._Reading(frame_index=frame, value_kmh=kmh, raw_value=int(kmh), unit="KPH", score=score,
                                 digit_box=box, lcd_box=box, sharpness=1.0, source=source, evidence=evidence,
                                 agree=agree)


class TestConfirmation(unittest.TestCase):
    """A speed is reported only when it is confirmed; otherwise the result is UNCERTAIN."""

    def test_number_read_by_decoder_and_ocr_is_confirmed(self):
        winner, _, problems = radar_reader._assess([_reading(10, 94.0, "unit", agree=True, score=1.2)])
        self.assertEqual((winner, problems), (94.0, []))

    def test_same_number_in_two_frames_is_confirmed(self):
        _, _, problems = radar_reader._assess([_reading(10, 101.0), _reading(22, 101.0)])
        self.assertEqual(problems, [])

    def test_single_unconfirmed_read_is_not_enough(self):
        _, _, problems = radar_reader._assess([_reading(10, 101.0)])
        self.assertTrue(problems)

    def test_digits_without_a_gun_display_are_not_enough(self):
        readings = [_reading(i, 93.0, "digits", agree=True, score=0.7) for i in (10, 22, 34)]
        _, _, problems = radar_reader._assess(readings)
        self.assertTrue(problems)

    def test_another_clearly_read_number_blocks_confirmation(self):
        readings = [_reading(10, 94.0, "unit", agree=True, score=1.2), _reading(22, 94.0, "unit", score=1.0),
                    _reading(34, 84.0, "unit", agree=True, score=1.2)]
        _, _, problems = radar_reader._assess(readings)
        self.assertTrue(problems)

    def test_display_changing_to_a_new_reading_drops_the_old_one(self):
        # The gun showed the previous delivery (68) until it measured this one (100).
        readings = [_reading(i, 68.0, agree=(i == 165), score=1.0 if i == 165 else 0.6) for i in (143, 153, 159, 165, 167)]
        readings += [_reading(i, 100.0, source="ocr", score=0.52) for i in (171, 174, 177, 179)]
        readings += [_reading(191, 10.0), _reading(227, 100.0)]
        winner, _, problems = radar_reader._assess(readings)
        self.assertEqual((winner, problems), (100.0, []))

    def test_a_single_late_misread_does_not_replace_the_reading(self):
        readings = [_reading(i, 97.0, agree=True, score=1.0) for i in (371, 383)] + [_reading(395, 31.0)]
        winner, _, problems = radar_reader._assess(readings)
        self.assertEqual((winner, problems), (97.0, []))

    def test_reconcile_prefers_ocr_for_known_decoder_slips(self):
        self.assertEqual(radar_reader._reconcile(84, 94), 94)    # unlit "e" segment counted as lit
        self.assertEqual(radar_reader._reconcile(91, 93), 93)    # faint "3" taken for "1"
        self.assertEqual(radar_reader._reconcile(95, 99), 95)    # OCR's "9" for a "5": keep the decoder
        self.assertEqual(radar_reader._reconcile(94, 103), 94)


class TestRadarHelpers(unittest.TestCase):
    def test_speed_digits(self):
        self.assertEqual(radar_reader._as_speed_digits("101"), 101)
        self.assertEqual(radar_reader._as_speed_digits("19."), 19)
        self.assertEqual(radar_reader._as_speed_digits("1O1"), 101)
        self.assertIsNone(radar_reader._as_speed_digits("7"))
        self.assertIsNone(radar_reader._as_speed_digits("1234"))
        self.assertIsNone(radar_reader._as_speed_digits("05"))
        self.assertIsNone(radar_reader._as_speed_digits("SCADO"))

    def test_units(self):
        self.assertEqual(radar_reader._unit_of("KPH"), "KPH")
        self.assertEqual(radar_reader._unit_of("km/h"), "KPH")
        self.assertEqual(radar_reader._unit_of("MPH"), "MPH")
        self.assertIsNone(radar_reader._unit_of("Bushnell"))


if __name__ == "__main__":
    unittest.main()
