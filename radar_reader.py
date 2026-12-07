"""
Radar-gun speed reader.

Finds the handheld radar gun's LCD in a delivery video, reads the speed shown
on it, and saves the frame the speed was read from. Runs offline: the OCR
models (RapidOCR / PP-OCR) ship inside the pip package.

How a video is read:
  1. Frames are sampled every ~0.2 s, newest first. OCR finds text on each
     frame (detection on a frame scaled to <= 1920 px, recognition on the
     full-resolution pixels, so a gun held a few metres away is still legible).
  2. Each short text is a possible LCD. Its digits are decoded as a
     seven-segment display: lit segments are picked out against the local LCD
     brightness (unlit "ghost" segments are left out), the italic slant is
     undone, and every digit's seven segments are checked. General OCR misreads
     these digits too often ("94" as "h6"), so the decoder's value wins; the OCR
     text is the fallback.
  3. A number only counts if it looks like the gun's display: a KPH/MPH/KMH
     label next to it, or a pale, even LCD background, or a clean
     seven-segment decode of OCR text containing digits.
  4. The gun keeps showing the previous delivery's speed until it measures the
     new one, so only the latest readings count: readings within ~2.5 s of the
     newest one vote, and the winner is the speed. The sharpest frame showing
     it is saved with the LCD marked, plus an enlarged LCD crop.
  5. A wrong speed is worse than none, so the winner must be confirmed: it is
     on the gun (a unit label or LCD background), the number is read twice
     (decoder and OCR agree in a frame, or two frames agree), it has most of
     the votes, and no other number was read twice. If not, the frames around
     the gun are read closely (every ~0.05 s) for more readings. A speed that
     is still not confirmed is returned as status "UNCERTAIN" with no speed:
     the caller falls back to its own estimate and the images are saved for a
     person to check.

Usage:
    from radar_reader import read_radar_speed
    result = read_radar_speed("delivery.mp4", output_dir="storage/results/abc")
    result["speed_kmh"], result["frame_image"], result["lcd_image"]

CLI:
    python radar_reader.py video1.mp4 [video2.mov ...] [--output-dir DIR]
"""

import logging
import os
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("CricketBallSpeed.Radar")

MIN_KMH = 10.0
MAX_KMH = 250.0
MPH_TO_KMH = 1.609344

MAX_FRAME_SIDE = 3840        # frames larger than 4K are scaled down first
DET_SIDE = 1920              # text detection runs on the frame scaled to this size
STEP_S = 0.2                 # sampling interval
MAX_FRAMES = 40              # frame budget per video
MISSES_AFTER_FOUND = 4       # stop after this many gun-less samples once the gun was seen
ENOUGH_AGREEING = 4          # stop once this many readings agree
LATEST_WINDOW_S = 2.5        # readings this close to the newest one form the latest reading
MIN_TEXT_SCORE = 0.75
CONFIRM_STEP_S = 0.05        # close look around the gun when the speed is not yet confirmed
CONFIRM_PAD_S = 0.6
CONFIRM_MAX_FRAMES = 16
MIN_SHARE = 0.6              # share of the vote weight the confirmed speed must hold

FRAME_IMAGE_NAME = "radar_frame.jpg"
LCD_IMAGE_NAME = "radar_lcd.jpg"

_DIGITS_RE = re.compile(r"^\d{2,3}$")
_UNIT_KPH_RE = re.compile(r"K\s*[PM]\s*/?\s*H|KP|PH$", re.IGNORECASE)
_UNIT_MPH_RE = re.compile(r"M\s*P\s*H", re.IGNORECASE)
_DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"})

_engine = None
_engine_lock = threading.Lock()
_ocr_lock = threading.Lock()


@dataclass
class _Text:
    text: str
    score: float
    box: Tuple[float, float, float, float]  # x0, y0, x1, y1

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]


@dataclass
class _Reading:
    frame_index: int
    value_kmh: float
    raw_value: int
    unit: str
    score: float
    digit_box: Tuple[int, int, int, int]
    lcd_box: Tuple[int, int, int, int]
    sharpness: float
    source: str        # "segments" (seven-segment decode) or "ocr"
    evidence: str      # "unit", "lcd" or "digits"
    agree: bool = False   # the decoder and the OCR read the same number


# ----------------------------------------------------------------------------
# OCR
# ----------------------------------------------------------------------------
def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR
            _engine = RapidOCR(max_side_len=MAX_FRAME_SIDE, det_limit_side_len=DET_SIDE, det_limit_type="max")
        return _engine


def _ocr(image: np.ndarray) -> List[_Text]:
    engine = _get_engine()
    with _ocr_lock:
        result, _ = engine(image, box_thresh=0.4, text_score=0.4)
    texts = []
    for box, text, score in result or []:
        pts = np.asarray(box, dtype=np.float32)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        texts.append(_Text(str(text).strip(), float(score), (float(x0), float(y0), float(x1), float(y1))))
    return texts


def _as_speed_digits(text: str) -> Optional[int]:
    t = text.strip().strip(".,:;'\"-_ ").replace(" ", "").translate(_DIGIT_FIXES)
    if not _DIGITS_RE.match(t) or t.startswith("0"):
        return None
    return int(t)


def _unit_of(text: str) -> Optional[str]:
    t = text.strip().replace(" ", "")
    if _UNIT_MPH_RE.search(t):
        return "MPH"
    if _UNIT_KPH_RE.search(t):
        return "KPH"
    return None


# ----------------------------------------------------------------------------
# Seven-segment decoding of the LCD digits
# ----------------------------------------------------------------------------
_SEG_NORM = 100   # OCR text box height after scaling
_PITCH_MIN, _PITCH_MAX = 0.48, 0.80   # distance between neighbouring digits' right edges / digit height

# segments a b c d e f g -> digit
_SEG_DIGITS = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (0, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 0, 0, 1, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
    (1, 1, 1, 0, 0, 1, 1): "9",
}

# lit segments of each digit's usual form, for comparing the decoder's digit with the OCR's
_DIGIT_SEGMENTS = {"0": set("abcdef"), "1": set("bc"), "2": set("abdeg"), "3": set("abcdg"), "4": set("bcfg"),
                   "5": set("acdfg"), "6": set("acdefg"), "7": set("abc"), "8": set("abcdefg"), "9": set("abcdfg")}

# where each segment lies in a digit's box: (x0, x1, y0, y1) as fractions
_SEG_REGIONS = (
    ("a", (0.30, 0.70, 0.00, 0.15)),
    ("b", (0.70, 1.00, 0.15, 0.42)),
    ("c", (0.70, 1.00, 0.58, 0.85)),
    ("d", (0.30, 0.70, 0.85, 1.00)),
    ("e", (0.00, 0.30, 0.58, 0.85)),
    ("f", (0.00, 0.30, 0.15, 0.42)),
    ("g", (0.30, 0.70, 0.42, 0.58)),
)


def _shear(img: np.ndarray, s: float) -> np.ndarray:
    h, w = img.shape[:2]
    pad = int(abs(s) * h) + 2
    m = np.float32([[1, s, pad - s * h / 2.0], [0, 1, 0]])   # x' = x + s * (y - h/2) + pad
    return cv2.warpAffine(img, m, (w + 2 * pad, h), flags=cv2.INTER_NEAREST, borderValue=0)


def _lit_segments(gray: np.ndarray, box) -> np.ndarray:
    """Lit segments: much darker than the local LCD brightness (black-hat); unlit ghost segments are faint."""
    k = int(_SEG_NORM * 0.45) | 1
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    darkness = cv2.subtract(background, gray)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    inner = darkness[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)]
    strong = float(np.percentile(inner if inner.size else darkness, 98))
    thr = max(18.0, 0.45 * strong)
    return ((darkness > thr) * 255).astype(np.uint8)


def _segment_components(binary: np.ndarray, drop_border: bool, band=None):
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary)
    h_img, w_img = binary.shape
    keep = np.zeros_like(binary)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 0.003 * _SEG_NORM * _SEG_NORM:
            continue
        if drop_border and (x <= 0 or y <= 0 or x + w >= w_img or y + h >= h_img):
            continue                       # gun housing / LCD frame edges
        if h > 1.0 * _SEG_NORM or w > 0.6 * _SEG_NORM:
            continue                       # larger than a digit
        if w > 0.45 * _SEG_NORM and w > 5 * h:
            continue                       # long thin line: the LCD frame
        if band is not None and not (band[0] <= y + h / 2.0 <= band[1]):
            continue                       # outside the row of digits
        keep[lab == i] = 255
        comps.append((x, y, x + w, y + h))
    return keep, comps


def _group_by_column(comps) -> List[List[int]]:
    """Segments that overlap horizontally belong to the same digit."""
    groups: List[List[int]] = []
    for c in sorted(comps):
        for g in groups:
            if min(c[2], g[2]) - max(c[0], g[0]) > 0.45 * min(c[2] - c[0], g[2] - g[0]):
                g[:] = [min(g[0], c[0]), min(g[1], c[1]), max(g[2], c[2]), max(g[3], c[3])]
                break
        else:
            groups.append(list(c))
    merged = True
    while merged:
        merged = False
        groups.sort()
        for i in range(len(groups) - 1):
            a, b = groups[i], groups[i + 1]
            if min(a[2], b[2]) - max(a[0], b[0]) > 0.45 * min(a[2] - a[0], b[2] - b[0]):
                groups[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                del groups[i + 1]
                merged = True
                break
    return groups


def decode_seven_segment(gray_roi: np.ndarray, box) -> Optional[str]:
    """
    Decode LCD digits in gray_roi; box is the OCR text box (x0, y0, x1, y1) in roi pixels.
    Returns the digit string, or None when the strokes do not form valid seven-segment digits.
    """
    s = _SEG_NORM / max(box[3] - box[1], 1.0)
    g = cv2.resize(gray_roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    sbox = [v * s for v in box]
    binary = cv2.morphologyEx(_lit_segments(g, sbox), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    keep, _ = _segment_components(binary, True, band=(sbox[1] - 0.05 * _SEG_NORM, sbox[3] + 0.05 * _SEG_NORM))
    if not keep.any():
        return None

    # undo the italic slant: the shear that makes the column profile sharpest
    best = None
    for sh in np.arange(-0.2, 0.301, 0.025):
        img = _shear(keep, sh)
        proj = img.sum(axis=0).astype(np.float64)
        score = float((proj ** 2).sum())
        if best is None or score > best[0]:
            best = (score, img)
    img = best[1]
    _, comps = _segment_components(img, False)
    groups = _group_by_column(comps)

    # digits: digit-sized groups sharing the same top and bottom lines
    cands = [gr for gr in groups if 0.35 * _SEG_NORM <= gr[3] - gr[1] <= 1.6 * _SEG_NORM]
    digits: List[List[int]] = []
    best_key = None
    for ref in cands:
        tol = 0.22 * (ref[3] - ref[1])
        same = [gr for gr in cands if abs(gr[1] - ref[1]) <= tol and abs(gr[3] - ref[3]) <= tol]
        key = (len(same), sum((gr[2] - gr[0]) * (gr[3] - gr[1]) for gr in same))
        if best_key is None or key > best_key:
            digits, best_key = same, key
    digits = sorted(digits)
    if not 2 <= len(digits) <= 3:
        return None
    # a "1" has no top or bottom segment, so it is shorter: take the digit lines from wide digits
    full = [d for d in digits if d[2] - d[0] >= 0.38 * (d[3] - d[1])] or digits
    top = int(np.median([d[1] for d in full]))
    dh = int(np.median([d[3] for d in full])) - top
    if dh <= 0:
        return None

    # Digit cells sit at a fixed pitch (right edges ~0.6 digit heights apart). A narrow stroke at
    # either end that is off that pitch is the LCD frame, not a "1"; a gap inside means a misread.
    def on_pitch(a, b):
        return _PITCH_MIN * dh <= b[2] - a[2] <= _PITCH_MAX * dh

    def narrow(d):
        return d[2] - d[0] < 0.38 * dh

    if len(digits) >= 2 and narrow(digits[0]) and not on_pitch(digits[0], digits[1]):
        digits = digits[1:]
    if len(digits) >= 2 and narrow(digits[-1]) and not on_pitch(digits[-2], digits[-1]):
        digits = digits[:-1]
    if len(digits) < 2 or not all(on_pitch(a, b) for a, b in zip(digits, digits[1:])):
        return None
    wide = [d[2] - d[0] for d in digits if d[2] - d[0] >= 0.4 * dh]
    dw = float(np.median(wide)) if wide else 0.55 * dh

    text = ""
    for x0, _, x1, _ in digits:
        if x1 - x0 < 0.38 * dh:            # a narrow pair of strokes: "1"
            text += "1"
            continue
        bx0, bx1 = x1 - max(x1 - x0, dw), x1
        pattern = []
        for _, (fx0, fx1, fy0, fy1) in _SEG_REGIONS:
            rx0, rx1 = int(round(bx0 + fx0 * (bx1 - bx0))), int(round(bx0 + fx1 * (bx1 - bx0)))
            ry0, ry1 = int(round(top + fy0 * dh)), int(round(top + fy1 * dh))
            reg = img[max(ry0, 0):max(ry1, ry0 + 1), max(rx0, 0):max(rx1, rx0 + 1)]
            pattern.append(1 if reg.size and float((reg > 0).mean()) > 0.2 else 0)
        digit = _SEG_DIGITS.get(tuple(pattern))
        if digit is None:
            return None
        text += digit
    return text


# ----------------------------------------------------------------------------
# Reading one frame
# ----------------------------------------------------------------------------
def _clip_box(box, width: int, height: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return (
        int(max(0, min(width - 1, x0))),
        int(max(0, min(height - 1, y0))),
        int(max(1, min(width, x1))),
        int(max(1, min(height, y1))),
    )


def _sharpness(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _lcd_background(frame: np.ndarray, box) -> bool:
    """Digits on a plain, unsaturated, lighter background, like the gun's LCD (also in shade)."""
    h_img, w_img = frame.shape[:2]
    dh = box[3] - box[1]
    x0, y0, x1, y1 = _clip_box((box[0] - 0.3 * dh, box[1] - 0.3 * dh, box[2] + 0.3 * dh, box[3] + 0.3 * dh),
                               w_img, h_img)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0 or min(roi.shape[:2]) < 6:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # glare spots on the LCD would otherwise pull the split above the LCD's own brightness
    val = np.minimum(hsv[..., 2], np.percentile(hsv[..., 2], 90)).astype(np.uint8)
    thr, _ = cv2.threshold(val, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg = val > thr
    if not 0.3 <= float(bg.mean()) <= 0.85:
        return False
    bg_v = val[bg].astype(np.float32)
    fg_v = val[~bg].astype(np.float32)
    bg_s = hsv[..., 1][bg].astype(np.float32)
    return (
        bg_v.mean() >= 90
        and bg_s.mean() <= 80
        and bg_v.std() <= 30
        and bg_v.mean() - fg_v.mean() >= 35
    )


def _unit_next_to(texts: List[_Text], digits: _Text) -> Optional[_Text]:
    """A KPH/MPH/KMH label right of the digits, overlapping them vertically."""
    dh = digits.height
    for t in texts:
        if t is digits or not _unit_of(t.text):
            continue
        right_of = t.box[0] >= digits.box[2] - 0.3 * digits.width
        near = t.box[0] - digits.box[2] <= 2.0 * dh
        overlaps = t.box[1] <= digits.box[3] and t.box[3] >= digits.box[1] - 0.3 * dh
        if right_of and near and overlaps:
            return t
    return None


def _reconcile(seg_value: int, ocr_value: int) -> int:
    """
    The decoder and the OCR disagree. Take the OCR's number when every differing digit is one the
    decoder can get wrong in a known way: a digit with faint strokes looks like "1", and on a shaded
    LCD an unlit segment can pass as lit (an "8" where the OCR reads "9"). Otherwise keep the decoder's.
    """
    s_digits, o_digits = str(seg_value), str(ocr_value)
    if len(s_digits) != len(o_digits):
        return seg_value
    for a, b in zip(s_digits, o_digits):
        if a != b and a != "1" and not _DIGIT_SEGMENTS[a] > _DIGIT_SEGMENTS[b]:
            return seg_value
    return ocr_value


def _read_frame(frame: np.ndarray, frame_index: int) -> List[_Reading]:
    h_img, w_img = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    texts = _ocr(frame)
    readings = []
    for cand in texts:
        compact = cand.text.replace(" ", "")
        if not 1 <= len(compact) <= 5 or _unit_of(cand.text):
            continue
        dh = cand.height
        roi = _clip_box((cand.box[0] - 0.7 * dh, cand.box[1] - 0.25 * dh,
                         cand.box[2] + 0.7 * dh, cand.box[3] + 0.25 * dh), w_img, h_img)
        seg_text = decode_seven_segment(
            gray[roi[1]:roi[3], roi[0]:roi[2]],
            (cand.box[0] - roi[0], cand.box[1] - roi[1], cand.box[2] - roi[0], cand.box[3] - roi[1]),
        )
        seg_value = _as_speed_digits(seg_text) if seg_text else None
        ocr_value = _as_speed_digits(cand.text) if cand.score >= MIN_TEXT_SCORE else None
        if seg_value is None and ocr_value is None:
            continue
        if seg_value is not None and ocr_value is not None and seg_value != ocr_value:
            seg_value = _reconcile(seg_value, ocr_value)

        unit_text = _unit_next_to(texts, cand)
        numeric = any(ch.isdigit() for ch in compact.translate(_DIGIT_FIXES))
        if unit_text is not None:
            evidence = "unit"
        elif not numeric:
            continue            # OCR sees no number here (windows, signs): not the gun's display
        elif _lcd_background(frame, cand.box):
            evidence = "lcd"
        elif seg_value is not None:
            evidence = "digits"
        else:
            continue

        if seg_value is not None:
            value, source = seg_value, "segments"
            score = 1.0 if ocr_value == seg_value else 0.8
        else:
            value, source = ocr_value, "ocr"
            score = 0.6 * cand.score
        if evidence == "unit":
            score += 0.2
        elif evidence == "digits":
            score *= 0.7
        unit = _unit_of(unit_text.text) if unit_text is not None else "KPH"
        value_kmh = value * MPH_TO_KMH if unit == "MPH" else float(value)
        if not MIN_KMH <= value_kmh <= MAX_KMH:
            continue

        right = max(cand.box[2] + 1.2 * dh, unit_text.box[2] if unit_text else 0.0)
        lcd_box = _clip_box((cand.box[0] - 0.6 * dh, cand.box[1] - 0.45 * dh, right + 0.3 * dh,
                             cand.box[3] + 0.45 * dh), w_img, h_img)
        digit_box = _clip_box(cand.box, w_img, h_img)
        readings.append(_Reading(
            frame_index=frame_index,
            value_kmh=round(value_kmh, 1),
            raw_value=value,
            unit=unit,
            score=score,
            digit_box=digit_box,
            lcd_box=lcd_box,
            sharpness=_sharpness(gray[digit_box[1]:digit_box[3], digit_box[0]:digit_box[2]]),
            source=source,
            evidence=evidence,
            agree=seg_value is not None and seg_value == ocr_value,
        ))
    return readings


# ----------------------------------------------------------------------------
# Video
# ----------------------------------------------------------------------------
def _open_capture(video_path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    cap.set(getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", 49), 1.0)   # phone videos: apply rotation metadata
    return cap


def _grab(cap: cv2.VideoCapture, index: int) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok and frame is not None else None


def _prepare(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if max(h, w) > MAX_FRAME_SIDE:
        s = MAX_FRAME_SIDE / max(h, w)
        frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return frame


def _save_images(frame: np.ndarray, best: _Reading, output_dir: str, confirmed: bool = True) -> Tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    x0, y0, x1, y1 = best.lcd_box
    lcd_crop = frame[y0:y1, x0:x1].copy()
    if lcd_crop.shape[0] < 240:
        s = 240.0 / max(lcd_crop.shape[0], 1)
        lcd_crop = cv2.resize(lcd_crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    lcd_path = os.path.join(output_dir, LCD_IMAGE_NAME)
    cv2.imwrite(lcd_path, lcd_crop, [cv2.IMWRITE_JPEG_QUALITY, 92])

    marked = frame.copy()
    h, w = marked.shape[:2]
    thick = max(2, int(round(max(h, w) / 400)))
    color = (0, 220, 0) if confirmed else (0, 200, 255)     # green, or orange: needs checking
    cv2.rectangle(marked, (x0, y0), (x1, y1), color, thick)
    label = f"RADAR {best.value_kmh:g} km/h"
    if best.unit == "MPH":
        label += f" ({best.raw_value} mph)"
    if not confirmed:
        label += " ? (not confirmed)"
    font_scale = max(0.8, max(h, w) / 1400.0)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
    ty = y0 - 12 if y0 - th - 24 > 0 else min(h - 6, y1 + th + 18)
    tx = int(np.clip(x0, 6, max(6, w - tw - 6)))
    cv2.rectangle(marked, (tx - 6, ty - th - 10), (tx + tw + 6, ty + base + 4), (0, 0, 0), -1)
    cv2.putText(marked, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thick, cv2.LINE_AA)
    frame_path = os.path.join(output_dir, FRAME_IMAGE_NAME)
    cv2.imwrite(frame_path, marked, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return frame_path, lcd_path


def _not_found(status: str, message: str, frames_scanned: int = 0) -> Dict[str, Any]:
    return {
        "status": status,
        "speed_kmh": None,
        "candidate_kmh": None,
        "raw_value": None,
        "unit": None,
        "frame_index": None,
        "time_s": None,
        "confidence": 0.0,
        "votes": 0,
        "frames_scanned": frames_scanned,
        "problems": [],
        "readings": [],
        "frame_image": None,
        "lcd_image": None,
        "message": message,
    }


def _is_solid(readings: List[_Reading]) -> bool:
    """Readings of one number that make it a real display reading: on the gun, and read twice."""
    return (any(r.evidence in ("unit", "lcd") for r in readings)
            and (any(r.agree for r in readings) or len({r.frame_index for r in readings}) >= 2))


def _current_display(readings: List[_Reading]) -> List[_Reading]:
    """
    Drop numbers the display showed before it changed: the gun shows the previous delivery's
    speed until it measures the new one, so a number seen only before another number appeared
    on the gun in at least two frames is the old reading.
    """
    by_value: Dict[float, List[_Reading]] = defaultdict(list)
    for r in readings:
        by_value[r.value_kmh].append(r)
    first = {v: min(r.frame_index for r in rs) for v, rs in by_value.items()}
    last = {v: max(r.frame_index for r in rs) for v, rs in by_value.items()}
    current = []
    for v, rs in by_value.items():
        superseded = any(w != v and first[w] > last[v] and _is_solid(ws) and len({r.frame_index for r in ws}) >= 2
                         for w, ws in by_value.items())
        if not superseded:
            current.extend(rs)
    return current


def _assess(readings: List[_Reading]) -> Tuple[float, float, List[str]]:
    """
    The winning speed, its share of the vote weight, and the reasons it is not confirmed
    (an empty list means confirmed).
    """
    readings = _current_display(readings)
    weights: Dict[float, float] = defaultdict(float)
    for r in readings:
        weights[r.value_kmh] += r.score
    winner = max(weights, key=weights.get)
    share = weights[winner] / max(sum(weights.values()), 1e-9)
    mine = [r for r in readings if r.value_kmh == winner]
    problems = []
    if not any(r.evidence in ("unit", "lcd") for r in mine):
        problems.append("no KPH label or LCD background around the digits")
    elif not _is_solid(mine):
        problems.append("the number was read only once")
    if share < MIN_SHARE:
        problems.append(f"other numbers were read too ({share:.0%} of the vote)")
    rivals = sorted({r.value_kmh for r in readings if r.value_kmh != winner and r.agree})
    if rivals:
        problems.append("another number was also read clearly: " + ", ".join(f"{v:g}" for v in rivals))
    return winner, share, problems


def read_radar_speed(
    video_path: str,
    output_dir: Optional[str] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """
    Read the speed shown on a radar gun in the video.

    Returns a dict with status "READ" (speed found and confirmed), "UNCERTAIN"
    (a gun display was seen but its number could not be confirmed: speed_kmh is
    None and candidate_kmh holds the unconfirmed number), "NOT_FOUND" (no
    readable radar gun) or "UNAVAILABLE" (OCR engine not installed). When
    output_dir is given and a display was read, the marked frame and the LCD
    crop are saved there as radar_frame.jpg and radar_lcd.jpg.
    """
    if not ocr_available():
        return _not_found("UNAVAILABLE", "OCR engine not installed (pip install rapidocr_onnxruntime).")

    cap = _open_capture(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_frames <= 0:
            return _not_found("NOT_FOUND", "Video has no readable frames.")

        step = max(1, int(round(fps * STEP_S)), int(np.ceil(n_frames / MAX_FRAMES)))
        indices = list(range(n_frames - 1, -1, -step))
        window = int(round(LATEST_WINDOW_S * fps))

        scanned = set()

        def read_at(idx: int) -> Optional[List[_Reading]]:
            frame = _grab(cap, idx)
            if frame is None:
                return None
            scanned.add(idx)
            return _read_frame(_prepare(frame), idx)

        # Newest frames first: the newest reading is the one for this delivery.
        readings: List[_Reading] = []
        misses = 0
        for i, idx in enumerate(indices):
            if progress_callback is not None:
                progress_callback(0.85 * i / max(len(indices), 1))
            if readings and idx < readings[0].frame_index - window:
                break   # older frames may still show the previous delivery's speed
            found = read_at(idx)
            if found is None:
                continue
            if found:
                readings.extend(found)
                misses = 0
            elif readings:
                misses += 1
                if misses >= MISSES_AFTER_FOUND:
                    break
            if readings:
                counts: Dict[float, int] = defaultdict(int)
                for r in readings:
                    counts[r.value_kmh] += 1
                if max(counts.values()) >= ENOUGH_AGREEING:
                    break

        if not readings:
            if progress_callback is not None:
                progress_callback(1.0)
            return _not_found("NOT_FOUND", "No radar gun speed display found in the video.", len(scanned))

        winner, share, problems = _assess(readings)
        if problems:
            # Not confirmed yet: read the frames around the gun closely, nearest first.
            newest = max(r.frame_index for r in readings)
            lo = max(min(r.frame_index for r in readings) - int(CONFIRM_PAD_S * fps), newest - window, 0)
            hi = min(newest + int(CONFIRM_PAD_S * fps), n_frames - 1)
            fine = max(1, int(round(fps * CONFIRM_STEP_S)))
            near = [r.frame_index for r in readings if r.value_kmh == winner]
            extra = sorted((i for i in range(lo, hi + 1, fine) if i not in scanned),
                           key=lambda i: min(abs(i - f) for f in near))[:CONFIRM_MAX_FRAMES]
            for k, idx in enumerate(extra):
                if progress_callback is not None:
                    progress_callback(0.85 + 0.15 * k / len(extra))
                readings.extend(read_at(idx) or [])
                winner, share, problems = _assess(readings)
                if not problems:
                    break

        if progress_callback is not None:
            progress_callback(1.0)

        agreeing = [r for r in readings if r.value_kmh == winner]
        # Prefer large, sharp, confidently read digits for the saved image.
        best = max(agreeing, key=lambda r: r.score * np.sqrt(max(r.sharpness, 1e-6))
                   * np.sqrt(max(r.digit_box[3] - r.digit_box[1], 1)))

        confirmed = not problems
        frame_path = lcd_path = None
        if output_dir:
            frame = _grab(cap, best.frame_index)
            if frame is not None:
                frame_path, lcd_path = _save_images(_prepare(frame), best, output_dir, confirmed)

        if confirmed:
            message = f"Radar speed {winner:g} km/h read from frame {best.frame_index}."
        else:
            message = (f"A radar gun display was seen, but its reading ({winner:g} km/h?) could not be "
                       f"confirmed: {'; '.join(problems)}. Check the radar frame image.")
        return {
            "status": "READ" if confirmed else "UNCERTAIN",
            "speed_kmh": winner if confirmed else None,
            "candidate_kmh": winner,
            "raw_value": best.raw_value,
            "unit": best.unit,
            "frame_index": best.frame_index,
            "time_s": round(best.frame_index / fps, 3),
            "confidence": round(share, 3),
            "votes": len({r.frame_index for r in agreeing}),
            "frames_scanned": len(scanned),
            "problems": problems,
            "readings": [
                {"frame_index": r.frame_index, "speed_kmh": r.value_kmh, "unit": r.unit,
                 "source": r.source, "evidence": r.evidence, "agree": r.agree, "score": round(r.score, 3)}
                for r in sorted(readings, key=lambda r: r.frame_index)
            ],
            "frame_image": frame_path,
            "lcd_image": lcd_path,
            "message": message,
        }
    finally:
        cap.release()


if __name__ == "__main__":
    import argparse
    import json
    import time

    parser = argparse.ArgumentParser(description="Read the radar gun speed shown in a delivery video.")
    parser.add_argument("video", nargs="+", help="Video file(s)")
    parser.add_argument("--output-dir", default=None, help="Save radar_frame.jpg and radar_lcd.jpg here "
                        "(one sub-folder per video when several are given)")
    args = parser.parse_args()
    for path in args.video:
        out = args.output_dir
        if out and len(args.video) > 1:
            out = os.path.join(out, os.path.splitext(os.path.basename(path))[0])
        t0 = time.time()
        res = read_radar_speed(path, output_dir=out)
        res["elapsed_s"] = round(time.time() - t0, 1)
        print(json.dumps({"video": os.path.basename(path), **res}), flush=True)
