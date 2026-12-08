"""Plate localisation + OCR.

OCR backend: Apple Vision (VNRecognizeTextRequest) via pyobjc. It runs fully
on-device and needs no model download, but is macOS-only. `available()` tells
callers whether OCR can run.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import plate_format

try:
    import Vision
    from Foundation import NSData
    _HAVE_VISION = True
except Exception:  # not macOS / pyobjc missing
    _HAVE_VISION = False


def available() -> bool:
    return _HAVE_VISION


@dataclass
class TextLine:
    text: str
    conf: float
    box: tuple[int, int, int, int]  # x, y, w, h in pixels


@dataclass
class PlateRead:
    text: str = ""            # final plate string, e.g. "MH12AB1234" (format-repaired)
    raw: str = ""             # what OCR literally returned
    ocr_text: str = ""        # normalised OCR string before format repair
    valid: bool = False       # fits the plate format (after repair)
    corrected: bool = False   # format repair changed the reading
    conf: float = 0.0
    box: tuple[int, int, int, int] | None = None
    lines: list[TextLine] = field(default_factory=list)


# --------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------
def ocr(img: np.ndarray) -> list[TextLine]:
    if not _HAVE_VISION:
        return []
    h, w = img.shape[:2]
    ok, buf = cv2.imencode(".png", img)
    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(False)  # plates aren't dictionary words
    success, err = handler.performRequests_error_([req], None)
    if not success:
        return []
    lines = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        c = cand[0]
        bb = obs.boundingBox()  # normalised, origin bottom-left
        x = int(bb.origin.x * w)
        bw = int(bb.size.width * w)
        bh = int(bb.size.height * h)
        y = int((1 - bb.origin.y - bb.size.height) * h)
        lines.append(TextLine(str(c.string()), float(c.confidence()), (x, y, bw, bh)))
    return lines


# --------------------------------------------------------------------------
# Plate selection
# --------------------------------------------------------------------------
# OCR sometimes returns Cyrillic/Greek look-alikes (e.g. Cyrillic "М")
_HOMOGLYPHS = str.maketrans("АВЕКМНОРСТХУІЈЅΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",
                            "ABEKMHOPCTXYIJSABEZHIKMNOPTYX")


def normalise(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper().translate(_HOMOGLYPHS))


def _plate_score(line: TextLine) -> float:
    t = normalise(line.text)
    if not 4 <= len(t) <= 12:
        return 0.0
    has_l, has_d = bool(re.search(r"[A-Z]", t)), bool(re.search(r"\d", t))
    shape = 1.0 if (has_l and has_d) else 0.4
    return shape * line.conf * min(len(t), 10) / 10


def read_plate(img: np.ndarray, check_format: bool = True) -> PlateRead:
    """OCR the image and return the most plate-like line. With check_format,
    the reading is validated (and repaired if possible) against the Indian
    plate format, and lines that fit the format are preferred."""
    lines = ocr(img)
    if not lines:
        return PlateRead(lines=lines)

    def rank(line):
        base = _plate_score(line)
        if not check_format or base == 0:
            return base, None
        fr = plate_format.check(normalise(line.text))
        return base + (1.0 if fr.valid else 0.0), fr

    scored = [(rank(l), l) for l in lines]
    (score, fr), best = max(scored, key=lambda t: t[0][0])
    if score == 0:
        return PlateRead(lines=lines)
    t = normalise(best.text)
    return PlateRead(text=fr.text if fr else t, raw=best.text, ocr_text=t, conf=best.conf,
                     valid=bool(fr and fr.valid), corrected=bool(fr and fr.corrected),
                     box=best.box, lines=lines)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, truth: str) -> float:
    if not truth:
        return 0.0
    return max(0.0, 1 - levenshtein(pred, truth) / len(truth))


def draw(img: np.ndarray, read: PlateRead, color=(0, 220, 0)) -> np.ndarray:
    out = img.copy()
    if read.box:
        x, y, w, h = read.box
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    return out
