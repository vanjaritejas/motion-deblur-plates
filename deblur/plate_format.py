"""Check and repair OCR readings against the Indian number-plate format.

Format:  SS DD LLL NNNN
  SS   state/UT code, from a fixed list (MH, DL, KA, ...)
  DD   district number, 1-2 digits
  LLL  series, 0-3 letters
  NNNN 4 digits

Two OCR failure modes seen after deblurring are repaired:
  * look-alike glyphs: a letter read in a digit slot or vice versa
    (G3 -> GJ, OL -> DL, 5 -> S ...), only between visually similar pairs
  * ghost characters: deconvolution ringing at the plate edge read as extra
    characters (DL81XV101311 -> DL81XV1013), by trimming the ends

Every repair has a cost; the cheapest parse that fits the format wins. A
reading that already fits costs 0 and is returned unchanged. If no parse
fits within MAX_COST, the reading is returned as-is and flagged invalid.
"""
from __future__ import annotations

from dataclasses import dataclass

STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP "
    "MZ NL OD OR PB PY RJ SK TN TR TS UK UP WB".split())

# digit read where a letter belongs -> the letter it probably was
LETTER_FOR_DIGIT = {"0": "O", "1": "I", "2": "Z", "3": "J", "4": "A",
                    "5": "S", "6": "G", "7": "T", "8": "B"}
# letter read where a digit belongs -> the digit it probably was
DIGIT_FOR_LETTER = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1",
                    "Z": "2", "J": "3", "A": "4", "S": "5", "G": "6", "T": "7",
                    "B": "8"}
# letter/letter look-alikes, used only to repair state codes
SIMILAR_LETTERS = {frozenset(p) for p in
                   ("CG", "OD", "OQ", "DQ", "UJ", "IL", "IJ", "MN", "VY", "PR", "EF", "KX")}

SWAP_COST = 0.6    # per look-alike substitution
TRIM_COST = 0.35   # per ghost character trimmed from either end
MAX_TRIM = 2
MAX_COST = 1.5


@dataclass
class FormatResult:
    text: str        # repaired reading (or the input, if nothing fitted)
    valid: bool      # fits the format after repair
    corrected: bool  # text differs from the input
    cost: float


def _as_letter(c: str) -> tuple[str, float] | None:
    if c.isalpha():
        return c, 0.0
    return (LETTER_FOR_DIGIT[c], SWAP_COST) if c in LETTER_FOR_DIGIT else None


def _as_digit(c: str) -> tuple[str, float] | None:
    if c.isdigit():
        return c, 0.0
    return (DIGIT_FOR_LETTER[c], SWAP_COST) if c in DIGIT_FOR_LETTER else None


def _state(s: str) -> tuple[str, float] | None:
    letters, cost = "", 0.0
    for c in s:
        r = _as_letter(c)
        if r is None:
            return None
        letters += r[0]
        cost += r[1]
    if letters in STATE_CODES:
        return letters, cost
    best = None
    for code in STATE_CODES:  # one look-alike letter swap
        diff = [(a, b) for a, b in zip(letters, code) if a != b]
        if len(diff) == 1 and frozenset(diff[0]) in SIMILAR_LETTERS:
            cand = (code, cost + SWAP_COST)
        elif len(diff) == 2 and all(frozenset(d) in SIMILAR_LETTERS for d in diff):
            cand = (code, cost + 2 * SWAP_COST)
        else:
            continue
        if best is None or cand[1] < best[1]:
            best = cand
    return best


def _parse(s: str) -> tuple[str, float] | None:
    """Cheapest way to read `s` exactly as SS + D{1,2} + L{0,3} + N{4}."""
    best = None
    for nd in (2, 1):
        for nl in (0, 1, 2, 3):
            if 2 + nd + nl + 4 != len(s):
                continue
            st = _state(s[:2])
            if st is None:
                continue
            out, cost = st[0], st[1]
            slots = [_as_digit] * nd + [_as_letter] * nl + [_as_digit] * 4
            for c, conv in zip(s[2:], slots):
                r = conv(c)
                if r is None:
                    break
                out += r[0]
                cost += r[1]
            else:
                if best is None or cost < best[1]:
                    best = (out, cost)
    return best


def check(text: str) -> FormatResult:
    """`text` is a normalised OCR reading (A-Z, 0-9 only)."""
    best = None
    for a in range(MAX_TRIM + 1):
        for b in range(MAX_TRIM + 1):
            s = text[a:len(text) - b]
            r = _parse(s)
            if r is None:
                continue
            cost = r[1] + TRIM_COST * (a + b)
            if best is None or cost < best[1]:
                best = (r[0], cost)
    if best is None or best[1] > MAX_COST:
        return FormatResult(text, False, False, float("inf"))
    return FormatResult(best[0], True, best[0] != text, round(best[1], 2))
