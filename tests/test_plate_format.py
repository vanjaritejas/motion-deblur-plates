import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from deblur.plate_format import check

# the 7 wrong readings from the 320-image benchmark (truth, OCR reading)
BENCH_FAILURES = [
    ("DL81XV1013", "DL81XV101311"),  # ghost characters at the end
    ("MH72EK6867", "MH72EK6867L"),   # ghost character
    ("GJ55BV2028", "G355BV2028"),    # J read as 3
    ("GJ75NB3622", "G375NB3622"),
    ("GJ55BV2028", "CJ55BV2028"),    # G read as C
    ("GJ75NB3622", "CU75NB3622"),    # G->C and J->U
    ("DL81XV1013", "OL81XV1013"),    # D read as O
]


@pytest.mark.parametrize("truth,read", BENCH_FAILURES)
def test_repairs_benchmark_failures(truth, read):
    r = check(read)
    assert r.valid and r.corrected and r.text == truth


@pytest.mark.parametrize("plate", ["MH12AB1234", "DL7C1234", "KA05MZ0937", "TN221234",
                                   "UP32LNA5180", "OD02AB0001"])
def test_valid_plates_unchanged(plate):
    r = check(plate)
    assert r.valid and not r.corrected and r.text == plate and r.cost == 0


@pytest.mark.parametrize("junk", ["", "IND", "HELLOWORLD", "1234", "XX12AB1234ZZZZ"])
def test_junk_is_invalid(junk):
    r = check(junk)
    assert not r.valid and r.text == junk


def test_digit_slot_repair():
    assert check("MH12AB12S4").text == "MH12AB1254"  # S in a digit slot -> 5


def test_correct_benchmark_reads_never_changed():
    path = os.path.join(os.path.dirname(__file__), "..", "results", "benchmark.csv")
    if not os.path.exists(path):
        pytest.skip("run scripts/benchmark.py first")
    for row in csv.DictReader(open(path)):
        for col in ("read_blur", "read_deblur"):
            if row[col] == row["plate"]:
                assert check(row[col]).text == row["plate"]
