"""OCR benchmark: does deblurring make plates readable?

For random plate numbers x blur lengths x angles, OCR the blurred image and
the deblurred image and compare against ground truth.
Metrics: exact plate match, character accuracy, and 'confident-wrong'
(OCR returned a wrong plate with confidence >= 0.9 -- the dangerous case).
"""
import random
from collections import defaultdict

from deblur.core import apply_blur, deblur
from deblur.ocr import available, char_accuracy, read_plate
from make_samples import make_plate

assert available(), "OCR backend not available (needs macOS + pyobjc-framework-Vision)"

rng = random.Random(7)
L_ = "ABCDEFGHJKLMNPRSTUVWXYZ"
def rand_plate():
    return (f"{rng.choice(['MH','DL','KA','TN','GJ','UP'])} {rng.randint(1,99):02d} "
            f"{rng.choice(L_)}{rng.choice(L_)} {rng.randint(0,9999):04d}")

plates = [rand_plate() for _ in range(8)]
LENGTHS, ANGLES = [10, 20, 30, 40, 50], [0, 10, 20]
stats = defaultdict(lambda: defaultdict(float))

for L in LENGTHS:
    for a in ANGLES:
        for i, p in enumerate(plates):
            truth = p.replace(" ", "")
            b = apply_blur(make_plate(p), L, a, noise=0.005, seed=i)
            out, _ = deblur(b)
            for name, img in (("blurred", b), ("deblurred", out)):
                r = read_plate(img)
                s = stats[(L, name)]
                s["n"] += 1
                s["exact"] += r.text == truth
                s["char"] += char_accuracy(r.text, truth)
                s["conf_wrong"] += bool(r.text) and r.text != truth and r.conf >= 0.9

print(f"{len(plates)} plates x {len(ANGLES)} angles per row, 0.5% noise\n")
print(f"{'blur':>5} | {'exact: blurred':>14} {'deblurred':>9} | {'char acc: blurred':>17} {'deblurred':>9} | {'confident-wrong (deblurred)':>27}")
tot = defaultdict(float)
for L in LENGTHS:
    b, d = stats[(L, "blurred")], stats[(L, "deblurred")]
    n = b["n"]
    for k in ("exact", "char"):
        tot["b" + k] += b[k]; tot["d" + k] += d[k]
    tot["n"] += n; tot["cw"] += d["conf_wrong"]
    print(f"{L:>4}px | {b['exact']/n:>14.0%} {d['exact']/n:>9.0%} | {b['char']/n:>17.0%} {d['char']/n:>9.0%} | {int(d['conf_wrong']):>20}/{int(n)}")
n = tot["n"]
print(f"{'all':>6} | {tot['bexact']/n:>14.0%} {tot['dexact']/n:>9.0%} | {tot['bchar']/n:>17.0%} {tot['dchar']/n:>9.0%} | {int(tot['cw']):>20}/{int(n)}")
