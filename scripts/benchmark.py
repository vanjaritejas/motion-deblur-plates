"""Full benchmark -> results/benchmark.csv and results/noise.csv

Grid: 8 random plates x 10 blur lengths x 4 angles (0.5% noise) = 320 images,
plus a noise study (25 px blur, 5 noise levels, 8 plates x 2 angles).
For every image we record blur-estimation error, PSNR/SSIM and the OCR reading
of both the blurred and the deblurred image.
Run from the repo root:
    .venv/bin/python scripts/benchmark.py                 # main set (plate seed 7)
    .venv/bin/python scripts/benchmark.py --seed 2026     # held-out plates
"""
import argparse, csv, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2, numpy as np
from deblur.core import apply_blur, deblur, psnr
from deblur.ocr import available, char_accuracy, read_plate
from make_samples import make_plate

assert available(), "needs macOS + pyobjc-framework-Vision"


def ssim(a, b):
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    s_a = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a ** 2
    s_b = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b ** 2
    s_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_a + s_b + C2))
    return float(m.mean())


LET = "ABCDEFGHJKLMNPRSTUVWXYZ"


def make_plates(seed, n=8):
    rng = random.Random(seed)
    return [f"{rng.choice(['MH','DL','KA','TN','GJ','UP'])} {rng.randint(1,99):02d} "
            f"{rng.choice(LET)}{rng.choice(LET)} {rng.randint(0,9999):04d}" for _ in range(n)]


def angle_err(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def run_one(plate, i, L, A, noise):
    sharp = make_plate(plate)
    truth = plate.replace(" ", "")
    b = apply_blur(sharp, L, A, noise=noise, seed=i * 1000 + L * 10 + A)
    t0 = time.perf_counter()
    out, est = deblur(b)
    ms = (time.perf_counter() - t0) * 1000
    rb, rd = read_plate(b), read_plate(out)
    return dict(plate=truth, idx=i, length=L, angle=A, noise=noise,
                est_length=est.length, est_angle=est.angle,
                len_err=round(abs(est.length - L), 2), ang_err=round(angle_err(est.angle, A), 2),
                psnr_blur=round(psnr(sharp, b), 2), psnr_deblur=round(psnr(sharp, out), 2),
                ssim_blur=round(ssim(sharp, b), 4), ssim_deblur=round(ssim(sharp, out), 4),
                # read_* = raw OCR; fixed_* = after plate-format check/repair
                read_blur=rb.ocr_text, fixed_blur=rb.text, conf_blur=round(rb.conf, 3),
                read_deblur=rd.ocr_text, fixed_deblur=rd.text, conf_deblur=round(rd.conf, 3),
                valid_deblur=int(rd.valid),
                char_blur=round(char_accuracy(rb.ocr_text, truth), 3),
                char_deblur=round(char_accuracy(rd.ocr_text, truth), 3),
                char_fixed_deblur=round(char_accuracy(rd.text, truth), 3),
                deblur_ms=round(ms, 1))


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("wrote", path, len(rows), "rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7, help="seed for the random plate numbers")
    args = ap.parse_args()
    plates = make_plates(args.seed)
    suffix = "" if args.seed == 7 else f"_seed{args.seed}"
    rows = [run_one(p, i, L, A, 0.005)
            for L in range(5, 55, 5) for A in (0, 10, 20, 30) for i, p in enumerate(plates)]
    write(f"results/benchmark{suffix}.csv", rows)
    if args.seed == 7:
        rows = [run_one(p, i, 25, A, n)
                for n in (0.0, 0.005, 0.01, 0.02, 0.04) for A in (0, 10) for i, p in enumerate(plates)]
        write("results/noise.csv", rows)
