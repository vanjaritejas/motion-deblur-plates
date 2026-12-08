"""Build the README figures in docs/ from results/*.csv.

Run from the repo root after scripts/benchmark.py:
    .venv/bin/python scripts/make_figures.py
"""
import csv, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deblur.core import _cepstrum, _gray_f, apply_blur, deblur, deconvolve, estimate_motion, motion_psf
from deblur.ocr import read_plate
from make_samples import make_plate

# ---- style (reference palette, light surface) ------------------------------
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"  # final = series-1, raw OCR = series-2, blurred = baseline
GOOD, BAD = "#008a17", "#d03b3b"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})
os.makedirs("docs", exist_ok=True)


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def deg(a):
    """Angle label without '-0'."""
    v = round(float(a)) % 180
    return f"{v}°"


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save(fig, name):
    fig.savefig(f"docs/{name}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("docs/" + name)


bench = load("results/benchmark.csv")
noise = load("results/noise.csv")


def by(rows, key, fn):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    xs = sorted(g)
    return np.array(xs), np.array([fn(g[x]) for x in xs])


def exact(col):
    return lambda rs: 100 * np.mean([r[col] == r["plate"] for r in rs])


def mean(col):
    return lambda rs: np.mean([r[col] for r in rs])


def line_pair(ax, x, yb, yd, fmt="{:.0f}%", yf=None):
    ax.plot(x, yb, "-o", color=GRAY, label="Blurred input", markeredgecolor=SURFACE, markeredgewidth=2)
    if yf is None:
        ax.plot(x, yd, "-o", color=BLUE, label="After deblurring", markeredgecolor=SURFACE, markeredgewidth=2)
    else:  # raw OCR underneath, format-checked result on top: orange shows only where the check helped
        ax.plot(x, yd, "-o", color=ORANGE, label="After deblurring (raw OCR)",
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.plot(x, yf, "-o", color=BLUE, label="+ plate-format check", markeredgecolor=SURFACE,
                markeredgewidth=2)
        yd = yf
    # selective direct labels: last point of each series
    ax.annotate(fmt.format(yd[-1]), (x[-1], yd[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=10)
    ax.annotate(fmt.format(yb[-1]), (x[-1], yb[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=10)
    ax.legend(loc="lower left")


# ---- 1. hero: ground truth / blurred / deblurred + OCR ---------------------
def hero():
    cases = [("MH 12 AB 1234", 15, 0), ("DL 07 KC 4821", 25, 10),
             ("KA 51 MZ 0937", 35, 0), ("TN 22 RP 6610", 45, 20)]
    fig, axs = plt.subplots(len(cases), 3, figsize=(13, 2.15 * len(cases)))
    for row, (p, L, A) in enumerate(cases):
        sharp = make_plate(p)
        b = apply_blur(sharp, L, A, noise=0.005, seed=row)
        out, est = deblur(b)
        truth = p.replace(" ", "")
        panels = [(sharp, "Ground truth", truth, None),
                  (b, f"Blurred: {L}px at {A}°", read_plate(b).text, truth),
                  (out, f"Deblurred: est. {est.length:.0f}px at {deg(est.angle)}", read_plate(out).text, truth)]
        for col, (img, title, txt, t) in enumerate(panels):
            ax = axs[row, col]
            ax.imshow(rgb(img[40:200]))
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(title, fontsize=11, fontweight="normal", color=TEXT2)
            if t is None:
                label, color = f"plate: {txt}", TEXT
            elif txt == t:
                label, color = f"OCR: {txt}  ✓", GOOD
            else:
                label, color = f"OCR: {txt or 'nothing read'}  ✗", BAD
            ax.text(0.5, -0.1, label, transform=ax.transAxes, ha="center", va="top",
                    fontsize=11, family="monospace", color=color, fontweight="bold")
    fig.subplots_adjust(hspace=0.55, wspace=0.04)
    save(fig, "hero.png")


# ---- 2. how it works --------------------------------------------------------
def how_it_works():
    L, A = 30, 20
    sharp = make_plate("GJ 05 HT 7742")
    b = apply_blur(sharp, L, A, noise=0.005)
    g = _gray_f(b)
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((g - g.mean()) * win))))
    cep = _cepstrum(g).astype(np.float32)
    cep = cep - cv2.GaussianBlur(cep, (0, 0), 3)
    est = estimate_motion(b)
    out, _ = deblur(b)
    h, w = cep.shape
    cy, cx = h // 2, w // 2
    R = 45
    crop = cep[cy - R:cy + R + 1, cx - R:cx + R + 1]
    t = np.deg2rad(est.angle)
    d = est.length - 1
    px, py = R + d * np.cos(t), R - d * np.sin(t)

    fig, axs = plt.subplots(1, 5, figsize=(17, 3.6), gridspec_kw={"width_ratios": [2.2, 1.1, 1.1, 1.1, 2.2]})
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].imshow(rgb(b)); axs[0].set_title("1  Blurred input")
    sh, sw = spec.shape
    spec = spec[:, (sw - sh) // 2:(sw + sh) // 2]  # square centre crop
    axs[1].imshow(spec, cmap="gray"); axs[1].set_title("2  Spectrum")
    axs[1].text(0.5, -0.06, "dark stripes =\nzeros of the blur", transform=axs[1].transAxes,
                ha="center", va="top", fontsize=9, color=TEXT2)
    lim = np.percentile(np.abs(crop), 99.5)
    axs[2].imshow(crop, cmap="gray", vmin=-lim, vmax=lim)
    for sx, sy in ((px, py), (2 * R - px, 2 * R - py)):
        axs[2].add_patch(plt.Circle((sx, sy), 4.5, fill=False, color=BLUE, lw=2))
    axs[2].plot([2 * R - px, px], [2 * R - py, py], color=BLUE, lw=1, ls=":")
    axs[2].set_title("3  Cepstrum")
    axs[2].text(0.5, -0.06, "dark peaks: distance = length,\ndirection = angle", transform=axs[2].transAxes,
                ha="center", va="top", fontsize=9, color=TEXT2)
    k = motion_psf(est.length, est.angle, size=41)
    axs[3].imshow(k, cmap="gray_r", interpolation="nearest")
    axs[3].set_title("4  Estimated kernel")
    axs[3].text(0.5, -0.06, f"{est.length:.1f}px at {deg(est.angle)}\n(true {L}px at {A}°)",
                transform=axs[3].transAxes, ha="center", va="top", fontsize=9, color=TEXT2)
    axs[4].imshow(rgb(out)); axs[4].set_title("5  Deconvolved + OCR")
    axs[4].text(0.5, -0.06, f"OCR: {read_plate(out).text}", transform=axs[4].transAxes, ha="center",
                va="top", fontsize=11, family="monospace", color=GOOD, fontweight="bold")
    fig.subplots_adjust(wspace=0.15)
    save(fig, "how_it_works.png")


# ---- 3. OCR accuracy vs blur length ----------------------------------------
def ocr_accuracy():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    x, yb = by(bench, "length", exact("read_blur"))
    _, yd = by(bench, "length", exact("read_deblur"))
    _, yf = by(bench, "length", exact("fixed_deblur"))
    line_pair(axs[0], x, yb, yd, yf=yf)
    axs[0].set_title("Plates read exactly right")
    axs[0].set_xlabel("Motion blur length (px)"); axs[0].set_ylabel("% of plates")
    axs[0].set_ylim(-4, 108); axs[0].set_xticks(x)
    x, cb = by(bench, "length", lambda rs: 100 * np.mean([r["char_blur"] for r in rs]))
    _, cd = by(bench, "length", lambda rs: 100 * np.mean([r["char_deblur"] for r in rs]))
    _, cf = by(bench, "length", lambda rs: 100 * np.mean([r["char_fixed_deblur"] for r in rs]))
    line_pair(axs[1], x, cb, cd, yf=cf)
    axs[1].set_title("Characters read correctly")
    axs[1].set_xlabel("Motion blur length (px)"); axs[1].set_ylabel("% of characters")
    axs[1].set_ylim(-4, 108); axs[1].set_xticks(x)
    fig.text(0.0, -0.04, f"{len(bench)} synthetic plates: 8 plate numbers x 10 blur lengths x 4 angles (0-30°), 0.5% noise. OCR: Apple Vision.",
             color=TEXT2, fontsize=9)
    fig.subplots_adjust(wspace=0.22)
    save(fig, "ocr_accuracy.png")


# ---- 4. image quality -------------------------------------------------------
def quality():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    x, pb = by(bench, "length", mean("psnr_blur"))
    _, pd = by(bench, "length", mean("psnr_deblur"))
    line_pair(axs[0], x, pb, pd, fmt="{:.1f} dB")
    axs[0].set_title("PSNR vs ground truth (higher = closer)")
    axs[0].set_xlabel("Motion blur length (px)"); axs[0].set_ylabel("dB"); axs[0].set_xticks(x)
    x, sb = by(bench, "length", mean("ssim_blur"))
    _, sd = by(bench, "length", mean("ssim_deblur"))
    line_pair(axs[1], x, sb, sd, fmt="{:.2f}")
    axs[1].set_title("SSIM vs ground truth (1 = identical)")
    axs[1].set_xlabel("Motion blur length (px)"); axs[1].set_ylabel("SSIM"); axs[1].set_xticks(x)
    axs[1].set_ylim(0, 1.02)
    fig.subplots_adjust(wspace=0.22)
    save(fig, "image_quality.png")


# ---- 5. blur estimation accuracy -------------------------------------------
def estimation():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    tl = np.array([r["length"] for r in bench]); el = np.array([r["est_length"] for r in bench])
    jitter = (np.random.default_rng(0).random(len(tl)) - 0.5) * 1.2
    axs[0].plot([0, 55], [0, 55], color=GRAY, lw=1, ls="--", label="perfect estimate")
    axs[0].scatter(tl + jitter, el, s=26, color=BLUE, edgecolor=SURFACE, linewidth=1, label="one image", zorder=3)
    axs[0].set_title("Estimated vs true blur length")
    axs[0].set_xlabel("True length (px)"); axs[0].set_ylabel("Estimated length (px)")
    axs[0].legend(loc="upper left")
    x, le = by(bench, "length", lambda rs: np.mean([r["len_err"] for r in rs]))
    _, ae = by(bench, "length", lambda rs: np.mean([r["ang_err"] for r in rs]))
    bars = axs[1].bar(x, ae, width=3.2, color=BLUE, edgecolor=SURFACE, linewidth=2)
    for bx, by_ in zip(x, ae):
        axs[1].annotate(f"{by_:.1f}°", (bx, by_), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT)
    axs[1].set_title("Mean angle error")
    axs[1].set_xlabel("True length (px)"); axs[1].set_ylabel("degrees"); axs[1].set_xticks(x)
    axs[1].grid(axis="x", visible=False)
    fig.subplots_adjust(wspace=0.22)
    save(fig, "estimation.png")


# ---- 6. noise robustness ----------------------------------------------------
def noise_fig():
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x, yb = by(noise, "noise", exact("read_blur"))
    _, yd = by(noise, "noise", exact("read_deblur"))
    x = x * 100
    line_pair(ax, x, yb, yd)
    ax.set_title("Sensor noise vs plate read (25px blur)")
    ax.set_xlabel("Noise level (% of full brightness, std. dev.)"); ax.set_ylabel("% plates read exactly")
    ax.set_ylim(-4, 108); ax.set_xticks(x)
    ax.legend(loc="upper right")
    save(fig, "noise.png")


# ---- 7. smoothing slider ----------------------------------------------------
def smoothing():
    sharp = make_plate("UP 32 LN 5180")
    b = apply_blur(sharp, 35, 0, noise=0.01)
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.4))
    for ax, (k, name) in zip(axs, [(0.002, "too little: noise and ringing"),
                                   (None, "auto (0.049)"),
                                   (0.5, "too much: stays soft")]):
        out = deconvolve(b, 35, 0, k) if k else deblur(b, 35, 0)[0]
        ax.imshow(rgb(out[40:200])); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        txt = read_plate(out, check_format=False).text  # raw OCR: this figure is about smoothing
        ok = txt == "UP32LN5180"
        ax.set_title(f"Smoothing {name}", fontsize=11, fontweight="normal", color=TEXT2)
        ax.text(0.5, -0.08, f"raw OCR: {txt or 'nothing read'}  {'✓' if ok else '✗'}", transform=ax.transAxes,
                ha="center", va="top", family="monospace", fontweight="bold", color=GOOD if ok else BAD)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "smoothing.png")


# ---- 8. failure cases ------------------------------------------------------
def failures():
    def spaced(t):  # benchmark plates are always SS DD LL NNNN
        return f"{t[:2]} {t[2:4]} {t[4:6]} {t[6:]}"
    bad = [r for r in bench if r["read_deblur"] != r["plate"]]
    bad.sort(key=lambda r: -r["conf_deblur"])
    bad = bad[:8]
    if not bad:
        return
    fig, axs = plt.subplots(len(bad), 2, figsize=(11, 2.1 * len(bad)), squeeze=False)
    for row, r in enumerate(bad):
        L, A, i = int(r["length"]), int(r["angle"]), int(r["idx"])
        sharp = make_plate(spaced(r["plate"]))
        b = apply_blur(sharp, L, A, noise=r["noise"], seed=i * 1000 + L * 10 + A)
        out, est = deblur(b)
        for col, (img, title) in enumerate([(b, f"Blurred: {L}px at {A}°"),
                                            (out, f"Deblurred: est. {est.length:.0f}px at {deg(est.angle)}")]):
            ax = axs[row, col]
            ax.imshow(rgb(img[40:200])); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(title, fontsize=11, fontweight="normal", color=TEXT2)
        fixed_ok = r["fixed_deblur"] == r["plate"]
        axs[row, 0].text(0.5, -0.08, f"truth {r['plate']}", transform=axs[row, 0].transAxes,
                         ha="center", va="top", family="monospace", fontweight="bold", color=TEXT)
        axs[row, 1].text(0.5, -0.08,
                         f"OCR {r['read_deblur'] or '-'} ✗  →  format check {r['fixed_deblur']} {'✓' if fixed_ok else '✗'}",
                         transform=axs[row, 1].transAxes, ha="center", va="top",
                         family="monospace", fontweight="bold", color=GOOD if fixed_ok else BAD)
    fig.subplots_adjust(hspace=0.55, wspace=0.04)
    save(fig, "failures.png")


if __name__ == "__main__":
    hero(); how_it_works(); ocr_accuracy(); quality(); estimation(); noise_fig(); smoothing(); failures()
