# Motion Deblur for Number Plates

When a car drives past a camera fast, its number plate smears into an unreadable streak. This project **estimates the motion blur from the image alone, reverses it, and reads the plate with OCR**. It includes a web app where you upload a blurred photo and get back the sharpened image and the plate text.

![Before and after: blurred plates that OCR cannot read become readable after deblurring](docs/hero.png)

**Headline result (320 synthetic test images):** exact plate reads go from **38% → 98%** with deblurring alone, and to **100%** after a plate-format check repairs OCR slips. On a held-out set of 320 images with plate numbers never used during development, the full pipeline reads **99.7%** of plates correctly. At 35px of blur and longer, no blurred plate was read correctly.

No neural network and no training: the whole pipeline is classical signal processing (NumPy + OpenCV), and takes ~76 ms per 640×240 image on an Apple M5.

---

## How it works

![Pipeline: blurred input, spectrum, cepstrum peak, estimated kernel, deconvolved result](docs/how_it_works.png)

1. **Blurred input.** A moving car smears every point into a short straight line: the image is the sharp image convolved with a *line kernel* of some length L and angle θ.
2. **Spectrum.** In the frequency domain, that line kernel becomes a sinc function. Its zeros show up as evenly spaced dark stripes, perpendicular to the motion.
3. **Cepstrum.** Taking the inverse FFT of the log spectrum turns those regular stripes into a single dark peak. The **peak's distance from the centre is the blur length, and its direction is the blur angle**. One peak search, refined to sub-pixel accuracy, gives both. This is *blind* estimation: no information about the camera or the car is needed.
4. **Estimated kernel.** The line kernel is rebuilt from (L, θ).
5. **Deconvolution and OCR.** A Laplacian-regularised Wiener filter (constrained least squares) inverts the blur in each colour channel. The edges are tapered first to limit ringing from the FFT's wrap-around. Regularisation grows with blur length, because longer blurs destroy more frequencies. Apple Vision OCR then reads the plate from both the input and the output.
6. **Plate-format check.** Each reading is checked against the Indian plate format and repaired when a look-alike character or a ringing ghost breaks it (details [below](#plate-format-check)). The app shows the reading that fits the format, preferring the more confident one.

## Results

All numbers come from [`scripts/benchmark.py`](scripts/benchmark.py). The raw per-image data is in [`results/benchmark.csv`](results/benchmark.csv) and [`results/noise.csv`](results/noise.csv).
**Test set:** 8 random Indian-format plate numbers × 10 blur lengths (5–50px) × 4 angles (0–30°) = 320 images, with 0.5% Gaussian noise. Plates are 640×240 renders.

### Plate reading

![Exact plate reads and character accuracy vs blur length](docs/ocr_accuracy.png)

| Blur length | Exact plate read | Characters correct | PSNR (dB) | SSIM | Estimation error (length / angle) | Confidently wrong* |
|---|---|---|---|---|---|---|
| 5px | 100% → **100%** | 100% → 100% | 27.3 → 30.9 | 0.96 → 0.98 | 0.36px / 3.2° | 0/32 |
| 10px | 100% → **100%** | 100% → 100% | 22.4 → 28.6 | 0.90 → 0.93 | 0.06px / 0.6° | 0/32 |
| 15px | 100% → **100%** | 100% → 100% | 20.1 → 26.3 | 0.85 → 0.91 | 0.04px / 0.2° | 0/32 |
| 20px | 59% → **100%** | 90% → 100% | 18.5 → 23.8 | 0.82 → 0.81 | 0.12px / 0.1° | 0/32 |
| 25px | 16% → **100%** | 39% → 100% | 17.3 → 21.6 | 0.79 → 0.73 | 0.24px / 0.1° | 0/32 |
| 30px | 6% → **100%** | 39% → 100% | 16.5 → 21.1 | 0.77 → 0.73 | 0.12px / 0.0° | 0/32 |
| 35px | 0% → **100%** | 26% → 100% | 15.9 → 20.3 | 0.75 → 0.70 | 0.10px / 0.0° | 0/32 |
| 40px | 0% → **97%** | 10% → 99% | 15.5 → 18.3 | 0.74 → 0.64 | 0.12px / 0.1° | 1/32 |
| 45px | 0% → **84%** | 3% → 98% | 15.3 → 18.0 | 0.74 → 0.63 | 0.16px / 0.0° | 5/32 |
| 50px | 0% → **97%** | 0% → 100% | 15.0 → 17.8 | 0.73 → 0.62 | 0.17px / 0.0° | 1/32 |
| **All** | **38% → 98%** | **51% → 99.7%** | | | **max 0.6px** | **7/320** |

The table shows raw OCR, before the plate-format check. \* "Confidently wrong" means OCR returned a wrong plate with ≥ 90% confidence. This is the dangerous case, because nothing about the output warns you. All 7 wrong reads were confident ones, and the format check repairs all 7 (next section).

**By angle** (all lengths combined), exact reads after deblurring: 0° 95%, 10° 100%, 20° 96%, 30° 100%. The angle has little effect.

### Plate-format check

Indian plates follow `SS DD LLL NNNN`: a state code from a fixed list (MH, DL, KA, …), a 1–2 digit district number, a 0–3 letter series, and 4 digits. [`deblur/plate_format.py`](deblur/plate_format.py) looks for the cheapest way to make a reading fit that format, using only two kinds of repair:
- **Look-alike swaps** between visually similar characters, by position: a `3` in a letter slot becomes `J`, an `O` in a state code becomes `D`, a `C` becomes `G`.
- **Trimming ghost characters** (up to 2) from either end of the reading.

Each repair has a cost. A reading that already fits is never changed, and a reading that can't be made to fit cheaply is flagged as invalid rather than guessed.

| Test set | Blurred | Deblurred (raw OCR) | **+ format check** | Correct reads broken by the check |
|---|---|---|---|---|
| Main set (320 images) | 38% | 97.8% | **100%** (7/7 repaired) | 0 |
| **Held-out set** (320 images, new plate numbers) | 42% | 98.4% | **99.7%** (4/5 repaired) | 0 |

The repair rules were designed after looking at the main set's 7 failures, so the main-set 100% is in-sample. The **held-out set is the fair number.** It uses 8 new plate numbers (`--seed 2026`), and the rules weren't tuned on it.

**The one held-out failure** shows the risk of repairing readings. OCR read `UP44CU8815` as `OP44CU8815`. The check "repaired" it to `OR44CU8815`, because `OR` (Odisha's old code) is also a valid state code and `P`/`R` look alike. The result is still a confident wrong answer. I left this case unfixed on purpose: tuning the rules to it would make the held-out set no longer held-out.

### Blur estimation

![Estimated vs true blur length, and mean angle error](docs/estimation.png)

The cepstrum estimator is very accurate on this data. Length error is never more than 0.6px, and angle error is under 1° for blurs of 10px or longer. Very short blurs (5px) have a 3° average angle error, but at that length the angle barely matters.

### Image quality

![PSNR and SSIM vs blur length](docs/image_quality.png)

PSNR improves at every blur length (+2.7 to +6.2 dB). **SSIM gets worse after deblurring for blurs of 20px or longer**, even though the plates become readable. That's because SSIM is computed over the whole image, and the deconvolution leaves ripple patterns ("ringing") in the flat background around the plate. Pixel-level image-quality scores and "can you read it" measure different things. For this task, OCR accuracy is the measure that matters.

### Noise robustness

![Plate read rate vs sensor noise at 25px blur](docs/noise.png)

| Noise (std. dev.) | Exact read after deblur | Blur estimation error |
|---|---|---|
| 0% | 100% | 0.21px / 0.1° |
| 0.5% | 100% | 0.26px / 0.1° |
| 1% | 100% | 0.25px / 0.1° |
| 2% | 75% | 5.1px / 8.4° |
| 4% | 0% | 19.8px / 43.5° |

*(25px blur, 16 images per row; no blurred input was read correctly at any noise level.)*

Noise is the main weakness, and it **breaks the estimator before it breaks the deconvolution**. Above ~1% noise, the cepstrum peak sinks into the noise, the (L, θ) estimate becomes wrong, and deblurring with the wrong kernel can't recover the plate. Low-light photos are therefore the hard case. In the web app you can set the length and angle by hand when auto-detection fails.

### Smoothing trade-off

![Too little, auto and too much smoothing on a 35px blur](docs/smoothing.png)

The regularisation strength trades noise and ringing (too little) against softness (too much). Too much smoothing leaves the trailing edge of the blur in place, and raw OCR reads it as extra characters (`5180` → `518011`). The format check trims those, but it's better not to create them. The automatic setting scales with blur length. The app also has a slider for it.

### Failure cases

![All 7 raw-OCR failures on the main set, and the plate-format check repairing each one](docs/failures.png)

All 7 raw-OCR failures happen at 40–50px blur (4 at 0°, 3 at 20°) and follow two patterns, both handled by the format check:
- **Ghost characters.** Ringing at the right end of the plate looks like extra glyphs: `DL81XV1013` → `DL81XV101311`, `MH72EK6867` → `MH72EK6867L`.
- **Look-alike glyphs.** Residual blur swaps similar shapes, mostly in the first two letters: `GJ` → `G3`, `CJ` or `CU`, and `DL` → `OL`.

## Website (runs in your browser)

**Live demo: https://vanjaritejas.github.io/motion-deblur-plates/**

[`docs/`](docs/) is a static website with the same pipeline ported to JavaScript, so it can be hosted for free on GitHub Pages. Photos are processed on the visitor's device and never uploaded.
- [`docs/js/deblur.js`](docs/js/deblur.js): cepstrum blur estimation and Wiener deconvolution. It runs in a Web Worker, so the page doesn't freeze.
- [`docs/js/plate_format.js`](docs/js/plate_format.js): the plate-format check
- OCR uses [Tesseract.js](https://github.com/naptha/tesseract.js), loaded from a CDN (about 5 MB, the first time only)
- The page has a before/after comparison slider, drag-to-crop around the plate, and live length/angle/smoothing sliders

The JS port gives the same blur estimates as Python (within 0.1px and 0.2°). It adds a small flat regularisation term, because its power-of-two FFT grid otherwise lets ringing through on long diagonal blurs. Browser OCR (Tesseract) is weaker than Apple Vision. On 64 held-out images run through the website itself:

| Blur | Read before deblur | Read after deblur |
|---|---|---|
| 20px | 13% | **100%** |
| 30px | 0% | **94%** |
| 40px | 0% | 38% |
| 50px | 0% | 44% |
| **All** | **3%** | **69%** |

Deblurring is identical. The drop at 40–50px is Tesseract struggling with leftover ringing, which Apple Vision handles better. The site marks readings under 50% confidence as low confidence.

To run it locally:
```bash
python -m http.server 8080 --directory docs   # then open http://localhost:8080
```

## Local web app (Python)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python app.py            # http://127.0.0.1:5050
```

- Drag and drop, click to choose, or paste an image. There are sample plates built in.
- See the blurred input and the deblurred result side by side, with the plate boxed on each.
- Plate readings for both images, with confidence scores and the result of the format check (for example "fixed to plate format (OCR read G355BV2028)"). The better reading is highlighted. Try the `L45_A0` sample to see a repair.
- Length, angle and smoothing sliders to override auto-detection; results update live.
- Download the clean result (without the boxes).

## Reproduce the results

```bash
.venv/bin/pip install matplotlib
.venv/bin/python make_samples.py          # sample images for the app
.venv/bin/python evaluate.py              # quick estimation + PSNR check (seconds)
.venv/bin/pip install pytest && .venv/bin/python -m pytest -q tests   # plate-format tests
.venv/bin/python scripts/benchmark.py     # main benchmark -> results/benchmark.csv, noise.csv (~3 min)
.venv/bin/python scripts/benchmark.py --seed 2026   # held-out plates -> results/benchmark_seed2026.csv
.venv/bin/python scripts/make_figures.py  # all figures -> docs/*.png
```

## Project layout

```
deblur/core.py           blur estimation (cepstrum), PSF, Wiener/CLS deconvolution
deblur/ocr.py            Apple Vision OCR, plate selection, look-alike letter mapping, metrics
deblur/plate_format.py   Indian plate-format check and repair
tests/                   unit tests for the format check
app.py, templates/       Flask web app (Python, Apple Vision OCR)
docs/index.html, docs/js/   static website (JavaScript port, Tesseract.js OCR)
scripts/benchmark.py     full benchmark -> results/*.csv
scripts/make_figures.py  README figures -> docs/*.png
evaluate.py              quick sanity check
make_samples.py          synthetic plate generator
```

## Limitations

- **Synthetic test data only.** The test blur matches the model the deblurring assumes, so these numbers are a best case. Real photos add JPEG compression, rolling shutter, gamma, defocus, and backgrounds that didn't move.
- It assumes **one straight, uniform blur** over the whole image. With real photos, crop to the plate before deblurring.
- Noise above ~1% breaks automatic blur estimation (see above).
- The OCR uses Apple Vision, so it is **macOS only**. Deblurring itself works on any OS.
- The format check assumes **Indian plates**, and can turn a wrong reading into a different valid-looking wrong reading (see the held-out failure above).

## Next steps

- Use OCR's alternative candidates (Vision returns several per line) to break ties like `OR` vs `UP`, instead of relying on the format alone
- Plate formats for other countries (the format check is India-only)
- Test on real blurred photos (e.g. the blur subset of the CCPD dataset)
- Plate detector (YOLO) to crop automatically before deblurring
- Estimation that holds up under noise (denoise first, or average the cepstrum over several crops)
- Compare against a deep model (NAFNet / Restormer) fine-tuned on synthetically blurred plates
- Cross-platform OCR fallback (PaddleOCR / fast-plate-ocr)

## Responsible use

Plate recognition is privacy-sensitive. This project uses only synthetic plates. Deblurred output is a *reconstruction*, and the failure cases above show OCR can be confidently wrong, so don't treat results as evidence.
