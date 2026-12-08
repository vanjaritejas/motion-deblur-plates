# Motion Deblur for Number Plates

When a car drives past a camera fast, its number plate smears into an unreadable streak. This project **estimates the motion blur from the image alone, reverses it, and reads the plate with OCR**. It includes a web app where you upload a blurred photo and get back the sharpened image and the plate text.

![Before and after: blurred plates that OCR cannot read become readable after deblurring](docs/hero.png)

**Headline result (320 synthetic test images):** exact plate reads go from **38% → 98%**, and characters read correctly from **51% → 99.7%**. At 35px of blur and longer, no blurred plate was read correctly. After deblurring, 84–100% were.

No neural network and no training: the whole pipeline is classical signal processing (NumPy + OpenCV), and takes ~76 ms per 640×240 image on an Apple M5.

---

## How it works

![Pipeline: blurred input, spectrum, cepstrum peak, estimated kernel, deconvolved result](docs/how_it_works.png)

1. **Blurred input.** A moving car smears every point into a short straight line: the image is the sharp image convolved with a *line kernel* of some length L and angle θ.
2. **Spectrum.** In the frequency domain, that line kernel becomes a sinc function. Its zeros show up as evenly spaced dark stripes, perpendicular to the motion.
3. **Cepstrum.** Taking the inverse FFT of the log spectrum turns those regular stripes into a single dark peak. The **peak's distance from the centre is the blur length, and its direction is the blur angle**. One peak search, refined to sub-pixel accuracy, gives both. This is *blind* estimation: no information about the camera or the car is needed.
4. **Estimated kernel.** The line kernel is rebuilt from (L, θ).
5. **Deconvolution and OCR.** A Laplacian-regularised Wiener filter (constrained least squares) inverts the blur in each colour channel. The edges are tapered first to limit ringing from the FFT's wrap-around. Regularisation grows with blur length, because longer blurs destroy more frequencies. Apple Vision OCR then reads the plate from both the input and the output, and the app shows the more confident reading.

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

\* OCR returned a wrong plate with ≥ 90% confidence. This is the dangerous case, because nothing about the output warns you. All 7 wrong reads in the test set were confident ones.

**By angle** (all lengths combined), exact reads after deblurring: 0° 95%, 10° 100%, 20° 96%, 30° 100%. The angle has little effect.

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

The regularisation strength trades noise and ringing (too little) against softness (too much). Too much smoothing leaves the trailing edge of the blur in place, and OCR reads it as extra characters (`5180` → `518011`). The automatic setting scales with blur length. The app also has a slider for it.

### Failure cases

![The four most confident wrong readings](docs/failures.png)

All 7 failures happen at 40–50px blur (4 at 0°, 3 at 20°) and follow two patterns:
- **Ghost characters.** Ringing at the right end of the plate looks like extra glyphs: `DL81XV1013` → `DL81XV101311`, `MH72EK6867` → `MH72EK6867L`.
- **Look-alike glyphs.** Residual blur swaps similar shapes, mostly in the first two letters: `GJ` → `G3`, `CJ` or `CU`, and `DL` → `OL`.

Checking readings against the known plate format (for India: 2 letters, 2 digits, 1–3 letters, 4 digits) would catch both patterns. That check isn't built yet.

## Web app

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python app.py            # http://127.0.0.1:5050
```

- Drag and drop, click to choose, or paste an image. There are sample plates built in.
- See the blurred input and the deblurred result side by side, with the plate boxed on each.
- Plate readings for both images, with confidence scores; the better one is highlighted.
- Length, angle and smoothing sliders to override auto-detection; results update live.
- Download the clean result (without the boxes).

## Reproduce the results

```bash
.venv/bin/pip install matplotlib
.venv/bin/python make_samples.py          # sample images for the app
.venv/bin/python evaluate.py              # quick estimation + PSNR check (seconds)
.venv/bin/python scripts/benchmark.py     # full benchmark -> results/*.csv (~3 min)
.venv/bin/python scripts/make_figures.py  # all figures -> docs/*.png
```

## Project layout

```
deblur/core.py           blur estimation (cepstrum), PSF, Wiener/CLS deconvolution
deblur/ocr.py            Apple Vision OCR, plate selection, look-alike letter mapping, metrics
app.py, templates/       Flask web app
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

## Next steps

- Check plate readings against the plate-number format, to catch ghost and look-alike characters
- Test on real blurred photos (e.g. the blur subset of the CCPD dataset)
- Plate detector (YOLO) to crop automatically before deblurring
- Estimation that holds up under noise (denoise first, or average the cepstrum over several crops)
- Compare against a deep model (NAFNet / Restormer) fine-tuned on synthetically blurred plates
- Cross-platform OCR fallback (PaddleOCR / fast-plate-ocr)

## Responsible use

Plate recognition is privacy-sensitive. This project uses only synthetic plates. Deblurred output is a *reconstruction*, and the failure cases above show OCR can be confidently wrong, so don't treat results as evidence.
