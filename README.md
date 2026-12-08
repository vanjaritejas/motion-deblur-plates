# Motion Deblur for Number Plates

Upload a photo blurred by a fast-moving car → get a sharpened image back.

## How it works
1. **Blind blur estimation (2-D cepstrum).** Linear motion blur multiplies the image spectrum by a sinc whose zeros are evenly spaced. In the cepstrum (`IFFT(log|FFT|)`) that shows up as a sharp negative peak at offset = blur length along the motion direction, so one peak search gives both **length** and **angle** (sub-pixel refined).
2. **Deconvolution.** Laplacian-regularised Wiener (constrained least squares) per colour channel, with edge tapering to reduce border ringing. Regularisation scales with blur length (`auto_strength`).
3. **Clean-up.** Light bilateral filter.
4. **Plate OCR.** Apple Vision text recognition (on-device, no model download) reads the input and the deblurred image; the app shows both readings, boxes the plate, and marks the more confident one. Cyrillic/Greek look-alike letters are mapped to Latin.

Sliders in the UI let you override length / angle / smoothing when auto-detect is off.

## Run
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python make_samples.py   # synthetic test plates
.venv/bin/python evaluate.py       # estimation accuracy + PSNR table
.venv/bin/python evaluate_ocr.py   # plate-read accuracy, blurred vs deblurred (~1 min)
.venv/bin/python app.py            # http://127.0.0.1:5050
```

## Results (synthetic plate, 0.5% noise)
| Blur | Est. error | PSNR blurred → deblurred |
|---|---|---|
| 10 px, 0° | 0 px, 0° | 23.3 → 29.8 dB |
| 25 px, 10° | 0.3 px, 0° | 17.7 → 21.7 dB |
| 35 px, 0° | 0.1 px, 0° | 16.9 → 22.8 dB |
| 50 px, 90° | 0 px, 0° | 14.1 → 14.4 dB |

## OCR results (8 random plates x 3 angles per blur length, 0.5% noise)
| Blur | Exact plate read: blurred → deblurred | Character accuracy | Confident-wrong after deblur |
|---|---|---|---|
| 10 px | 100% → 100% | 100% → 100% | 0/24 |
| 20 px | 50% → 100% | 86% → 100% | 0/24 |
| 30 px | 0% → 100% | 20% → 100% | 0/24 |
| 40 px | 0% → 96% | 4% → 99% | 1/24 |
| 50 px | 0% → 92% | 0% → 99% | 2/24 |
| **All** | **30% → 98%** | **42% → 100%** | **3/120** |

"Confident-wrong" = OCR returned a wrong plate with ≥ 90% confidence, the dangerous case if readings were ever trusted blindly.
These are best-case numbers: the synthetic blur matches the deblur model exactly.

## Limitations
- Assumes **one straight, uniform** blur over the image. Crop to the plate for best results when the background is static and only the car moved.
- Very long blurs (> ~40 px) on small crops leave ringing; information is genuinely lost.
- Real cameras add JPEG compression, rolling shutter, and non-linear gamma, which reduce quality vs. synthetic tests.

## Next steps
- Plate detector (YOLO) → auto-crop before deblurring
- Cross-platform OCR fallback (PaddleOCR / fast-plate-ocr); Vision OCR is macOS-only
- Test on real blurred photos (e.g. CCPD blur subset)
- Deep model (NAFNet / Restormer) fine-tuned on synthetically blurred plates, compared against this classical baseline
