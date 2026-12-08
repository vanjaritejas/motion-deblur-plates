"""Check blur estimation accuracy and PSNR gain on synthetic blurs."""
import cv2, numpy as np
from deblur.core import apply_blur, deblur, psnr
from make_samples import make_plate

sharp = make_plate()
print(f"{'true L':>6} {'true A':>6} | {'est L':>6} {'est A':>6} | {'PSNR blur':>9} {'PSNR out':>9}")
for L in [10, 15, 25, 35, 50]:
    for a in [0, 10, 30, 90]:
        b = apply_blur(sharp, L, a, noise=0.005, seed=L + a)
        out, est = deblur(b)
        print(f"{L:6} {a:6} | {est.length:6.1f} {est.angle:6.0f} | {psnr(sharp,b):9.2f} {psnr(sharp,out):9.2f}")
