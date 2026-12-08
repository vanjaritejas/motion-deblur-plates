"""Create a synthetic sharp number-plate image and blurred versions of it."""
import cv2, numpy as np
from deblur.core import apply_blur

def make_plate(text="MH 12 AB 1234", w=640, h=240):
    rng = np.random.default_rng(1)
    img = (rng.normal(90, 25, (h, w, 3))).clip(0, 255).astype(np.uint8)  # car body
    img = cv2.GaussianBlur(img, (0, 0), 3)
    cv2.rectangle(img, (40, 60), (600, 180), (245, 245, 245), -1)
    cv2.rectangle(img, (40, 60), (600, 180), (20, 20, 20), 4)
    cv2.putText(img, text, (62, 145), cv2.FONT_HERSHEY_DUPLEX, 2.0, (15, 15, 15), 5, cv2.LINE_AA)
    cv2.putText(img, "IND", (48, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 40, 20), 1, cv2.LINE_AA)
    return img

if __name__ == "__main__":
    sharp = make_plate()
    cv2.imwrite("samples/plate_sharp.png", sharp)
    for L, a in [(15, 0), (25, 0), (20, 10), (35, 0)]:
        cv2.imwrite(f"samples/plate_blur_L{L}_A{a}.png", apply_blur(sharp, L, a, noise=0.005))
    # a hard case where raw OCR misreads J as 3 and the plate-format check repairs it
    cv2.imwrite("samples/plate_blur_L45_A0.png",
                apply_blur(make_plate("GJ 55 BV 2028"), 45, 0, noise=0.005, seed=4450))
    print("wrote samples/")
