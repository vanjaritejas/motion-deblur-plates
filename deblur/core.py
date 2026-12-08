"""Motion-blur removal for images such as number plates of fast-moving cars.

Model: blurred = sharp (*) PSF + noise, where PSF is a straight line of
`length` pixels at `angle` degrees (camera exposure while the car moves).

Pipeline:
  1. estimate_motion()  - blind estimate of (length, angle) from the spectrum
  2. deconvolve()       - regularised (Wiener / CLS) inverse filter per channel
  3. deblur()           - glue: estimate -> deconvolve -> light clean-up
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------
# PSF
# --------------------------------------------------------------------------
def motion_psf(length: float, angle: float, size: int | None = None) -> np.ndarray:
    """Linear motion-blur kernel, normalised to sum 1 (anti-aliased line)."""
    length = max(1.0, float(length))
    size = size or int(np.ceil(length)) | 1  # odd
    size = max(size, 3)
    k = np.zeros((size, size), np.float32)
    c = (size - 1) / 2.0
    theta = np.deg2rad(angle)
    dx, dy = np.cos(theta), -np.sin(theta)  # image y axis points down
    # sample the segment densely and splat bilinearly
    n = int(length * 8) + 1
    for t in np.linspace(-(length - 1) / 2.0, (length - 1) / 2.0, n):
        x, y = c + t * dx, c + t * dy
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for xx, yy, w in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                          (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < size and 0 <= yy < size:
                k[yy, xx] += w
    return k / k.sum()


def apply_blur(img: np.ndarray, length: float, angle: float, noise: float = 0.0,
               seed: int = 0) -> np.ndarray:
    """Synthesise motion blur (used for tests / demo samples)."""
    f = img.astype(np.float32) / 255.0
    out = cv2.filter2D(f, -1, motion_psf(length, angle), borderType=cv2.BORDER_REFLECT)
    if noise > 0:
        out += np.random.default_rng(seed).normal(0, noise, out.shape).astype(np.float32)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Blind blur estimation
# --------------------------------------------------------------------------
def _gray_f(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return g.astype(np.float32) / 255.0


def _cepstrum(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.fft2((g - g.mean()) * win)
    return np.fft.fftshift(np.real(np.fft.ifft2(np.log(np.abs(F) + 1e-3))))


@dataclass
class BlurEstimate:
    length: float
    angle: float


def estimate_motion(img: np.ndarray, max_len: int = 90) -> BlurEstimate:
    """Blind estimate of linear motion blur via the 2-D cepstrum.

    A line PSF of length L multiplies the spectrum by a sinc whose zeros are
    evenly spaced; in the cepstrum (IFFT of log|FFT|) that periodicity shows up
    as a strong negative peak at offset L along the motion direction. Finding
    that peak gives both length and angle at once."""
    g = _gray_f(img)
    # keep FFTs fast and spectra stable on big photos
    scale = 1.0
    if max(g.shape) > 1024:
        scale = 1024 / max(g.shape)
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    c = _cepstrum(g).astype(np.float32)
    h, w = c.shape
    cy, cx = h // 2, w // 2
    c = c - cv2.GaussianBlur(c, (0, 0), 3)  # remove image-content trend
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - cy, xx - cx)
    lim = min(max_len * scale, min(h, w) / 2 - 2)
    c[(r < 3) | (r > lim) | (yy < cy) | ((yy == cy) & (xx < cx))] = 0  # half plane
    y, x = divmod(int(np.argmin(c)), w)
    # sub-pixel refinement: centroid of the dip in a 5x5 neighbourhood
    full = _cepstrum(g).astype(np.float32)
    full = full - cv2.GaussianBlur(full, (0, 0), 3)
    patch = -full[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
    patch = np.clip(patch - np.median(patch), 0, None)
    if patch.sum() > 0:
        py, px = np.mgrid[:patch.shape[0], :patch.shape[1]]
        y = max(y - 2, 0) + (py * patch).sum() / patch.sum()
        x = max(x - 2, 0) + (px * patch).sum() / patch.sum()
    dx, dy = x - cx, y - cy
    length = (np.hypot(dx, dy) + 1) / scale
    angle = float(np.degrees(np.arctan2(-dy, dx)) % 180)
    if angle >= 179.5:  # 180 deg is the same line as 0 deg
        angle -= 180.0
    return BlurEstimate(length=round(float(length), 1), angle=round(angle, 1))


# --------------------------------------------------------------------------
# Non-blind deconvolution
# --------------------------------------------------------------------------
def _psf2otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    pad = np.zeros(shape, np.float32)
    kh, kw = psf.shape
    pad[:kh, :kw] = psf
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


def _edgetaper(f: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Blend borders with a blurred copy to suppress ringing from the
    periodic-boundary assumption of the FFT."""
    h, w = f.shape
    blurred = np.real(np.fft.ifft2(np.fft.fft2(f) * _psf2otf(psf, f.shape))).astype(np.float32)
    m = max(psf.shape)
    wy = np.minimum(1, np.minimum(np.arange(h), np.arange(h)[::-1]) / m)
    wx = np.minimum(1, np.minimum(np.arange(w), np.arange(w)[::-1]) / m)
    alpha = np.outer(wy, wx).astype(np.float32)
    return alpha * f + (1 - alpha) * blurred


def deconvolve(img: np.ndarray, length: float, angle: float,
               strength: float = 0.01) -> np.ndarray:
    """Constrained-least-squares (Laplacian-regularised Wiener) deconvolution.
    `strength` = regularisation; higher -> smoother, fewer artefacts."""
    psf = motion_psf(length, angle)
    pad = max(psf.shape) * 2
    src = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    f = src.astype(np.float32) / 255.0
    chans = cv2.split(f) if f.ndim == 3 else [f]
    H = _psf2otf(psf, chans[0].shape)
    lap = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)
    L = _psf2otf(lap, chans[0].shape)
    denom = np.abs(H) ** 2 + strength * np.abs(L) ** 2
    G = np.conj(H) / denom
    out = []
    for c in chans:
        c = _edgetaper(c, psf)
        out.append(np.real(np.fft.ifft2(np.fft.fft2(c) * G)))
    res = cv2.merge(out) if len(out) > 1 else out[0]
    res = res[pad:-pad, pad:-pad]
    return np.clip(res * 255, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# High-level entry point
# --------------------------------------------------------------------------
def auto_strength(length: float) -> float:
    """Longer blurs destroy more frequencies -> need more regularisation."""
    return float(np.clip(0.004 * (length / 10.0) ** 2, 0.003, 0.3))


def deblur(img: np.ndarray, length: float | None = None, angle: float | None = None,
           strength: float | None = None, denoise: bool = True) -> tuple[np.ndarray, BlurEstimate]:
    est = estimate_motion(img)
    est = BlurEstimate(length if length is not None else est.length,
                       angle if angle is not None else est.angle)
    if est.length < 1.5:
        return img.copy(), est
    if strength is None:
        strength = auto_strength(est.length)
    out = deconvolve(img, est.length, est.angle, strength)
    if denoise:
        out = cv2.bilateralFilter(out, 5, 25, 5)
    return out, est


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
