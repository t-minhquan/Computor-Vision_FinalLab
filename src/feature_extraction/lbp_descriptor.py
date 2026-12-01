from functools import lru_cache

import cv2
import numpy as np

# Keep each uniform pattern separate: 58 patterns plus one non-uniform bin.
UNIFORM_LOOKUP = np.full(256, 58, dtype=np.uint8)
_bin = 0
for _code in range(256):
    _bits = [(_code >> p) & 1 for p in range(8)]
    if sum(_bits[p] != _bits[(p + 1) % 8] for p in range(8)) <= 2:
        UNIFORM_LOOKUP[_code] = _bin
        _bin += 1
FEATURE_SIZE = 64 * 59
FEATURE_VERSION = "gamma02-dog1-4-contrast01-10-lbp8r1-grid8-l1-v1"


@lru_cache(maxsize=2)
def uniform_lookup(points: int) -> np.ndarray:
    if points not in (8, 16):
        raise ValueError("Supported LBP point counts are 8 and 16.")
    if points == 8:
        return UNIFORM_LOOKUP
    codes = np.arange(1 << points, dtype=np.uint32)
    rotated = ((codes << 1) | (codes >> (points - 1))) & ((1 << points) - 1)
    changes = codes ^ rotated
    transitions = sum((changes >> bit) & 1 for bit in range(points))
    uniform = transitions <= 2
    lookup = np.full(len(codes), points * (points - 1) + 2, dtype=np.uint8)
    lookup[uniform] = np.arange(np.count_nonzero(uniform), dtype=np.uint8)
    return lookup


def uniform_lbp_map(image: np.ndarray, *, points: int = 8, radius: float = 1) -> np.ndarray:
    if image.shape != (128, 128) or not np.isfinite(image).all():
        raise ValueError("LBP expects a finite 128x128 grayscale image.")
    lookup = uniform_lookup(points)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("LBP radius must be finite and positive.")
    image = image.astype(np.float32)
    yy, xx = np.mgrid[:128, :128].astype(np.float32)
    codes = np.zeros(image.shape, dtype=np.uint16)
    for p in range(points):
        angle = 2 * np.pi * p / points
        neighbor = cv2.remap(
            image,
            xx + np.float32(radius * np.cos(angle)),
            yy - np.float32(radius * np.sin(angle)),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        codes |= (neighbor >= image).astype(np.uint16) << p
    return lookup[codes]


def extract_lbp(image: np.ndarray, *, points: int = 8, radius: float = 1) -> np.ndarray:
    mapped = uniform_lbp_map(image, points=points, radius=radius)
    bins = points * (points - 1) + 3
    histograms = [
        np.bincount(mapped[y : y + 16, x : x + 16].ravel(), minlength=bins)
        for y in range(0, 128, 16)
        for x in range(0, 128, 16)
    ]
    features = np.concatenate(histograms).astype(np.float32)
    return features / max(float(features.sum()), 1.0)
