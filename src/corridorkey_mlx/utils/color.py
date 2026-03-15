"""sRGB ↔ linear color space conversions.

Uses the official piecewise sRGB transfer function.
LUT-accelerated for numpy arrays (avoids np.power per-pixel).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# LUT resolution — 65536 entries covers 16-bit precision
LUT_SIZE = 65536


@lru_cache(maxsize=1)
def _linear_to_srgb_lut() -> np.ndarray:
    """Build LUT for linear → sRGB conversion."""
    x = np.linspace(0.0, 1.0, LUT_SIZE, dtype=np.float32)
    out = np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(x, 1.0 / 2.4) - 0.055,
    )
    return out.astype(np.float32)


@lru_cache(maxsize=1)
def _srgb_to_linear_lut() -> np.ndarray:
    """Build LUT for sRGB → linear conversion."""
    x = np.linspace(0.0, 1.0, LUT_SIZE, dtype=np.float32)
    out = np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4),
    )
    return out.astype(np.float32)


def _apply_lut(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a [0,1]→[0,1] LUT to a float32 array."""
    indices = np.clip(x * (LUT_SIZE - 1), 0, LUT_SIZE - 1).astype(np.int32)
    return lut[indices]


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Convert linear light to sRGB using official piecewise transfer function.

    Args:
        x: float32 array in [0, 1], linear light.

    Returns:
        float32 array in [0, 1], sRGB.
    """
    return _apply_lut(np.clip(x, 0.0, 1.0), _linear_to_srgb_lut())


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Convert sRGB to linear light using official piecewise transfer function.

    Args:
        x: float32 array in [0, 1], sRGB.

    Returns:
        float32 array in [0, 1], linear light.
    """
    return _apply_lut(np.clip(x, 0.0, 1.0), _srgb_to_linear_lut())
