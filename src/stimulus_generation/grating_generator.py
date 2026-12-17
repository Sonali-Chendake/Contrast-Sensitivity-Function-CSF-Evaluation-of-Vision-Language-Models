"""Controlled sinusoidal grating stimulus generator for CSF evaluation.

Implements the exact 256x256 grayscale sinusoidal grating and uniform mid-gray
distractor generation used in the n-AFC + QUEST evaluation notebooks across four
orientations: vertical (0 deg), horizontal (90 deg), 45 deg diagonal, and 135 deg diagonal.
"""

from typing import Literal
import numpy as np
from PIL import Image

Orientation = Literal["vertical", "horizontal", "diagonal_45", "diagonal_135"]


def generate_plain(size: int = 256, mean_luminance: float = 0.5) -> np.ndarray:
    """Generate a uniform gray distractor image at mean luminance (default 0.5)."""
    return np.ones((size, size), dtype=np.float64) * mean_luminance


def cpp_to_cpi(cpp: float, size: int = 256) -> float:
    """Convert spatial frequency from cycles per pixel (CPP) to cycles per image (CPI)."""
    return cpp * size


def cpi_to_cpp(cpi: float, size: int = 256) -> float:
    """Convert spatial frequency from cycles per image (CPI) to cycles per pixel (CPP)."""
    return cpi / size


def compute_michelson_contrast(image: np.ndarray) -> float:
    """Compute Michelson contrast (I_max - I_min) / (I_max + I_min)."""
    i_max = float(np.max(image))
    i_min = float(np.min(image))
    denom = i_max + i_min
    if denom == 0.0:
        return 0.0
    return (i_max - i_min) / denom


def generate_grating(
    size: int = 256,
    cpp: float = 0.032,
    contrast: float = 0.5,
    orientation: Orientation = "vertical",
    mean_luminance: float = 0.5,
) -> np.ndarray:
    """Generate a normalized [0, 1] sinusoidal grating image.

    Parameters
    ----------
    size:
        Image width and height in pixels (default: 256).
    cpp:
        Spatial frequency in cycles per pixel (e.g., 0.004 to 0.256).
    contrast:
        Target contrast modulation in [0, 1].
    orientation:
        One of 'vertical', 'horizontal', 'diagonal_45', 'diagonal_135'.
    mean_luminance:
        Mean background luminance in [0, 1] (default: 0.5).

    Returns
    -------
    np.ndarray
        2D float64 array of shape (size, size) with pixel intensities in [0, 1].
    """
    if orientation == "vertical":
        x = np.arange(size)
        sine_wave = np.sin(2.0 * np.pi * cpp * x)
        grating = np.tile(sine_wave[np.newaxis, :], (size, 1))
    elif orientation == "horizontal":
        y = np.arange(size)
        sine_wave = np.sin(2.0 * np.pi * cpp * y)
        grating = np.tile(sine_wave[:, np.newaxis], (1, size))
    elif orientation == "diagonal_45":
        x = np.arange(size)
        y = np.arange(size)
        grid_x, grid_y = np.meshgrid(x, y)
        grating = np.sin(2.0 * np.pi * cpp * (grid_x + grid_y))
    elif orientation == "diagonal_135":
        x = np.arange(size)
        y = np.arange(size)
        grid_x, grid_y = np.meshgrid(x, y)
        grating = np.sin(2.0 * np.pi * cpp * (grid_x - grid_y))
    else:
        raise ValueError(
            f"Unsupported orientation '{orientation}'. "
            "Choose from 'vertical', 'horizontal', 'diagonal_45', 'diagonal_135'."
        )

    g_min = grating.min()
    g_max = grating.max()
    if g_max - g_min > 0:
        grating = (grating - g_min) / (g_max - g_min)
    else:
        grating = np.full_like(grating, 0.5)

    modulated = mean_luminance + contrast * (grating - 0.5)
    return np.clip(modulated, 0.0, 1.0)


def array_to_pil_rgb(image: np.ndarray) -> Image.Image:
    """Convert a float [0, 1] 2D image array to 8-bit RGB PIL Image for VLM input."""
    uint8_img = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(uint8_img).convert("RGB")
