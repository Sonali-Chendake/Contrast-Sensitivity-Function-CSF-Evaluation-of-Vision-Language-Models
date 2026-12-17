"""Bandpass-filtered noise stimulus generator from exploratory experiments.

Implements the FFT radial bandpass filtering approach used in
`Noisy Images .ipynb` and `Model_Test_QWen.ipynb` for generating frequency-band
noise distractors and bandpass-filtered noise stimuli.
"""

import numpy as np


def generate_bandpass_noise(
    size: int = 256,
    freq: float = 8.0,
    bandwidth: float = 2.0,
    contrast: float = 0.5,
    mean_luminance: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Generate a 2D bandpass-filtered Gaussian noise image in [0, 1]."""
    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.standard_normal((size, size))

    f_transform = np.fft.fft2(noise)
    f_shift = np.fft.fftshift(f_transform)

    crow, ccol = size // 2, size // 2
    y, x = np.ogrid[:size, :size]
    distance = np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)

    mask = np.logical_and(
        distance >= (freq - bandwidth),
        distance <= (freq + bandwidth),
    ).astype(float)

    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(f_shift * mask)))
    f_min = filtered.min()
    f_max = filtered.max()
    filtered = (filtered - f_min) / (f_max - f_min + 1e-8)

    modulated = mean_luminance + contrast * (filtered - 0.5)
    return np.clip(modulated, 0.0, 1.0)
