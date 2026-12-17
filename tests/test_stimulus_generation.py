"""Unit tests for sinusoidal grating and bandpass noise stimulus generation."""

import unittest
import numpy as np

from src.stimulus_generation.bandpass_noise_generator import generate_bandpass_noise
from src.stimulus_generation.grating_generator import (
    compute_michelson_contrast,
    cpi_to_cpp,
    cpp_to_cpi,
    generate_grating,
    generate_plain,
)


class TestStimulusGeneration(unittest.TestCase):
    def test_generate_plain_uniform_gray(self):
        plain = generate_plain(size=256, mean_luminance=0.5)
        self.assertEqual(plain.shape, (256, 256))
        self.assertTrue(np.allclose(plain, 0.5))

    def test_generate_grating_bounds_and_contrast(self):
        contrast = 0.4
        for orientation in ["vertical", "horizontal", "diagonal_45", "diagonal_135"]:
            img = generate_grating(size=256, cpp=0.032, contrast=contrast, orientation=orientation)
            self.assertEqual(img.shape, (256, 256))
            self.assertGreaterEqual(img.min(), 0.0)
            self.assertLessEqual(img.max(), 1.0)
            measured = compute_michelson_contrast(img)
            self.assertTrue(np.isclose(measured, contrast, atol=1e-2), msg=orientation)

    def test_frequency_conversions(self):
        self.assertTrue(np.isclose(cpp_to_cpi(0.03125, 256), 8.0))
        self.assertTrue(np.isclose(cpi_to_cpp(8.0, 256), 0.03125))

    def test_bandpass_noise_shape_and_bounds(self):
        rng = np.random.default_rng(42)
        img = generate_bandpass_noise(size=256, freq=8.0, bandwidth=2.0, contrast=0.5, rng=rng)
        self.assertEqual(img.shape, (256, 256))
        self.assertGreaterEqual(img.min(), 0.0)
        self.assertLessEqual(img.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
