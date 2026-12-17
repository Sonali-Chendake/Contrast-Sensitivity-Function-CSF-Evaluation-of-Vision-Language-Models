# Stimulus Generation

Implemented in [grating_generator.py](../src/stimulus_generation/grating_generator.py) and [bandpass_noise_generator.py](../src/stimulus_generation/bandpass_noise_generator.py) (corresponding notebooks in [notebooks/stimulus_generation/](../notebooks/stimulus_generation/)).

## Sinusoidal Grating Formulation

For a `256 × 256` grid with coordinates $x, y \in \{0, 1, \dots, 255\}$ and spatial frequency $f$ in cycles per pixel (CPP), the unnormalized sinusoidal wave for each orientation is:

- **Vertical (`0°`):** $\sin(2\pi f x)$
- **Horizontal (`90°`):** $\sin(2\pi f y)$
- **45° Diagonal:** $\sin(2\pi f (x + y))$
- **135° Diagonal:** $\sin(2\pi f (x - y))$

*(Equivalent to the generalized projection $x \cos\theta + y \sin\theta$ up to a $\sqrt{2}$ coordinate scaling on the unnormalized diagonal coordinate sum/difference; note that in the `45°` and `135°` evaluation notebooks, `cpp` is applied directly to `(X + Y)` and `(X - Y)`.)*

### Normalization & Contrast Modulation
In the n-AFC evaluation notebooks, the raw sine wave is min-max normalized to $[0, 1]$ and modulated around mean luminance $I_{\text{mean}} = 0.5$:

$$G_{\text{norm}}(x, y) = \frac{G(x, y) - \min(G)}{\max(G) - \min(G)}$$

$$I(x, y) = 0.5 + C \cdot \left(G_{\text{norm}}(x, y) - 0.5\right)$$

and quantized to 8-bit grayscale (`uint8`, `0..255`) before `.convert("RGB")` for VLM input processing.

### Distractor Stimulus
In the main n-AFC experiments, all $n - 1$ distractor images are uniform gray fields at mean luminance:

$$I_{\text{plain}}(x, y) = 0.5 \quad (\approx 127 \text{ in 8-bit})$$

### Verified Parameter Values

| Parameter | Value |
| :--- | :--- |
| Image Resolution | `256 × 256` pixels |
| Color / Bit Depth | 8-bit grayscale converted to RGB for VLM processor |
| Mean Luminance ($I_{\text{mean}}$) | `0.5` |
| Spatial Frequencies (CPP) | `0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256` *(plus `0.5` tested in a few runs)* |
| Equivalent Cycles/Image (`256 px`) | `1.02, 2.05, 4.10, 8.19, 16.38, 32.77, 65.54` (`1, 2, 4, 8, 16, 32, 64` in CPI notebooks) |
| Contrast Range ($C$) | `0.001` to `1.0` (`10**t` for `t ∈ [-3, 0]`) |
| Orientations | Vertical (`0°`), Horizontal (`90°`), `45°`, `135°` |

## Exploratory Bandpass-Filtered Noise Stimuli
In early exploration ([Noisy_Images.ipynb](../notebooks/stimulus_generation/Noisy_Images.ipynb) and [Model_Test_QWen_noise_distractors.ipynb](../notebooks/qwen2_5_vl/Model_Test_QWen_noise_distractors.ipynb)), 2D Gaussian noise was filtered in the Fourier domain using an annular radial mask (`freq - bandwidth <= R <= freq + bandwidth`, `bandwidth = 2`). These were later replaced with uniform gray distractors in the primary CSF benchmark so that contrast detection thresholds reflect grating visibility against a neutral baseline rather than narrowband texture discrimination.
