# Contrast Sensitivity Function (CSF) Fundamentals

## Visual Acuity vs. Contrast Sensitivity
Traditional visual acuity tests (such as Snellen charts) measure the finest high-contrast detail an observer can resolve. However, real-world scenes contain objects across a wide spectrum of spatial scales and luminance contrasts. The **Contrast Sensitivity Function (CSF)** characterizes visual sensitivity across both spatial frequency and contrast, offering a comprehensive measure of low-level visual perception.

## Key Concepts

### Spatial Frequency
Spatial frequency measures how rapidly luminance varies across space—i.e., the number of sinusoidal cycles (one peak + one trough) per unit distance:
- **Cycles per Image (CPI):** Total number of cycles across the image width (`N_cycles`). Resolution-dependent.
- **Cycles per Pixel (CPP):** Normalized spatial frequency independent of image dimensions:

$$f_{\text{CPP}} = \frac{N_{\text{cycles}}}{\text{Image Width}}$$

Lower spatial frequencies correspond to broad, coarse stripes (`0.004` CPP ≈ `1.02` cycles across a `256 × 256` image), whereas higher frequencies correspond to dense, fine stripes (`0.256` CPP ≈ `65.54` cycles across `256 × 256`; Nyquist limit = `0.5` CPP).

### Stimulus Contrast (Michelson Contrast)
For periodic patterns such as sinusoidal gratings, **Michelson contrast** quantifies pattern visibility:

$$C = \frac{I_{\max} - I_{\min}}{I_{\max} + I_{\min}}, \quad 0 \le C \le 1$$

where $I_{\max}$ and $I_{\min}$ are the maximum and minimum pixel intensities. At $C = 0$, the stimulus is a uniform gray field at mean luminance; as $C \to 1$, bright peaks and dark troughs reach maximum dynamic range.

### Contrast Threshold and Contrast Sensitivity
- **Contrast Threshold ($T(f)$):** The minimum stimulus contrast required for the observer (human or VLM) to reliably detect the pattern at spatial frequency $f$ according to a specified psychophysical criterion.
- **Contrast Sensitivity ($S(f)$):** The reciprocal of the contrast threshold:

$$\text{CSF}(f) = S(f) = \frac{1}{T(f)}$$

Lower detection thresholds yield higher contrast sensitivity.

### Characteristic Band-Pass Shape
In human vision, the CSF exhibits an inverted-U **band-pass** profile: sensitivity peaks at intermediate spatial frequencies and rolls off at both very low frequencies (broad, gradual luminance gradients) and very high frequencies (fine details limited by optics/sampling). Evaluating whether VLMs exhibit a similar band-pass curve—and how that curve varies with orientation, *n*-AFC task structure, and model generation—is the central focus of this project.
