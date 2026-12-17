# Experimental Methodology

The project follows a psychophysics-inspired pipeline that treats each Vision-Language Model as a visual observer under strictly controlled stimulus and decision conditions.

## Pipeline Overview

1. **Input Parameter Selection:**
   - Spatial frequencies (CPP): `[0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256]`
   - Orientations: Vertical (`0°`), Horizontal (`90°`), `45°` Diagonal, `135°` Diagonal
   - Contrast: Adaptively chosen in log10 contrast space `[-3, 0]` (`0.001` to `1.0`)
2. **Stimulus Generation:**
   - `256 × 256` 8-bit grayscale sinusoidal gratings centered around mean luminance `0.5`, converted to RGB PIL images for VLM processor compatibility.
   - Uniform mid-gray distractor images (`0.5` intensity across all pixels).
3. **n-Alternative Forced Choice (*n*-AFC) Evaluation:**
   - `n ∈ {2, 3, 4, 5}` candidate images presented in a single trial (`1` grating target at a random index `0..n-1` + `n-1` uniform gray distractors).
   - Structured prompt instructing the VLM to compare all images and output a strict `Reason:` and `Answer:` index.
4. **QUEST Adaptive Threshold Estimation:**
   - Evaluates correctness (`pred == correct_idx`) and updates the Bayesian posterior over log10 contrast threshold.
   - Selects the next contrast at the `0.75` posterior quantile.
   - Stops once `trials >= 20` and 95% likelihood-ratio confidence interval width `<= tolerance` (`0.2`), or at `max_trials = 80`.
5. **Multi-Run Median Aggregation & CSF Construction:**
   - Up to `5` independent runs per condition; median threshold $T_{\text{median}}(f)$ computed across runs to suppress outliers.
   - Contrast sensitivity computed as $S(f) = 1 / T_{\text{median}}(f)$ and plotted on log-log axes.
6. **Threshold-Conditioned Internal Representation Analysis:**
   - Using the behavioral QUEST thresholds $T(f)$, stimuli are generated at contrasts scaled relative to threshold (`0.25T, 0.50T, 0.75T, 1.0T, 1.5T, 2.0T`).
   - Both **pure visual encoder embeddings** (`vision_encoder.blocks[-1]`) and **joint vision-semantic embeddings** (`outputs.hidden_states[-1]`) are extracted and compared via cosine similarity against the full-contrast (`C = 1.0`) reference stimulus.
