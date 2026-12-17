# Experimental Workflow

This document outlines the end-to-end execution sequence from stimulus generation to behavioral CSF estimation and internal embedding analysis.

## Stage 1 — Stimulus Generation
- Configure `256 × 256` grayscale image grid (`mean_luminance = 0.5`).
- Sweep 7 spatial frequencies in CPP (`0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256`) and 4 orientations (`vertical`, `horizontal`, `diagonal_45`, `diagonal_135`).
- Generate one sinusoidal grating at the current contrast and `n - 1` uniform gray distractors.

## Stage 2 — Adaptive *n*-AFC + QUEST Loop
For each spatial frequency `cpp`:
1. Initialize `QuestEstimator` with `gamma = 1 / n_afc`, `delta = 0.02`, `beta = 3.5`, `t ∈ [-3, 0]`, `min_trials = 20`, `max_trials = 80`, `tolerance = 0.2`.
2. At each trial:
   - Query `select_next_contrast()` (0.75 posterior CDF quantile).
   - Assemble the *n*-AFC trial with randomized target position `correct_idx`.
   - Prompt the VLM with interleaved labeled images (`Image 0:`, ..., `Image n-1:`) and strict response format.
   - Parse `Answer: <idx>` and evaluate `correct = (pred == correct_idx)`.
   - Update QUEST posterior and 95% likelihood-ratio confidence interval width.
   - Stop once `trial >= min_trials` and `ci_width <= tolerance` (or `trial == max_trials`).
3. Record final threshold `T(f) = 10 ** T_like`.

## Stage 3 — Multi-Run Aggregation & CSF Construction
- Repeat each `(model, orientation, n_afc)` condition for `5` independent runs (`scripts/run_experiment.py`).
- Compute per-frequency median threshold $T_{\text{median}}(f)$ and sensitivity $S(f) = 1 / T_{\text{median}}(f)$ (`src/csf_analysis/aggregate_runs.py`).
- Plot log-log CSF curves and cross-model comparisons (`scripts/generate_csf_curves.py`, `scripts/compare_models.py`, `scripts/reproduce_results.py`).

## Stage 4 — Threshold-Conditioned Embedding Analysis
- Load the behavioral thresholds `T(f)` obtained in Stage 3.
- Generate stimuli at contrast multipliers `[2.0, 1.5, 1.0, 0.75, 0.50, 0.25] × T(f)` (clipped to `[0.001, 1.0]`) alongside a full-contrast (`1.0`) reference.
- Extract L2-normalized embeddings from `vision_encoder.blocks[-1]` (pure vision) and `outputs.hidden_states[-1]` (vision-semantic) via `src/csf_analysis/embedding_degradation.py`.
- Compute cosine similarity vs. contrast and normalized contrast (`C / T(f)`).
