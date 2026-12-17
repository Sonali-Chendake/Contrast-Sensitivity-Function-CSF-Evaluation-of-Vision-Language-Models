# Contrast Sensitivity Function (CSF) Evaluation of Vision-Language Models

A computational psychophysics-inspired evaluation framework for measuring the low-level visual perception and internal representation stability of Vision-Language Models (VLMs) using controlled sinusoidal grating stimuli, *n*-Alternative Forced Choice (*n*-AFC) testing, and QUEST Bayesian adaptive threshold estimation.

> **KLE Technological University — NVIDIA Centre for Intelligent Mobility (CIM) Minor Research Project (2025–2026)**
> Conducted in the Department of Electronics and Communication Engineering under the guidance of **Dr. Ujwala Patil** (KLE Tech Mentor) and **Robin Jenkin** (NVIDIA Mentor).

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Research Motivation](#2-research-motivation)
3. [Research Objectives](#3-research-objectives)
4. [CSF Fundamentals](#4-csf-fundamentals)
5. [Proposed Experimental Methodology](#5-proposed-experimental-methodology)
6. [Evaluated Vision-Language Models](#6-evaluated-vision-language-models)
7. [Repository Structure](#7-repository-structure)
8. [Implementation Details](#8-implementation-details)
9. [Experimental Configuration](#9-experimental-configuration)
10. [Installation and Environment Setup](#10-installation-and-environment-setup)
11. [Execution Instructions](#11-execution-instructions)
12. [Experimental Results](#12-experimental-results)
13. [CSF Curves and Embedding Analysis](#13-csf-curves-and-embedding-analysis)
14. [Reproducing the Results](#14-reproducing-the-results)
15. [Expected Outputs](#15-expected-outputs)
16. [Limitations](#16-limitations)
17. [Future Work](#17-future-work)
18. [Citation](#18-citation)
19. [Acknowledgements](#19-acknowledgements)
20. [License](#20-license)

---

## 1. Project Overview

Vision-Language Models (VLMs) excel at high-level multimodal reasoning tasks such as image captioning, visual question answering (VQA), and document understanding. However, conventional benchmark accuracy does not reveal **how effectively VLMs perceive fundamental visual signals** such as low-contrast patterns, fine spatial details, or oriented structures.

This project adapts classical visual psychophysics to evaluate VLMs as visual observers:
- **Contrast Sensitivity Function (CSF):** Measures the minimum contrast required to detect periodic patterns across spatial frequencies, providing a richer characterization of visual perception than high-contrast visual acuity alone.
- **Controlled Sinusoidal Gratings:** Systematic `256 × 256` grayscale grating stimuli varying in spatial frequency (`cycles per pixel`), Michelson contrast, and orientation (`0°`, `45°`, `90°`, `135°`).
- **Adaptive *n*-AFC + QUEST Testing:** Forces the model to identify a single grating among $n \in \{2, 3, 4, 5\}$ candidate images while QUEST adaptively updates stimulus contrast via Bayesian inference.
- **Threshold-Conditioned Representation Analysis:** Extracts pure visual encoder embeddings and joint vision-semantic hidden states at contrasts scaled around each frequency's behavioral detection threshold.

---

## 2. Research Motivation

Traditional visual acuity tests evaluate high-contrast symbol recognition under ideal viewing conditions, which fails to capture perceptual limits when contrast is low or spatial detail varies. Similarly, standard VLM benchmarks focus on high-level semantic correctness and leave open critical questions:
- Do VLMs exhibit a human-like **band-pass** Contrast Sensitivity Function?
- Is VLM visual sensitivity **orientation-invariant**, or does it vary between cardinal (`0°`, `90°`) and diagonal (`45°`, `135°`) patterns?
- How does increasing forced-choice complexity (`2-AFC` to `5-AFC`) affect multi-image comparison and positional bias?
- How do internal visual and vision-semantic representations evolve as stimulus contrast crosses the behavioral detection threshold?

---

## 3. Research Objectives

Following [Minor_Project_Report.pdf](paper/Minor_Project_Report.pdf) (Chapter 1.4), the objectives of this work are:
1. **To generate sinusoidal grating stimuli** with controlled spatial frequency, contrast, and orientation for evaluating Vision-Language Models.
2. **To estimate contrast detection thresholds** using *n*-AFC experiments (`2-AFC`, `3-AFC`, `4-AFC`, `5-AFC`) and QUEST-based Bayesian adaptive methods.
3. **To analyze contrast sensitivity across different stimulus orientations** (vertical, horizontal, `45°` diagonal, and `135°` diagonal).
4. **To compare the visual perception performance** and threshold-conditioned internal representations across evaluated Vision-Language Models (`Qwen2.5-VL` and `Qwen3-VL`).

---

## 4. CSF Fundamentals

<p align="center">
  <img src="results/figures/framework/human_csf_reference.png" alt="Typical Human Contrast Sensitivity Function" width="520"/>
</p>

- **Spatial Frequency ($f$):** Number of sinusoidal cycles (peak + trough) per pixel (`CPP`) or per image (`CPI`):
  $$f_{\text{CPP}} = \frac{N_{\text{cycles}}}{\text{Image Width}}$$
  Low frequencies produce broad bars; high frequencies produce fine stripes (up to the `0.5` CPP Nyquist limit).
- **Michelson Contrast ($C$):** Quantifies pattern visibility across luminance extrema:
  $$C = \frac{I_{\max} - I_{\min}}{I_{\max} + I_{\min}}, \quad 0 \le C \le 1$$
- **Contrast Threshold ($T(f)$):** Minimum contrast required for reliable pattern detection at spatial frequency $f$.
- **Contrast Sensitivity ($S(f)$):** Reciprocal of the contrast threshold:
  $$\text{CSF}(f) = \frac{1}{T(f)}$$
- **Orientation ($\theta$):** Evaluated across `0°` (vertical), `90°` (horizontal), `45°` (diagonal), and `135°` (diagonal) to probe orientation dependence in vision transformers.

For deeper background, see [docs/csf_fundamentals.md](docs/csf_fundamentals.md).

---

## 5. Proposed Experimental Methodology

<p align="center">
  <img src="results/figures/framework/proposed_workflow.png" alt="Proposed CSF Evaluation Pipeline" width="430"/>
  &nbsp;&nbsp;&nbsp;
  <img src="results/figures/framework/nafc_framework_overview.png" alt="n-AFC Evaluation Overview" width="430"/>
</p>

The complete pipeline executes six sequential stages (Report Chapter 2.2):
1. **Input Parameter Selection:** Seven spatial frequencies (`0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256` CPP), four orientations (`0°`, `45°`, `90°`, `135°`), and adaptive contrast $C \in [0.001, 1.0]$.
2. **Sinusoidal Grating Generation:** Generates `256 × 256` 8-bit grayscale sinusoidal gratings centered at mean luminance `0.5`, plus uniform mid-gray distractors (`0.5`).
3. **Forced-Choice Trial Construction (*n*-AFC):** Places `1` target grating at a random index `0..n-1` and `n - 1` uniform gray distractors, presented as separate labeled images (`Image 0:`, `Image 1:`, ...) to eliminate single-strip positional bias.
4. **VLM Inference & Parsing:** Queries the model with a strict `Reason:` / `Answer: <idx>` prompt and extracts the integer choice via regex.
5. **QUEST Bayesian Threshold Estimation:** Updates a 200-point log10-contrast posterior using a Weibull psychometric function ($\beta = 3.5, \delta = 0.02, \gamma = 1/n$), selects the next stimulus at the `0.75` posterior quantile, and stops once `trial >= 20` and the 95% likelihood-ratio confidence interval width is `<= tolerance` (`0.2`, with `0.1` and `0.3` also studied), or at `max_trials = 80`.
6. **Multi-Run Median Aggregation & Embedding Analysis:** Repeats each condition `5` times, takes the per-frequency median threshold to suppress outliers, computes $S(f) = 1 / T_{\text{median}}(f)$, and probes internal embeddings at contrasts `[0.25T, 0.50T, 0.75T, 1.0T, 1.5T, 2.0T]`.

<p align="center">
  <img src="results/figures/framework/grating_stimuli_examples.png" alt="Threshold-Level Sinusoidal Grating Examples" width="600"/>
</p>

Detailed documentation: [docs/stimulus_generation.md](docs/stimulus_generation.md), [docs/quest_methodology.md](docs/quest_methodology.md), [docs/forced_choice_evaluation.md](docs/forced_choice_evaluation.md), and [docs/methodology.md](docs/methodology.md).

---

## 6. Evaluated Vision-Language Models

| Model Variant | Hugging Face ID | Precision & Device | Evaluation Scope in This Project |
| :--- | :--- | :--- | :--- |
| **Qwen2.5-VL-3B-Instruct** | `Qwen/Qwen2.5-VL-3B-Instruct` | `torch.float16`, `device_map="auto"` (Colab T4 GPU) | **Complete benchmark:** 2/3/4/5-AFC × 4 orientations × 5 runs + QUEST tolerance ablation + pure-vision & vision-semantic embedding analysis |
| **Qwen3-VL-2B-Instruct** | `Qwen/Qwen3-VL-2B-Instruct` | `torch.float16`, `device_map="auto"` (Colab GPU) | **Complete benchmark:** 2/3/4/5-AFC × 4 orientations (with 5-run 5-AFC matrices) + threshold-conditioned embedding analysis |
| **Qwen3-VL-4B-Instruct** | `Qwen/Qwen3-VL-4B-Instruct` | `torch.float16`, `device_map="auto"`, `trust_remote_code=True` | **Exploratory / Partial:** 5-AFC vertical and horizontal runs ([notebook](notebooks/qwen3_vl/5_AFC_Qwen3_VL_4B.ipynb)) |
| **Qwen3-VL-8B-Instruct** | `Qwen/Qwen3-VL-8B-Instruct` | 4-bit NF4 (`bitsandbytes`), `torch.float16` | **Architecture & Hook Inspection:** 4-bit quantized loading and vision module verification ([notebook](notebooks/qwen3_vl/Qwen3_VL_8B_4bit_architecture.ipynb)) |

See [docs/model_information.md](docs/model_information.md) for model loading procedures, prompts, and hardware details.

---

## 7. Repository Structure

```text
Contrast-Sensitivity-Function-CSF-Evaluation-of-Vision-Language-Models/
├── README.md                                  # Complete project guide & results summary
├── LICENSE                                    # MIT License
├── CITATION.cff                               # Citation metadata
├── requirements.txt                           # Python package dependencies
├── environment.yml                            # Conda environment specification
├── configs/
│   └── experiment_config.yaml                 # Preserved default stimulus, QUEST, and model parameters
├── docs/                                      # Detailed methodology & reproducibility documentation
│   ├── research_overview.md
│   ├── csf_fundamentals.md
│   ├── methodology.md
│   ├── stimulus_generation.md
│   ├── quest_methodology.md
│   ├── forced_choice_evaluation.md
│   ├── model_information.md
│   ├── implementation_mapping.md
│   ├── experimental_workflow.md
│   └── reproducibility.md
├── paper/                                     # Final report PDF, posters, and review presentations
│   ├── Minor_Project_Report.pdf
│   ├── slides/
│   └── supplementary_material/
├── src/                                       # Modular Python implementation
│   ├── stimulus_generation/                   # Sinusoidal gratings & bandpass noise generators
│   ├── quest/                                 # Bayesian QUEST adaptive estimator
│   ├── forced_choice/                         # n-AFC trial builder, prompts, and response parser
│   ├── model_loading/                         # Hugging Face Qwen2.5-VL / Qwen3-VL loader & inference
│   ├── evaluation/                            # End-to-end n-AFC + QUEST evaluation runner
│   ├── csf_analysis/                          # Multi-run median aggregation & embedding degradation
│   ├── visualization/                         # Log-log CSF & model comparison plotting
│   └── utils/                                 # YAML config loader & seed utilities
├── scripts/                                   # CLI entry points for execution & reproduction
│   ├── run_experiment.py
│   ├── generate_csf_curves.py
│   ├── compare_models.py
│   └── reproduce_results.py
├── notebooks/                                 # Original Google Colab notebooks preserved with outputs
│   ├── README.md
│   ├── stimulus_generation/
│   ├── qwen2_5_vl/
│   ├── qwen3_vl/
│   └── embedding_analysis/
├── results/                                   # Verified numerical tables & high-res figures
│   ├── raw_data/                              # CSV, JSON, and XLSX threshold datasets
│   ├── processed_data/                        # Aggregated comparison summary CSV
│   └── figures/                               # Framework, Qwen2.5-VL, Qwen3-VL, embedding & reproduced plots
└── tests/                                     # Lightweight offline unit tests (pytest)
    ├── test_stimulus_generation.py
    ├── test_quest.py
    └── test_evaluation.py
```

---

## 8. Implementation Details

- **Stimulus Generation ([grating_generator.py](src/stimulus_generation/grating_generator.py)):** Computes normalized `256 × 256` sinusoidal waves for `vertical`, `horizontal`, `diagonal_45`, and `diagonal_135`, modulates contrast around `0.5`, and converts to 8-bit RGB PIL images.
- **QUEST Estimator ([quest_estimator.py](src/quest/quest_estimator.py)):** Maintains a 200-point prior over $t \in [-3, 0]$, updates via the Weibull psychometric likelihood, queries the `0.75` quantile, and evaluates the 95% likelihood-ratio confidence interval using `scipy.stats.chi2.ppf(0.95, df=1)`.
- **Forced-Choice Evaluator ([evaluator.py](src/forced_choice/evaluator.py)):** Builds interleaved multi-image chat messages and parses `Answer: <0..n-1>` predictions.
- **Threshold-Conditioned Embeddings ([embedding_degradation.py](src/csf_analysis/embedding_degradation.py)):** Registers a PyTorch forward hook on `vision_encoder.blocks[-1]` for pure visual embeddings and extracts `outputs.hidden_states[-1].mean(dim=1)` for joint vision-semantic embeddings, measuring cosine similarity against the `C = 1.0` reference.

Full component-to-file mapping is documented in [docs/implementation_mapping.md](docs/implementation_mapping.md).

---

## 9. Experimental Configuration

Default parameters in [configs/experiment_config.yaml](configs/experiment_config.yaml) preserve the Colab setup:

| Category | Parameter | Value |
| :--- | :--- | :--- |
| **Stimulus** | Image Size | `256 × 256` pixels (`uint8` grayscale → RGB) |
| **Stimulus** | Mean Luminance | `0.5` |
| **Stimulus** | Spatial Frequencies (CPP) | `0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256` |
| **Stimulus** | Orientations | `vertical (0°)`, `horizontal (90°)`, `diagonal_45 (45°)`, `diagonal_135 (135°)` |
| **QUEST** | Grid Range | `np.linspace(-3, 0, 200)` ($\log_{10}$ contrast `0.001–1.0`) |
| **QUEST** | Prior (`t_guess`, `t_sd`) | `-0.5`, `0.5` |
| **QUEST** | Psychometric (`beta`, `delta`, `gamma`) | `3.5`, `0.02`, `1 / n_afc` |
| **QUEST** | Quantile | `0.75` |
| **QUEST** | Trial Limits & Stopping | `min_trials = 20`, `max_trials = 80`, `tolerance = 0.2` (95% LR CI) |
| **Evaluation** | *n*-AFC Settings & Runs | `2-AFC`, `3-AFC`, `4-AFC`, `5-AFC`; `5` runs per condition |

---

## 10. Installation and Environment Setup

### Prerequisites
- Python `3.10+` (original Colab notebooks used Python `3.12`)
- CUDA-capable GPU (16 GB VRAM such as NVIDIA T4 recommended for FP16 VLM inference; CPU suffices for offline analysis, stimulus tests, and `--dry-run`)

### Setup Using `venv`
```bash
git clone https://github.com/Sonali-Chendake/Contrast-Sensitivity-Function-CSF-Evaluation-of-Vision-Language-Models.git
cd Contrast-Sensitivity-Function-CSF-Evaluation-of-Vision-Language-Models

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Setup Using Conda
```bash
conda env create -f environment.yml
conda activate csf-vlm-research
```

### Hugging Face Model Access
No model weights are stored in this repository. Weights download automatically from Hugging Face Hub on first GPU run. Optionally authenticate for faster downloads:
```bash
huggingface-cli login
```

---

## 11. Execution Instructions

1. **Run unit tests (offline CPU):**
   ```bash
   pytest tests/ -v
   ```
2. **Verify the end-to-end pipeline offline using a simulated Weibull observer (`--dry-run`):**
   ```bash
   python scripts/run_experiment.py --dry-run --n-afc 4 --orientation vertical --runs 1
   ```
3. **Reproduce processed summaries and CSF plots from recorded experimental data (offline CPU):**
   ```bash
   python scripts/reproduce_results.py
   ```
4. **Execute a live VLM experiment (requires CUDA GPU & Hugging Face weights):**
   ```bash
   python scripts/run_experiment.py --model qwen2_5_vl_3b --n-afc 4 --orientation vertical --runs 5
   ```
   Supported `--model` keys: `qwen2_5_vl_3b`, `qwen3_vl_2b`, `qwen3_vl_4b`, `qwen3_vl_8b_4bit`.

---

## 12. Experimental Results

All threshold values below are taken directly from the verified Colab notebook outputs, [results.xlsx](results/raw_data/qwen3_vl_2b_5afc_results.xlsx), and the final report figures ([qwen2_5_vl_thresholds_all_afc.csv](results/raw_data/qwen2_5_vl_thresholds_all_afc.csv), [qwen3_vl_2b_thresholds_all_afc.csv](results/raw_data/qwen3_vl_2b_thresholds_all_afc.csv)).

### 4-AFC Contrast Thresholds ($T$) and Sensitivity ($S = 1/T$) Across Orientations

| CPP | Qwen2.5-VL-3B Vertical $T$ ($S$) | Qwen2.5-VL-3B Horizontal $T$ ($S$) | Qwen2.5-VL-3B 45° $T$ ($S$) | Qwen2.5-VL-3B 135° $T$ ($S$) | Qwen3-VL-2B Vertical $T$ ($S$) | Qwen3-VL-2B Horizontal $T$ ($S$) | Qwen3-VL-2B 45° $T$ ($S$) | Qwen3-VL-2B 135° $T$ ($S$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.004` | `0.683` (`1.5`) | `0.732` (`1.4`) | `0.164` (`6.1`) | `0.341` (`2.9`) | `0.870` (`1.1`) | `0.933` (`1.1`) | `0.870` (`1.1`) | `0.812` (`1.2`) |
| `0.008` | `0.164` (`6.1`) | `0.249` (`4.0`) | `0.027` (`37.0`) | `0.067` (`14.9`) | `0.353` (`2.8`) | `0.574` (`1.7`) | `0.052` (`19.2`) | `0.021` (`47.6`) |
| `0.016` | `0.018` (`55.6`) | `0.016` (`62.5`) | `0.011` (`90.9`) | `0.024` (`41.7`) | `0.016` (`62.5`) | `0.015` (`66.7`) | `0.004` (`250.0`) | `0.004` (`250.0`) |
| `0.032` | `0.011` (`90.9`) | `0.011` (`90.9`) | `0.010` (`100.0`) | `0.012` (`83.3`) | `0.005` (`200.0`) | `0.005` (`200.0`) | `0.004` (`250.0`) | `0.004` (`250.0`) |
| `0.064` | `0.017` (`58.8`) | `0.019` (`52.6`) | `0.018` (`55.6`) | `0.023` (`43.5`) | `0.018` (`55.6`) | `0.021` (`47.6`) | `0.004` (`250.0`) | `0.004` (`250.0`) |
| `0.128` | `0.007` (`142.9`) | `0.038` (`26.3`) | `0.020` (`50.0`) | `0.041` (`24.4`) | `0.009` (`111.1`) | `0.011` (`90.9`) | `0.004` (`250.0`) | `0.004` (`250.0`) |
| `0.256` | `0.020` (`50.0`) | `0.021` (`47.6`) | `0.196` (`5.1`) | `0.241` (`4.1`) | `0.010` (`100.0`) | `0.019` (`52.6`) | `0.018` (`55.6`) | `0.022` (`45.5`) |

### Key Empirical Findings
1. **Band-Pass CSF Behavior:** Both `Qwen2.5-VL-3B-Instruct` and `Qwen3-VL-2B-Instruct` exhibit band-pass-like contrast sensitivity across spatial frequencies—low sensitivity at `0.004` CPP, peaking at mid-to-high spatial frequencies (`0.032–0.128` CPP), and decreasing toward `0.256` CPP.
2. **Orientation-Dependent Asymmetry:**
   - `Qwen2.5-VL-3B` shows its highest sensitivity for **vertical** gratings (peaking at `0.128` CPP: $T = 0.007$ under 3/4-AFC, $T = 0.006$ under 5-AFC, and $T = 0.001$ under 2-AFC).
   - `Qwen3-VL-2B` exhibits markedly lower thresholds (higher sensitivity) on **oblique (`45°` and `135°`)** gratings under 4-AFC and 5-AFC, reaching `T = 0.003–0.004` across mid-to-low frequencies in 5-AFC.
3. **Effect of *n*-AFC Complexity:** Higher *n*-AFC paradigms (`4-AFC`, `5-AFC`) generally yield sharper and often higher sensitivity estimates in `Qwen3-VL-2B` than `2-AFC`, indicating that multi-candidate comparative evaluation alters detection behavior.
4. **Threshold-Conditioned Representation Stability:** Cosine similarity between contrast-modulated stimuli and the full-contrast reference increases with contrast, stabilizes above the behavioral threshold $T$, and degrades gradually below threshold rather than showing a sharp step discontinuity.

---

## 13. CSF Curves and Embedding Analysis

### Qwen2.5-VL-3B-Instruct CSF Curves (2-AFC to 5-AFC)
| Vertical (`0°`) | Horizontal (`90°`) |
| :---: | :---: |
| ![Qwen2.5-VL Vertical CSF](results/figures/qwen2_5_vl/qwen2_5_vl_vertical_csf_comparison.png) | ![Qwen2.5-VL Horizontal CSF](results/figures/qwen2_5_vl/qwen2_5_vl_horizontal_csf_comparison.png) |
| **Diagonal (`45°`)** | **Diagonal (`135°`)** |
| ![Qwen2.5-VL 45deg CSF](results/figures/qwen2_5_vl/qwen2_5_vl_45deg_csf_comparison.png) | ![Qwen2.5-VL 135deg CSF](results/figures/qwen2_5_vl/qwen2_5_vl_135deg_csf_comparison.png) |

### Qwen3-VL-2B-Instruct CSF Curves (2-AFC to 5-AFC)
| Vertical (`0°`) | Horizontal (`90°`) |
| :---: | :---: |
| ![Qwen3-VL Vertical CSF](results/figures/qwen3_vl/qwen3_vl_vertical_csf_comparison.png) | ![Qwen3-VL Horizontal CSF](results/figures/qwen3_vl/qwen3_vl_horizontal_csf_comparison.png) |
| **Diagonal (`45°`)** | **Diagonal (`135°`)** |
| ![Qwen3-VL 45deg CSF](results/figures/qwen3_vl/qwen3_vl_45deg_csf_comparison.png) | ![Qwen3-VL 135deg CSF](results/figures/qwen3_vl/qwen3_vl_135deg_csf_comparison.png) |

### Threshold-Conditioned Internal Representation Analysis
| Pure Visual Representation (`vision_encoder.blocks[-1]`) | Vision-Semantic Representation (`hidden_states[-1]`) |
| :---: | :---: |
| ![Pure Visual Degradation](results/figures/embedding_analysis/pure_visual_representation_degradation.png) | ![Vision-Semantic Degradation](results/figures/embedding_analysis/vision_semantic_representation_degradation.png) |

<p align="center">
  <img src="results/figures/embedding_analysis/threshold_centered_representation_collapse.png" alt="Threshold-Centered Representation Collapse" width="650"/>
</p>

---

## 14. Reproducing the Results

1. **Offline Reproduction of Tables and Plots (No GPU Required):**
   Run `python scripts/reproduce_results.py` to regenerate [csf_comparison_summary.csv](results/processed_data/csf_comparison_summary.csv) and log-log comparison figures in `results/figures/reproduced/` from `results/raw_data/`.
2. **Full Live VLM Reproduction (CUDA GPU Required):**
   Run `scripts/run_experiment.py` for each `(model, n_afc, orientation)` combination, or inspect and execute the original Colab notebooks in [notebooks/](notebooks/README.md) on Google Colab (T4 GPU, FP16).

See [docs/reproducibility.md](docs/reproducibility.md) for environment versions, seed handling, and verification status.

---

## 15. Expected Outputs

Running `scripts/run_experiment.py` writes to `results/logs/<model>_<n>afc_<orientation>/`:
- `run_XX_summary.csv`: Per-frequency final threshold, sensitivity, trials used, accuracy, and final CI width.
- `run_XX_trials.json`: Trial-by-trial contrast, ground truth, model response, prediction, and QUEST CI trace.
- `aggregated_median_csf.csv`: Cross-run median/mean/std/IQR thresholds and median sensitivity.

Running `scripts/reproduce_results.py` writes:
- `results/processed_data/csf_comparison_summary.csv`
- `results/figures/reproduced/*.png`

---

## 16. Limitations

Documented in the project report and verified notebooks:
- **Evaluated Model Breadth:** Complete 4-orientation × 4-AFC sweeps were run only on `Qwen/Qwen2.5-VL-3B-Instruct` and `Qwen/Qwen3-VL-2B-Instruct`; larger scales (`Qwen3-VL-4B`, `Qwen3-VL-8B`) have only partial/exploratory runs, and proprietary models (e.g., GPT-4V, Gemini) were not benchmarked due to API/billing constraints.
- **Stimulus Scope:** Main behavioral evaluations used grayscale `256 × 256` sinusoidal gratings against uniform gray distractors rather than chromatic stimuli, natural images, or bandpass noise distractors.
- **Prompt & Task Sensitivity:** Model responses depend on prompt structure and multi-image presentation format; single-image concatenated strips induced positional bias in early tests.
- **Hardware & Calibration:** Experiments measure digital pixel Michelson contrast (`0..1`) rather than display-calibrated luminance (`cd/m²`) in physical visual degrees (`cycles/degree`).

---

## 17. Future Work

Outlined in Chapter 5.2 of [Minor_Project_Report.pdf](paper/Minor_Project_Report.pdf):
1. Extend the benchmark to additional VLM architectures and parameter scales (`Qwen3-VL-4B/8B`, LLaVA, Gemini, GPT-4V).
2. Expand stimuli to chromatic gratings, natural images, and complex masked textures.
3. Study the sensitivity of threshold estimates to prompt wording, image tokenization settings, and linguistic context.
4. Deepen mechanistic analysis across intermediate transformer layers and attention maps.
5. Collect human psychophysical CSF baselines under matched digital viewing conditions for direct human–VLM comparison.

---

## 18. Citation

If you reference this repository or report, please cite:

```bibtex
@misc{chendake2026csfvlm,
  title  = {Contrast Sensitivity Function (CSF) Evaluation of Vision-Language Models},
  author = {Chendake, Sonali and T, Megha and S, Bibi Khuteja and R, Prerana},
  year   = {2026},
  note   = {Minor Project Report, Department of Electronics and Communication Engineering, KLE Technological University, Hubballi (KLE Tech--NVIDIA CIM)}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable metadata. *(Unpublished academic minor project report; no DOI assigned.)*

---

## 19. Acknowledgements

We sincerely thank **Dr. Ujwala Patil** (KLE Tech Guide) and **Robin Jenkin** (NVIDIA Mentor) for their continuous guidance, feedback, and mentorship throughout this KLE Tech–NVIDIA Centre for Intelligent Mobility (CIM) Minor Research Project. We also thank **Dr. Suneeta V. Budihal** (Head of Department, ECE) and **Dr. B. S. Anami** (Registrar, KLE Technological University) for providing the academic environment and resources to carry out this work.

---

## 20. License

This project's code and documentation are released under the [MIT License](LICENSE). Third-party Vision-Language Model weights (`Qwen2.5-VL`, `Qwen3-VL`) remain subject to their respective upstream model licenses on Hugging Face Hub.
