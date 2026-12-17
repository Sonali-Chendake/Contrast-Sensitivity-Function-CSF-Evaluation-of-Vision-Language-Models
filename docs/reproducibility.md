# Reproducibility Guide

## Original Execution Environment
All original behavioral VLM experiments and embedding extractions were executed on **Google Colab** with CUDA GPU acceleration (including Tesla T4 16 GB VRAM) using **FP16 (`torch.float16`)** precision and `device_map="auto"`.

Observed Colab library versions from notebook outputs (`4_AFC_Qwen3_VL_2B_45deg_short.ipynb`, `internal_representation_qwen2_5_test.ipynb`):
- Python `3.12` (minimum `3.10+` supported)
- `transformers >= 4.45.0` (Colab Qwen3-VL runtime logged `transformers==5.9.0`)
- `accelerate >= 0.30.0` (Colab logged `1.13.0`)
- `qwen-vl-utils == 0.0.14`
- `huggingface-hub` (`1.16.1` in Colab)
- `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`, `scikit-learn`
- `bitsandbytes >= 0.46.1` (only for optional 4-bit `Qwen3-VL-8B-Instruct` loading)

## Model Access (Hugging Face Hub)
No model weights are committed to this repository. Running full VLM inference requires downloading open-weight checkpoints from Hugging Face Hub:
- `Qwen/Qwen2.5-VL-3B-Instruct`
- `Qwen/Qwen3-VL-2B-Instruct`
- `Qwen/Qwen3-VL-4B-Instruct`
- `Qwen/Qwen3-VL-8B-Instruct`

Optional authentication for faster Hugging Face downloads:
```bash
huggingface-cli login
```

## Random Seeds and Determinism Notes
- The original Colab notebooks used `np.random.randint(...)` for target index placement without fixing a global seed across cells, which is why each configuration was repeated `5` times and aggregated with the **median**.
- The refactored runner (`scripts/run_experiment.py` and `configs/experiment_config.yaml`) introduces explicit configurable `seed` (`default: 42`) and saves per-trial JSON logs and per-run CSV summaries for full auditability.
- **Reproducibility Status:**
  - **Offline Verified (CPU):** Stimulus generation, QUEST Bayesian updating, forced-choice prompt/response parsing, multi-run median aggregation, cross-model summary generation (`scripts/reproduce_results.py`), and unit tests (`tests/`) have been executed and verified locally on CPU.
  - **Requires CUDA GPU (Not Re-run Locally):** Full VLM inference sweeps (`Qwen2.5-VL-3B`, `Qwen3-VL-2B`, `Qwen3-VL-4B`, `Qwen3-VL-8B`) were executed in Google Colab; local CPU hardware without sufficient VRAM did not re-run live Hugging Face VLM inference. Live trial logs and figures from the Colab runs are preserved directly in `notebooks/` and `results/`.
