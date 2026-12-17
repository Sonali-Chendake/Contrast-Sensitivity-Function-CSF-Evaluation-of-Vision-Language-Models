"""CLI runner for n-AFC + QUEST CSF experiments on Vision-Language Models.

Usage (requires CUDA GPU and Hugging Face model download):
    python scripts/run_experiment.py --model qwen2_5_vl_3b --n-afc 4 --orientation vertical --runs 5

Usage (offline pipeline smoke check with simulated psychometric observer):
    python scripts/run_experiment.py --dry-run --n-afc 4 --orientation vertical --runs 1
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.csf_analysis.aggregate_runs import aggregate_threshold_runs
from src.evaluation.run_nafc_quest import evaluate_csf_run
from src.utils.config_loader import load_config, set_seed


def make_simulated_observer(n_afc: int, true_thresholds: dict, seed: int = 42):
    """Simulated Weibull observer for offline pipeline verification (--dry-run)."""
    rng = np.random.default_rng(seed)
    gamma = 1.0 / n_afc
    delta = 0.02
    beta = 3.5

    def _decide(images, orientation):
        # Infer contrast and grating index directly from the test images
        ranges = [float(np.max(img) - np.min(img)) for img in images]
        gt_idx = int(np.argmax(ranges))
        contrast = max(ranges[gt_idx], 1e-6)
        # Approximate log10 threshold near 0.02 for dry-run check
        th_log = np.log10(true_thresholds.get("default", 0.02))
        stim_log = np.log10(contrast)
        p_correct = gamma + (1.0 - gamma - delta) * (
            1.0 - np.exp(-(10.0 ** (beta * (stim_log - th_log))))
        )
        if rng.random() < p_correct:
            return gt_idx, f"Reason: Simulated detection.\nAnswer: {gt_idx}"
        wrong = [i for i in range(n_afc) if i != gt_idx]
        pick = int(rng.choice(wrong))
        return pick, f"Reason: Simulated miss.\nAnswer: {pick}"

    return _decide


def main() -> None:
    parser = argparse.ArgumentParser(description="Run n-AFC + QUEST CSF evaluation.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--model",
        type=str,
        default="qwen2_5_vl_3b",
        choices=["qwen2_5_vl_3b", "qwen3_vl_2b", "qwen3_vl_4b", "qwen3_vl_8b_4bit"],
        help="Model key defined in configs/experiment_config.yaml.",
    )
    parser.add_argument("--n-afc", type=int, default=4, choices=[2, 3, 4, 5])
    parser.add_argument(
        "--orientation",
        type=str,
        default="vertical",
        choices=["vertical", "horizontal", "diagonal_45", "diagonal_135"],
    )
    parser.add_argument("--runs", type=int, default=5, help="Number of repeated runs.")
    parser.add_argument("--tolerance", type=float, default=None, help="QUEST CI stopping tolerance.")
    parser.add_argument("--output-dir", type=str, default="results/logs")
    parser.add_argument("--dry-run", action="store_true", help="Run with simulated observer (no GPU/HF).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["experiment"]["seed"]
    set_seed(seed)

    tolerance = args.tolerance if args.tolerance is not None else cfg["quest"]["tolerance"]
    cpp_values = cfg["stimulus"]["spatial_frequencies_cpp"]
    image_size = cfg["stimulus"]["image_size"]

    if args.dry_run:
        decision_fn = make_simulated_observer(args.n_afc, {"default": 0.02}, seed=seed)
    else:
        from src.model_loading.qwen_vl_loader import infer_nafc_choice, load_qwen_vl_model

        mcfg = cfg["models"][args.model]
        processor, model = load_qwen_vl_model(**mcfg)
        max_tokens = cfg["evaluation"]["max_new_tokens"]

        def decision_fn(images, orientation):
            return infer_nafc_choice(
                processor=processor,
                model=model,
                images=images,
                orientation=orientation,
                max_new_tokens=max_tokens,
            )

    runs_by_cpp = {cpp: [] for cpp in cpp_values}
    trials_by_cpp = {cpp: [] for cpp in cpp_values}

    out_root = Path(args.output_dir) / f"{args.model}_{args.n_afc}afc_{args.orientation}"
    for r in range(1, args.runs + 1):
        res = evaluate_csf_run(
            decision_fn=decision_fn,
            n_afc=args.n_afc,
            orientation=args.orientation,
            cpp_values=cpp_values,
            image_size=image_size,
            min_trials=cfg["quest"]["min_trials"],
            max_trials=cfg["quest"]["max_trials"],
            tolerance=tolerance,
            beta=cfg["quest"]["beta"],
            delta=cfg["quest"]["delta"],
            quantile=cfg["quest"]["quantile"],
            seed=seed + r,
            output_dir=str(out_root),
            run_label=f"run_{r:02d}",
        )
        for row in res["summary"]:
            runs_by_cpp[row["cpp"]].append(row["threshold"])
            trials_by_cpp[row["cpp"]].append(row["trials_used"])

    agg_df = aggregate_threshold_runs(runs_by_cpp, trials_by_cpp)
    agg_path = out_root / "aggregated_median_csf.csv"
    agg_df.to_csv(agg_path, index=False)
    print(f"Saved aggregated CSF summary to {agg_path}")
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()
