"""End-to-end n-AFC + QUEST evaluation loop for Vision-Language Models."""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.forced_choice.evaluator import build_nafc_trial
from src.quest.quest_estimator import QuestConfig, QuestEstimator
from src.stimulus_generation.grating_generator import Orientation


TrialDecisionFn = Callable[[List[np.ndarray], Orientation], Tuple[int, str]]


def evaluate_csf_run(
    decision_fn: TrialDecisionFn,
    n_afc: int = 4,
    orientation: Orientation = "vertical",
    cpp_values: Optional[List[float]] = None,
    image_size: int = 256,
    min_trials: int = 20,
    max_trials: int = 80,
    tolerance: float = 0.2,
    beta: float = 3.5,
    delta: float = 0.02,
    quantile: float = 0.75,
    seed: Optional[int] = None,
    output_dir: Optional[str] = None,
    run_label: str = "run_01",
) -> Dict:
    """Execute one full CSF sweep across spatial frequencies for a given n-AFC and orientation."""
    freqs = cpp_values or [0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256]
    rng = np.random.default_rng(seed)

    summary_rows = []
    trial_logs = []

    for cpp in freqs:
        qcfg = QuestConfig(
            gamma=1.0 / n_afc,
            delta=delta,
            beta=beta,
            quantile=quantile,
            min_trials=min_trials,
            max_trials=max_trials,
            tolerance=tolerance,
        )
        quest = QuestEstimator(qcfg)
        correct_list = []

        for trial_idx in range(max_trials):
            log_contrast, contrast = quest.select_next_contrast()
            images, correct_idx = build_nafc_trial(
                n_afc=n_afc,
                cpp=cpp,
                contrast=contrast,
                orientation=orientation,
                size=image_size,
                rng=rng,
            )
            pred_idx, raw_response = decision_fn(images, orientation)
            correct = pred_idx == correct_idx
            correct_list.append(correct)

            est_threshold, ci_width = quest.update(correct=correct, log_contrast=log_contrast)
            trial_logs.append(
                {
                    "run": run_label,
                    "n_afc": n_afc,
                    "orientation": orientation,
                    "cpp": cpp,
                    "trial": trial_idx + 1,
                    "contrast": contrast,
                    "ground_truth": correct_idx,
                    "prediction": pred_idx,
                    "correct": correct,
                    "threshold_est": est_threshold,
                    "ci_width": ci_width,
                    "response": raw_response,
                }
            )
            if quest.should_stop(trial_idx + 1):
                break

        final_threshold = quest.threshold
        summary_rows.append(
            {
                "run": run_label,
                "n_afc": n_afc,
                "orientation": orientation,
                "cpp": cpp,
                "threshold": final_threshold,
                "sensitivity": 1.0 / final_threshold if final_threshold > 0 else np.nan,
                "trials_used": len(correct_list),
                "accuracy": float(np.mean(correct_list)),
                "final_ci_width": quest.ci_width,
            }
        )

    result = {
        "summary": summary_rows,
        "trials": trial_logs,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary_rows).to_csv(out_path / f"{run_label}_summary.csv", index=False)
        with open(out_path / f"{run_label}_trials.json", "w", encoding="utf-8") as f:
            json.dump(trial_logs, f, indent=2)

    return result
