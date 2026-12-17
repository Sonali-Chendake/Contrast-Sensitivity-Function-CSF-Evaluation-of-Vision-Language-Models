"""Multi-run threshold aggregation and Contrast Sensitivity Function computation."""

from typing import Dict, List
import numpy as np
import pandas as pd


def aggregate_threshold_runs(
    runs_by_cpp: Dict[float, List[float]],
    trials_by_cpp: Dict[float, List[int]] = None,
) -> pd.DataFrame:
    """Aggregate repeated experimental runs per spatial frequency using median statistics.

    Mirrors the exact median aggregation reported in Chapter 3.4:
        T_median(f) = Median(T_1, T_2, ..., T_k)
        CSF(f) = 1 / T_median(f)
    """
    rows = []
    for cpp in sorted(runs_by_cpp.keys()):
        vals = np.asarray(runs_by_cpp[cpp], dtype=float)
        med_t = float(np.median(vals))
        mean_t = float(np.mean(vals))
        std_t = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        q25 = float(np.percentile(vals, 25))
        q75 = float(np.percentile(vals, 75))
        row = {
            "cpp": float(cpp),
            "num_runs": len(vals),
            "median_threshold": med_t,
            "mean_threshold": mean_t,
            "std_threshold": std_t,
            "iqr_threshold": q75 - q25,
            "median_sensitivity": 1.0 / med_t if med_t > 0 else np.nan,
        }
        if trials_by_cpp and cpp in trials_by_cpp:
            t_arr = np.asarray(trials_by_cpp[cpp], dtype=float)
            row["median_trials"] = float(np.median(t_arr))
            row["mean_trials"] = float(np.mean(t_arr))
        rows.append(row)
    return pd.DataFrame(rows)
