"""Compare Qwen2.5-VL-3B-Instruct and Qwen3-VL-2B-Instruct CSF results."""

import argparse
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualization.plot_csf import plot_model_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cross-model CSF comparison tables and plots.")
    parser.add_argument("--raw-dir", type=str, default=str(ROOT / "results" / "raw_data"))
    parser.add_argument("--processed-dir", type=str, default=str(ROOT / "results" / "processed_data"))
    parser.add_argument("--fig-dir", type=str, default=str(ROOT / "results" / "figures" / "reproduced"))
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    df_25 = pd.read_csv(raw_dir / "qwen2_5_vl_thresholds_all_afc.csv")
    df_3 = pd.read_csv(raw_dir / "qwen3_vl_2b_thresholds_all_afc.csv")
    df_all = pd.concat([df_25, df_3], ignore_index=True)

    summary = (
        df_all.groupby(["model", "orientation", "n_afc"], as_index=False)
        .agg(
            mean_sensitivity=("sensitivity", "mean"),
            peak_sensitivity=("sensitivity", "max"),
            min_threshold=("threshold", "min"),
            max_threshold=("threshold", "max"),
        )
    )

    proc_dir = Path(args.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    summary_path = proc_dir / "csf_comparison_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved comparison summary to {summary_path}")

    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for n_afc in sorted(df_all["n_afc"].unique()):
        for orientation in sorted(df_all["orientation"].unique()):
            out_file = fig_dir / f"model_comparison_{n_afc}afc_{orientation}.png"
            plot_model_comparison(df_all, n_afc=int(n_afc), orientation=orientation, output_path=str(out_file))
    print(f"Saved model comparison plots to {fig_dir}")


if __name__ == "__main__":
    main()
