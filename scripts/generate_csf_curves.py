"""Generate CSF curves from recorded experimental threshold CSV files."""

import argparse
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualization.plot_csf import plot_csf_by_afc


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSF plots from CSV threshold tables.")
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=str(ROOT / "results" / "raw_data"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "results" / "figures" / "reproduced"),
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("Qwen2.5-VL-3B-Instruct", raw_dir / "qwen2_5_vl_thresholds_all_afc.csv", "qwen2_5_vl"),
        ("Qwen3-VL-2B-Instruct", raw_dir / "qwen3_vl_2b_thresholds_all_afc.csv", "qwen3_vl_2b"),
    ]
    for model_name, csv_path, prefix in datasets:
        if not csv_path.exists():
            print(f"Skipping missing file: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        for orientation in sorted(df["orientation"].unique()):
            out_file = out_dir / f"{prefix}_{orientation}_csf_by_afc.png"
            plot_csf_by_afc(df, model_name=model_name, orientation=orientation, output_path=str(out_file))
            print(f"Generated {out_file}")


if __name__ == "__main__":
    main()
