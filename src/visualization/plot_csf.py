"""Plotting functions for CSF curves, orientation comparisons, and model comparisons."""

from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import pandas as pd


def plot_csf_by_afc(
    df: pd.DataFrame,
    model_name: str,
    orientation: str,
    output_path: Optional[str] = None,
) -> None:
    """Plot log-log CSF curves comparing 2-AFC, 3-AFC, 4-AFC, and 5-AFC."""
    plt.figure(figsize=(10, 6))
    sub = df[df["orientation"] == orientation]
    for n_afc in sorted(sub["n_afc"].unique()):
        part = sub[sub["n_afc"] == n_afc].sort_values("cpp")
        plt.plot(
            part["cpp"],
            part["sensitivity"],
            marker="o",
            linewidth=2,
            label=f"{n_afc}-AFC",
        )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Spatial Frequency (cycles/pixel)")
    plt.ylabel("Contrast Sensitivity (1 / Threshold)")
    plt.title(f"{model_name} — {orientation} CSF Comparison (2-AFC to 5-AFC)")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=200)
        plt.close()
    else:
        plt.show()


def plot_model_comparison(
    df_all: pd.DataFrame,
    n_afc: int,
    orientation: str,
    output_path: Optional[str] = None,
) -> None:
    """Plot log-log CSF curves comparing evaluated VLM models for fixed n-AFC & orientation."""
    plt.figure(figsize=(10, 6))
    sub = df_all[(df_all["n_afc"] == n_afc) & (df_all["orientation"] == orientation)]
    for model_name in sorted(sub["model"].unique()):
        part = sub[sub["model"] == model_name].sort_values("cpp")
        plt.plot(
            part["cpp"],
            part["sensitivity"],
            marker="o",
            linewidth=2,
            label=model_name,
        )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Spatial Frequency (cycles/pixel)")
    plt.ylabel("Contrast Sensitivity (1 / Threshold)")
    plt.title(f"Model Comparison ({n_afc}-AFC, {orientation})")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=200)
        plt.close()
    else:
        plt.show()
