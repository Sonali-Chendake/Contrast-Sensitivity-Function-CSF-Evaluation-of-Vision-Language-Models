"""Reproduce processed summaries and CSF comparison figures from recorded experimental data.

This script reproduces the post-evaluation aggregation, summary CSVs, and CSF
comparison plots without requiring GPU inference or re-downloading model weights.
"""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for script_name in ["generate_csf_curves.py", "compare_models.py"]:
        script_path = ROOT / "scripts" / script_name
        print(f"Running {script_path}...")
        subprocess.run([sys.executable, str(script_path)], check=True)
    print("Offline result reproduction completed.")


if __name__ == "__main__":
    main()
