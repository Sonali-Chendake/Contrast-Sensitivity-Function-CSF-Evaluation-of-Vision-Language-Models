"""Unit tests for n-AFC trial construction, parsing, and offline evaluation."""

from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.csf_analysis.aggregate_runs import aggregate_threshold_runs
from src.evaluation.run_nafc_quest import evaluate_csf_run
from src.forced_choice.evaluator import (
    build_nafc_prompt,
    build_nafc_trial,
    parse_nafc_response,
)


class TestEvaluation(unittest.TestCase):
    def test_build_nafc_trial_and_prompt(self):
        rng = np.random.default_rng(7)
        images, gt = build_nafc_trial(n_afc=4, cpp=0.032, contrast=0.5, orientation="vertical", rng=rng)
        self.assertEqual(len(images), 4)
        self.assertTrue(0 <= gt < 4)
        self.assertGreater(np.ptp(images[gt]), 0.4)
        for idx, img in enumerate(images):
            if idx != gt:
                self.assertTrue(np.allclose(img, 0.5))

        prompt = build_nafc_prompt(n_afc=4, orientation="vertical")
        self.assertIn("Image 0, Image 1, Image 2 and Image 3", prompt)
        self.assertIn("Answer: <0, 1, 2 or 3>", prompt)

    def test_parse_nafc_response(self):
        raw = "user\n...\nassistant\nReason: Image 2 has stripes.\nAnswer: 2"
        pred, clean = parse_nafc_response(raw, n_afc=4)
        self.assertEqual(pred, 2)
        self.assertIn("Answer: 2", clean)

        bad_pred, _ = parse_nafc_response("No valid answer", n_afc=4)
        self.assertEqual(bad_pred, -1)

    def test_offline_evaluation_and_aggregation(self):
        def oracle_fn(images, orientation):
            ranges = [float(np.max(img) - np.min(img)) for img in images]
            gt = int(np.argmax(ranges))
            return gt, f"Reason: oracle.\nAnswer: {gt}"

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            res = evaluate_csf_run(
                decision_fn=oracle_fn,
                n_afc=4,
                orientation="horizontal",
                cpp_values=[0.016, 0.032],
                min_trials=20,
                max_trials=25,
                tolerance=0.2,
                seed=42,
                output_dir=str(tmp_path),
                run_label="test_run",
            )
            self.assertEqual(len(res["summary"]), 2)
            self.assertTrue((tmp_path / "test_run_summary.csv").exists())
            self.assertTrue((tmp_path / "test_run_trials.json").exists())

        agg = aggregate_threshold_runs({0.016: [0.02, 0.03, 0.01], 0.032: [0.01, 0.02, 0.01]})
        self.assertTrue(np.isclose(agg.loc[agg["cpp"] == 0.016, "median_threshold"].iloc[0], 0.02))
        self.assertTrue(np.isclose(agg.loc[agg["cpp"] == 0.032, "median_sensitivity"].iloc[0], 100.0))


if __name__ == "__main__":
    unittest.main()
