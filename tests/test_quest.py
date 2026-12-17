"""Unit tests for QUEST Bayesian adaptive threshold estimation."""

import unittest
import numpy as np

from src.quest.quest_estimator import QuestConfig, QuestEstimator


class TestQuestEstimator(unittest.TestCase):
    def test_quest_converges_near_true_threshold(self):
        true_threshold = 0.05
        true_log = np.log10(true_threshold)
        cfg = QuestConfig(gamma=0.25, delta=0.02, beta=3.5, min_trials=20, max_trials=80, tolerance=0.2)
        quest = QuestEstimator(cfg)
        rng = np.random.default_rng(123)

        for trial in range(cfg.max_trials):
            log_c, _ = quest.select_next_contrast()
            p_correct = quest.psychometric(true_log, log_c)
            correct = bool(rng.random() < p_correct)
            quest.update(correct=correct, log_contrast=log_c)
            if quest.should_stop(trial + 1):
                break

        self.assertGreaterEqual(len(quest.history), cfg.min_trials)
        self.assertTrue(0.01 <= quest.threshold <= 0.25)

    def test_quest_updates_posterior_direction(self):
        cfg = QuestConfig(gamma=0.5)
        quest = QuestEstimator(cfg)
        _, c1 = quest.select_next_contrast()
        quest.update(correct=True, log_contrast=np.log10(c1))
        _, c2 = quest.select_next_contrast()
        self.assertLessEqual(c2, c1)


if __name__ == "__main__":
    unittest.main()
