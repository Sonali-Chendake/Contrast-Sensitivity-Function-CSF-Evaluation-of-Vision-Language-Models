"""QUEST Bayesian adaptive threshold estimator.

Preserves the exact mathematical formulation and stopping criterion used across
the 2-AFC, 3-AFC, 4-AFC, and 5-AFC evaluation notebooks:
- Weibull psychometric function in log10 contrast space
- Gaussian prior over t in [-3, 0] (200 grid points, t_guess=-0.5, t_sd=0.5)
- Quantile stimulus selection (default quantile=0.75)
- Likelihood-ratio 95% confidence interval stopping rule (min_trials=20, max_trials=80)
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy.stats import chi2


@dataclass
class QuestConfig:
    """Configuration for the QUEST adaptive threshold estimator."""

    gamma: float = 0.25          # Chance level (1 / n_afc)
    delta: float = 0.02          # Lapse rate
    beta: float = 3.5            # Weibull psychometric slope
    t_min: float = -3.0          # Minimum log10 contrast
    t_max: float = 0.0           # Maximum log10 contrast
    num_grid_points: int = 200   # Posterior grid resolution
    t_guess: float = -0.5        # Prior mean in log10 contrast
    t_sd: float = 0.5            # Prior standard deviation in log10 contrast
    quantile: float = 0.75       # Posterior CDF quantile for stimulus selection
    min_trials: int = 20
    max_trials: int = 80
    tolerance: float = 0.2       # Stopping CI width in log10 contrast units
    ci_confidence: float = 0.95  # Likelihood-ratio confidence level


class QuestEstimator:
    """Bayesian adaptive threshold estimator implementing the notebook QUEST loop."""

    def __init__(self, config: QuestConfig) -> None:
        self.config = config
        self.t = np.linspace(config.t_min, config.t_max, config.num_grid_points)
        prior = np.exp(-0.5 * ((self.t - config.t_guess) / config.t_sd) ** 2)
        prior /= np.sum(prior)
        self.prior_init = prior
        self.log_prior_init = np.log(prior + 1e-12)
        self.cutoff = 0.5 * float(chi2.ppf(config.ci_confidence, df=1))

        self.prior = self.prior_init.copy()
        self.q_log = self.log_prior_init.copy()
        self.history: List[dict] = []
        self.t_like: float = float(config.t_guess)
        self.ci_width: float = float(np.inf)

    def psychometric(self, th: np.ndarray | float, stim: float) -> np.ndarray | float:
        """Weibull psychometric function P(correct | threshold=th, stim)."""
        cfg = self.config
        return cfg.gamma + (1.0 - cfg.gamma - cfg.delta) * (
            1.0 - np.exp(-(10.0 ** (cfg.beta * (stim - th))))
        )

    def select_next_contrast(self) -> Tuple[float, float]:
        """Return (log10_contrast, linear_contrast) at the configured posterior quantile."""
        cdf = np.cumsum(self.prior)
        idx = int(np.searchsorted(cdf, self.config.quantile))
        idx = min(idx, len(self.t) - 1)
        log_contrast = float(self.t[idx])
        return log_contrast, float(10.0 ** log_contrast)

    def update(self, correct: bool, log_contrast: float) -> Tuple[float, float]:
        """Update posterior and likelihood-ratio CI width after a trial."""
        p = self.psychometric(self.t, log_contrast)
        likelihood = p if correct else (1.0 - p)

        posterior = self.prior * likelihood
        posterior += 1e-12
        posterior /= np.sum(posterior)
        self.prior = posterior

        p_clip = np.clip(p, 1e-10, 1.0 - 1e-10)
        log_like_trial = np.log(p_clip) if correct else np.log(1.0 - p_clip)
        self.q_log = self.q_log + log_like_trial
        self.q_log -= np.max(self.q_log)

        log_like = self.q_log - self.log_prior_init
        idx_max = int(np.argmax(log_like))
        self.t_like = float(self.t[idx_max])

        valid = log_like >= (log_like[idx_max] - self.cutoff)
        if np.sum(valid) > 0:
            t_valid = self.t[valid]
            self.ci_width = float(t_valid.max() - t_valid.min())
        else:
            self.ci_width = float(np.inf)

        self.history.append(
            {
                "trial": len(self.history) + 1,
                "log_contrast": float(log_contrast),
                "contrast": float(10.0 ** log_contrast),
                "correct": bool(correct),
                "t_like": self.t_like,
                "threshold_est": float(10.0 ** self.t_like),
                "ci_width": self.ci_width,
            }
        )
        return self.threshold, self.ci_width

    @property
    def threshold(self) -> float:
        """Maximum-likelihood contrast threshold estimate (10 ** T_like)."""
        return float(10.0 ** self.t_like)

    def should_stop(self, trials_completed: int) -> bool:
        """Check whether min_trials and CI tolerance stopping conditions are satisfied."""
        if trials_completed >= self.config.max_trials:
            return True
        if trials_completed >= self.config.min_trials and self.ci_width <= self.config.tolerance:
            return True
        return False
