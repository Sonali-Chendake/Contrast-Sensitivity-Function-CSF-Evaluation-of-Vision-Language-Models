# QUEST Adaptive Threshold Estimation

Implemented in [quest_estimator.py](../src/quest/quest_estimator.py).

## Overview
**QUEST (Quick Estimation by Sequential Testing)** (Watson & Pelli, 1983) is a Bayesian adaptive psychophysical procedure that estimates an observer's contrast detection threshold in far fewer trials than fixed-grid or constant-stimulus methods. Instead of sampling all contrast levels uniformly, QUEST places each subsequent trial near the current threshold estimate using the accumulated response history.

## Mathematical Formulation in This Project

### 1. Threshold Grid & Gaussian Prior
Thresholds are parameterized in $\log_{10}(\text{contrast})$ space on a 200-point grid:

$$t \in [-3.0, 0.0] \quad (\text{linear contrast } C = 10^t \in [0.001, 1.0])$$

The prior distribution is initialized as a normalized Gaussian centered at `t_guess = -0.5` ($C \approx 0.316$) with standard deviation `t_sd = 0.5`:

$$P_0(t) \propto \exp\left(-\frac{1}{2} \left(\frac{t - t_{\text{guess}}}{t_{\text{sd}}}\right)^2\right)$$

### 2. Weibull Psychometric Function
For a candidate threshold $\theta$ and probe log-contrast $x$, the probability of a correct response is modeled as:

$$\Psi(\theta, x) = \gamma + (1 - \gamma - \delta)\left(1 - \exp\left(-10^{\beta (x - \theta)}\right)\right)$$

Verified parameter values across the notebooks:

| Parameter | Value | Role |
| :--- | :--- | :--- |
| `gamma` ($\gamma$) | `1 / n_afc` (`0.5`, `1/3`, `0.25`, `0.20`) | Chance guessing rate for *n*-AFC |
| `delta` ($\delta$) | `0.02` | Lapse rate (1 - upper asymptote) |
| `beta` ($\beta$) | `3.5` | Slope of the Weibull psychometric function |
| `t` range | `np.linspace(-3, 0, 200)` | $\log_{10}$ contrast search grid |
| `t_guess`, `t_sd` | `-0.5`, `0.5` | Prior center and spread |
| `quantile` | `0.75` | Posterior CDF quantile selected for next stimulus |
| `min_trials` | `20` | Minimum trials before early stopping is allowed |
| `max_trials` | `80` *(60 in one Qwen3 exploratory notebook)* | Hard cap on trials per spatial frequency |
| `tolerance` | `0.2` *(`0.1`, `0.2`, `0.3` tested in ablation)* | Maximum 95% CI width ($\log_{10}$ units) for stopping |

### 3. Stimulus Selection & Bayesian Update
Before each trial, QUEST chooses the log-contrast at the `0.75` quantile of the cumulative posterior (`np.searchsorted(np.cumsum(prior), 0.75)`). After observing correctness $r \in \{\text{True}, \text{False}\}$, the posterior is updated:

$$P_{k}(t) \propto P_{k-1}(t) \cdot \begin{cases} \Psi(t, x_k) & \text{if } r = \text{True} \\ 1 - \Psi(t, x_k) & \text{if } r = \text{False} \end{cases}$$

### 4. Maximum-Likelihood Estimate & Confidence Interval Stopping Rule
To decouple the final threshold estimate from the Gaussian prior bias, the notebooks maintain the accumulated log-posterior `Q`, subtract `log_prior_init` to obtain the log-likelihood curve `log_like = Q - log_prior_init`, and compute:
- **Maximum-likelihood threshold:** $T_{\text{like}} = \arg\max_t \text{log\_like}(t)$, yielding $C_{\text{threshold}} = 10^{T_{\text{like}}}$.
- **95% Likelihood-Ratio Confidence Interval:** Using $\text{cutoff} = 0.5 \cdot \chi^2_{0.95,\, \text{df}=1} \approx 1.9207$, the valid interval is $\{t : \text{log\_like}(t) \ge \max(\text{log\_like}) - \text{cutoff}\}$, with width $\Delta t = t_{\max} - t_{\min}$.
- **Stopping Rule:** Stop when `trial >= min_trials` (`20`) and `width <= tolerance` (`0.2`), or when `max_trials` (`80`) is reached.

### Tolerance Ablation (`True_QUEST_2AFC_3AFC_tolerance.ipynb`)
Experiments in Chapter 3.4.1 compared `tolerance ∈ {0.1, 0.2, 0.3}`:
- `tolerance = 0.1`: Strictest CI criterion; frequently reaches `max_trials = 80` for higher precision.
- `tolerance = 0.2`: Balanced default used across all main Qwen2.5-VL and Qwen3-VL experiments.
- `tolerance = 0.3`: Fewer trials per frequency at the cost of wider threshold uncertainty.
