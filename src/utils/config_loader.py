"""Load YAML experiment configuration and configure deterministic seeds."""

from pathlib import Path
import random
from typing import Any, Dict, Optional

import numpy as np
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "experiment_config.yaml"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load experiment configuration from YAML."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and (if available) PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
