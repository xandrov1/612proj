"""Config loading and seeding, shared by every pipeline stage."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path=None) -> dict:
    """Read config.yaml and resolve every path relative to the project root."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve the declared paths so scripts work from any working directory.
    for section, keys in [
        ("scrape", ["raw_csv"]),
        ("data", ["raw_csv", "events_csv", "daily_csv"]),
        ("paths", ["results_dir", "metrics_csv", "predictions_dir"]),
    ]:
        for key in keys:
            if cfg.get(section, {}).get(key):
                cfg[section][key] = str(PROJECT_ROOT / cfg[section][key])
    return cfg


def set_seeds(seed: int) -> None:
    """Fix every RNG we touch so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)  # some TFT kernels lack determinism
    except ImportError:
        pass  # torch is not needed by the scrape/build stages
