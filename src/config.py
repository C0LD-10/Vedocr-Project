"""Load project configuration from config.yaml.

All scripts/notebooks should read settings through `load_config()` rather than
hard-coding paths or hyperparameters, so there is a single source of truth.
"""
import os
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    """Load config.yaml and resolve all relative paths against the project root,
    so it doesn't matter whether you run code from the repo root, notebooks/, or app/.
    """
    path = path or os.path.join(PROJECT_ROOT, "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    def resolve(p):
        return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)

    cfg["data"]["root"] = resolve(cfg["data"]["root"])
    cfg["data"]["vocab_path"] = resolve(cfg["data"]["vocab_path"])
    cfg["paths"]["checkpoint"] = resolve(cfg["paths"]["checkpoint"])
    cfg["paths"]["pipeline"] = resolve(cfg["paths"]["pipeline"])
    return cfg
