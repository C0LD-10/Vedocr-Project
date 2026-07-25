"""Load project configuration from config.yaml.

All scripts/notebooks should read settings through `load_config()` rather than
hard-coding paths or hyperparameters, so there is a single source of truth.
"""
import os
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_path(path_value):
    if not path_value:
        return None
    return path_value if os.path.isabs(path_value) else os.path.join(PROJECT_ROOT, path_value)


def load_config(path=None):
    """Load config.yaml and resolve all relative paths against the project root,
    so it doesn't matter whether you run code from the repo root, notebooks/, or app/.
    """
    path = path or os.path.join(PROJECT_ROOT, "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_root = _resolve_path(cfg["data"]["root"])
    if not os.path.isdir(data_root):
        fallback_root = os.path.join(PROJECT_ROOT, "data", "VedOCR")
        if os.path.isdir(fallback_root):
            data_root = fallback_root

    vocab_path = _resolve_path(cfg["data"]["vocab_path"])
    if not os.path.isfile(vocab_path):
        fallback_vocab = os.path.join(data_root, "vocab", "char_vocab.txt")
        if os.path.isfile(fallback_vocab):
            vocab_path = fallback_vocab

    cfg["data"]["root"] = data_root
    cfg["data"]["vocab_path"] = vocab_path
    cfg["paths"]["checkpoint"] = _resolve_path(cfg["paths"]["checkpoint"])
    cfg["paths"]["pipeline"] = _resolve_path(cfg["paths"]["pipeline"])
    return cfg
