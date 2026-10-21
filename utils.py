"""Small shared helpers."""
import json
import random
import re
from pathlib import Path

import numpy as np
import torch

import config


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_name(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name).strip().lower()


_INVASIVE_NORMALIZED = {normalize_name(n) for n in config.INVASIVE_SPECIES}


def is_invasive(species_name: str) -> bool:
    return normalize_name(species_name) in _INVASIVE_NORMALIZED


def save_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
