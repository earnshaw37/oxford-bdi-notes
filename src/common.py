"""Deterministic JSON shared by the experiments."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _plain(value.tolist())
    if isinstance(value, float):
        # Keep nonzero Gaussian tails distinct near the end of an ROC curve.
        if 0 < abs(value) < 1e-6:
            return float(f"{value:.9g}")
        return round(value, 9)
    return value


def render(value):
    return json.dumps(_plain(value), sort_keys=True, indent=2, allow_nan=False,
                      ensure_ascii=False) + "\n"


def save_result(name, value):
    path = ROOT / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(render(value), encoding="utf-8")
    print(path.relative_to(ROOT))
