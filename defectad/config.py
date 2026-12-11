import copy
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def load_config(path=None, overrides=None):
    # precedence: explicit --config > DEFECTAD_CONFIG environment variable > configs/default.yaml
    path = Path(path or os.environ.get("DEFECTAD_CONFIG") or REPO / "configs" / "default.yaml")
    if not path.is_absolute():
        path = REPO / path
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        _set(cfg, k, v)
    return cfg


def _set(cfg, dotted, value):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def parse_overrides(pairs):
    """['a.b=3', 'x=foo'] -> {'a.b': 3, 'x': 'foo'} (values parsed as YAML)."""
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def get_device(cfg):
    import torch
    d = cfg["runtime"].get("device", "auto")
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return d


def deepcopy(cfg):
    return copy.deepcopy(cfg)
