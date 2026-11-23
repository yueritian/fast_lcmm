"""Dataset loading helpers and synthetic LCMM data generation."""

from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
from typing import Optional


# Internal implementation note
_DATA_DIR = os.path.join(os.path.dirname(__file__),
                         "..", "data")


def _find_csv(name: str,
              data_dir: Optional[str] = None) -> Optional[str]:
    """Find a CSV dataset in user-provided or package-relative locations."""
    search = [
        name,
        os.path.join(_DATA_DIR, name),
        os.path.join("data", name),
    ]
    if data_dir:
        search.insert(0, os.path.join(data_dir, name))
    for p in search:
        if os.path.exists(p):
            return p
    return None


# ═══════════════════════════════════════════════════════════
# data_hlme
# ═══════════════════════════════════════════════════════════

def load_data_hlme(data_dir: Optional[str] = None,
                   verbose: bool = True) -> pd.DataFrame:
    """Load R lcmm data_hlme-style data, falling back to simulation."""
    path = _find_csv("data_hlme.csv", data_dir)
    if path:
        df = pd.read_csv(path)
        if verbose:
            print(f"[data_hlme] Loaded from {path}"
                  f"  ({df['ID'].nunique()} subjects,"
                  f" {len(df)} obs)")
        return df

    warnings.warn(
        "data_hlme.csv was not found; using a synthetic fallback. "
        "To use the R lcmm dataset, export it as data/data_hlme.csv with "
        "write.csv(data_hlme,'data/data_hlme.csv',row.names=FALSE)"
    )
    return _sim_data_hlme()


def _sim_data_hlme(seed: int = 2024) -> pd.DataFrame:
    """Generate a small data_hlme-like synthetic dataset."""
    rng = np.random.default_rng(seed)
    rows = []
    N = 100

    # Internal implementation note
    cls_params = [
        {"pi": 0.40, "b0": 20, "b1": 5.0,
         "d0": 3, "d1": 0.8, "sig": 2.0},
        {"pi": 0.35, "b0": 32, "b1": -3.0,
         "d0": 4, "d1": 1.0, "sig": 2.5},
        {"pi": 0.25, "b0": 26, "b1": 0.5,
         "d0": 3, "d1": 0.6, "sig": 2.0},
    ]
    pis   = np.array([c["pi"] for c in cls_params])
    sizes = np.round(pis * N).astype(int)
    sizes[-1] = N - sizes[:-1].sum()

    sid   = 1
    true_classes = {}
    for k, (cp, sz) in enumerate(zip(cls_params, sizes)):
        for _ in range(sz):
            n_obs = rng.integers(2, 6)
            times = np.sort(rng.uniform(0, 3, n_obs))
            b0i   = rng.normal(0, cp["d0"])
            b1i   = rng.normal(0, cp["d1"])
            x1    = int(rng.binomial(1, 0.5))
            x2    = int(rng.binomial(1, 0.5))
            x3    = int(rng.binomial(1, 0.5))
            for t in times:
                mu = (cp["b0"] + b0i +
                      (cp["b1"] + b1i) * t +
                      2 * x1 * t)
                rows.append({
                    "ID":         sid,
                    "Y":          round(float(
                        rng.normal(mu, cp["sig"])), 4),
                    "Time":       round(float(t), 4),
                    "X1":         x1,
                    "X2":         x2,
                    "X3":         x3,
                    "true_class": k + 1,
                })
            true_classes[sid] = k + 1
            sid += 1

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════
# paquid
# ═══════════════════════════════════════════════════════════

def load_paquid(data_dir: Optional[str] = None,
                verbose: bool = True) -> pd.DataFrame:
    """Load a paquid-style dataset, falling back to simulation."""
    path = _find_csv("paquid.csv", data_dir)
    if path:
        df = pd.read_csv(path)
        if verbose:
            print(f"[paquid] Loaded from {path}"
                  f"  ({df['ID'].nunique()} subjects,"
                  f" {len(df)} obs)")
        return df

    warnings.warn(
        "paquid.csv was not found; using a synthetic fallback. "
        "To use the R lcmm dataset, export it as data/paquid.csv with "
        "write.csv(paquid,'data/paquid.csv',row.names=FALSE)"
    )
    return _sim_paquid()


def _sim_paquid(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a small data_hlme-like synthetic dataset."""
    rng = np.random.default_rng(seed)
    rows = []

    cls_params = [
        {"pi": 0.50, "b0": 85, "slope": -0.5,
         "d0": 8,  "d1": 0.3, "sig": 5},
        {"pi": 0.35, "b0": 78, "slope": -1.5,
         "d0": 10, "d1": 0.5, "sig": 6},
        {"pi": 0.15, "b0": 70, "slope": -3.5,
         "d0": 12, "d1": 0.8, "sig": 7},
    ]
    pis   = np.array([c["pi"] for c in cls_params])
    sizes = np.round(pis * n).astype(int)
    sizes[-1] = n - sizes[:-1].sum()

    sid = 1
    for k, (cp, sz) in enumerate(zip(cls_params, sizes)):
        for _ in range(sz):
            age_init = rng.uniform(65, 75)
            n_vis    = rng.integers(2, 8)
            times    = np.sort(rng.uniform(0, 15, n_vis))
            b0i = rng.normal(0, cp["d0"])
            b1i = rng.normal(0, cp["d1"])
            for t in times:
                mu = cp["b0"] + b0i + (cp["slope"] + b1i) * t
                y  = float(np.clip(
                    rng.normal(mu, cp["sig"]), 0, 100))
                rows.append({
                    "ID":         sid,
                    "normMMSE":   round(y, 2),
                    "MMSE":       int(np.clip(y * 30 / 100, 0, 30)),
                    "age":        round(age_init + t, 4),
                    "age_init":   round(age_init, 4),
                    "CEP":        int(rng.binomial(1, 0.4)),
                    "male":       int(rng.binomial(1, 0.45)),
                    "true_class": k + 1,
                })
            sid += 1

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════
# simulate_lcmm()
# ═══════════════════════════════════════════════════════════

def simulate_lcmm(n_subjects:   int  = 200,
                  n_timepoints: int  = 10,
                  n_classes:    int  = 2,
                  time_range:   tuple = (0, 3),
                  seed:         int  = 42) -> pd.DataFrame:
    """Simulate longitudinal data with configurable latent classes."""
    rng = np.random.default_rng(seed)

    all_params = {
        2: [
            {"pi": 0.60, "b0": 25, "b1": 4,
             "d0": 3, "sig": 2},
            {"pi": 0.40, "b0": 35, "b1": -3,
             "d0": 4, "sig": 2.5},
        ],
        3: [
            {"pi": 0.45, "b0": 25, "b1": 4,
             "d0": 3, "sig": 2},
            {"pi": 0.35, "b0": 35, "b1": -3,
             "d0": 4, "sig": 2.5},
            {"pi": 0.20, "b0": 30, "b1": 0,
             "d0": 3, "sig": 2},
        ],
        4: [
            {"pi": 0.35, "b0": 25, "b1": 4,
             "d0": 3, "sig": 2},
            {"pi": 0.30, "b0": 35, "b1": -3,
             "d0": 4, "sig": 2.5},
            {"pi": 0.20, "b0": 30, "b1": 0,
             "d0": 3, "sig": 2},
            {"pi": 0.15, "b0": 20, "b1": 7,
             "d0": 5, "sig": 3},
        ],
    }

    params = all_params.get(n_classes, all_params[2])
    pis    = np.array([p["pi"] for p in params])
    pis   /= pis.sum()
    sizes  = np.round(pis * n_subjects).astype(int)
    sizes[-1] = n_subjects - sizes[:-1].sum()

    times = np.linspace(*time_range, n_timepoints)
    rows  = []
    sid   = 1

    for k, (cp, sz) in enumerate(zip(params, sizes)):
        for _ in range(sz):
            b0i = rng.normal(0, cp["d0"])
            for t in times:
                mu = cp["b0"] + b0i + cp["b1"] * t
                rows.append({
                    "ID":         sid,
                    "Y":          round(float(
                        rng.normal(mu, cp["sig"])), 4),
                    "Time":       round(float(t), 4),
                    "true_class": k + 1,
                })
            sid += 1

    return pd.DataFrame(rows)
