"""Processed splits, regime-shift slices and score caching shared by notebooks 02-04."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .data import MODELS, PROCESSED, RESULTS

SPLITS = ("train", "val", "test", "s1")
SCORES = RESULTS / "scores"

# Timing features (microseconds) and rate features (per second) of CICFlowMeter.
TIME_COLS = ["Flow Duration", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
             "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
             "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
             "Active Mean", "Active Std", "Active Max", "Active Min",
             "Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
RATE_COLS = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"]


def perturb_timing(df: pd.DataFrame, factor: float) -> pd.DataFrame:
    """Regime shift S2: the same flows observed on a network that is `factor` times slower
    (factor > 1) or faster (factor < 1). Durations / inter-arrival / active / idle times are
    multiplied by `factor`, per-second rates divided by it; packet counts and sizes are
    unchanged. Deterministic (no randomness)."""
    out = df.copy()
    tc = [c for c in TIME_COLS if c in out.columns]
    rc = [c for c in RATE_COLS if c in out.columns]
    out[tc] = out[tc] * factor
    out[rc] = out[rc] / factor
    return out


def load_frames() -> dict[str, pd.DataFrame]:
    return {s: pd.read_pickle(PROCESSED / f"{s}.pkl") for s in SPLITS}


def load_all(with_s2: bool = True):
    """Returns (frames, X, y, bundle). X are the preprocessed float32 matrices.
    Slices: train / val / test (group split), s1 (held-out DDoS capture), and
    s2_slow / s2_fast (test split under a x2 slower / x2 faster network)."""
    bundle = joblib.load(MODELS / "preprocessor.joblib")
    pre, cols = bundle["preprocessor"], bundle["input_columns"]
    frames = load_frames()
    if with_s2:
        frames["s2_slow"] = perturb_timing(frames["test"], 2.0)
        frames["s2_fast"] = perturb_timing(frames["test"], 0.5)
    X = {k: pre.transform(f[cols]).astype(np.float32) for k, f in frames.items()}
    y = {k: f["y"].to_numpy().astype(np.int8) for k, f in frames.items()}
    return frames, X, y, bundle


def save_scores(model: str, seed: int, scores: dict[str, np.ndarray], thr: float, info: dict) -> None:
    """Cache per-slice scores + the validation-locked threshold of one trained model."""
    SCORES.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"scores": {k: np.asarray(v, dtype=np.float32) for k, v in scores.items()},
                  "threshold": float(thr), "info": info}, SCORES / f"{model}_seed{seed}.pkl")


def load_scores(model: str, seed: int) -> dict:
    return pd.read_pickle(SCORES / f"{model}_seed{seed}.pkl")


def group_subsample(frame: pd.DataFrame, frac: float, seed: int = 42) -> np.ndarray:
    """Boolean mask selecting a fixed-seed fraction of whole groups (time windows) - used only
    to make the hyper-parameter grids affordable on a laptop; final models use full train."""
    groups = frame["group"].unique()
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(groups, size=int(round(frac * len(groups))), replace=False))
    return frame["group"].isin(chosen).to_numpy()
