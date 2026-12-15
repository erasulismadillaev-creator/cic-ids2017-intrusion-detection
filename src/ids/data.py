"""Loading CIC-IDS2017 (GeneratedLabelledFlows / TrafficLabelling CSVs), timestamp repair,
group-aware splitting and train-only preprocessing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "cicids2017"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
SEEDS = (42, 1024, 2026)

# The eight capture files of GeneratedLabelledFlows.zip (folder "TrafficLabelling").
CAPTURES = {
    "Monday-WorkingHours.pcap_ISCX.csv": ("Mon", "Monday (benign only)"),
    "Tuesday-WorkingHours.pcap_ISCX.csv": ("Tue", "Tuesday (FTP/SSH-Patator)"),
    "Wednesday-workingHours.pcap_ISCX.csv": ("Wed", "Wednesday (DoS, Heartbleed)"),
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": ("Thu-AM", "Thursday AM (Web attacks)"),
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": ("Thu-PM", "Thursday PM (Infiltration)"),
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": ("Fri-AM", "Friday AM (Bot)"),
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": ("Fri-PM1", "Friday PM (PortScan)"),
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": ("Fri-PM2", "Friday PM (DDoS LOIT)"),
}

# Identifier / ordering columns (dropped from the model inputs, used only for auditing,
# grouping and error analysis).
ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]

# Held-out regime-shift scenario S1 (Part D): the whole Friday-afternoon DDoS capture
# (LOIT DDoS + its background benign traffic). Removed BEFORE splitting, so no model ever
# sees this capture or the DDoS-LOIT attack tool.
HELDOUT_CAPTURE = "Fri-PM2"


def _parse_time(ts: pd.Series) -> pd.Series:
    """CIC-IDS2017 timestamps are 'd/m/yyyy h:mm' (Monday: 'dd/mm/yyyy hh:mm:ss') on a
    12-hour clock WITHOUT AM/PM. Captures run ~08:40-17:05, so hours 1-7 are p.m."""
    s = ts.astype(str).str.strip()
    parts = s.str.split(" ", n=1, expand=True)
    date = pd.to_datetime(parts[0], format="%d/%m/%Y")
    hms = parts[1].str.split(":", expand=True)
    hms = hms.where(hms.notna(), "0").astype(int)   # seconds only exist in the Monday file
    hour = hms[0].where(hms[0] >= 8, hms[0] + 12)
    sec = hms[2] if hms.shape[1] > 2 else 0
    return date + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(hms[1], unit="m") + \
        pd.to_timedelta(sec, unit="s")


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict]:
    """Read all eight CSVs. Returns (frame, audit) where the frame keeps every labelled row
    (float64 features) and `audit` records rows that had to be skipped while reading."""
    frames, audit = [], {"empty_rows": {}, "rows_read": {}}
    for fname, (cap, _desc) in CAPTURES.items():
        df = pd.read_csv(raw_dir / fname, encoding="cp1252", skipinitialspace=True, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        audit["rows_read"][cap] = len(df)
        empty = df["Label"].isna()
        audit["empty_rows"][cap] = int(empty.sum())
        df = df.loc[~empty].copy()
        df["Label"] = df["Label"].str.replace("–", "-", regex=False).str.strip()
        df["capture"] = cap
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = _parse_time(df["Timestamp"])
    df["y"] = (df["Label"] != "BENIGN").astype("int8")
    return df, audit


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All CICFlowMeter flow features (everything except identifiers / bookkeeping)."""
    skip = set(ID_COLS) | {"Label", "capture", "time", "y", "window", "group", "split", "row_hash"}
    return [c for c in df.columns if c not in skip]


FLOW_TIMEOUT_S = 120     # CICFlowMeter flow timeout used for CIC-IDS2017
TIME_RESOLUTION_S = 60   # all captures except Monday have minute-resolution timestamps
TIMEOUT_CUT_MIN_S = 100  # a piece that lasted >= 100 s has (nearly) filled its 120-s timeout window


def session_ids(df: pd.DataFrame) -> pd.Series:
    """Session key for every flow.

    `Flow ID` (bidirectional 5-tuple) alone is NOT a session identifier in CIC-IDS2017: source
    ports are re-used (DNS clients, and above all the NAT in front of the attacker network, which
    recycles ports within seconds during DoS bursts). A session is one connection.

    CICFlowMeter cuts a long connection into consecutive flows with the same Flow ID: when a packet
    arrives more than FLOW_TIMEOUT_S after the current flow started, that flow is closed and a new
    one begins. A flow therefore *continues* a session iff an earlier flow with the same Flow ID
      * lasted >= TIMEOUT_CUT_MIN_S (it filled, or nearly filled, its timeout window - a piece that
        was not cut by the timeout is usually much shorter), and
      * started at most FLOW_TIMEOUT_S + TIME_RESOLUTION_S before this flow.
    "An earlier long piece" rather than "the immediately preceding flow": with minute-resolution
    timestamps, a short tail flow (e.g. the FIN exchange) can tie with the next piece and be sorted
    before it, which would otherwise break the chain.
    The TCP flag counters (SYN/FIN/RST) cannot be used instead: in CIC-IDS2017 a SYN is counted in
    only ~6 % of TCP flows. Session id = '<Flow ID>#<n>'.
    """
    d = df[["Flow ID", "time", "Flow Duration"]].sort_values("time", kind="stable")
    fid = d["Flow ID"]
    long_start = d["time"].where(d["Flow Duration"] >= TIMEOUT_CUT_MIN_S * 1e6)
    last_long = long_start.groupby(fid, sort=False).shift().groupby(fid, sort=False).ffill()
    cont = ((d["time"] - last_long).dt.total_seconds() <= FLOW_TIMEOUT_S + TIME_RESOLUTION_S).fillna(False)
    n = (~cont).astype(np.int64).groupby(fid, sort=False).cumsum()
    sid = fid.astype(str) + "#" + n.astype(str)
    return sid.reindex(df.index)


def make_groups(df: pd.DataFrame, window_min: int = 1, sessions: pd.Series | None = None) -> pd.Series:
    """Group key = contiguous `window_min`-minute window of the capture in which a flow's
    SESSION starts (continuation pieces of a long connection stay with their first window, so a
    session can never be split between train and test). Example key: 'Wed 10:42'."""
    sessions = session_ids(df) if sessions is None else sessions
    window = df["time"].dt.floor(f"{window_min}min")
    first = window.groupby(sessions, sort=False).transform("min")
    return first.dt.strftime("%a %H:%M")


def group_split(groups: pd.Series, strat: pd.Series, seed: int = 42, n_folds: int = 20,
                train_folds: int = 14, val_folds: int = 3) -> pd.Series:
    """70/15/15 split of whole groups: StratifiedGroupKFold builds 20 folds of complete
    groups with similar attack-type mix; folds [0,14) -> train, [14,17) -> val, [17,20) -> test.
    Rows are never shuffled individually."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(groups), dtype=np.int16)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(groups)), strat, groups)):
        fold[te] = k
    split = np.where(fold < train_folds, "train",
                     np.where(fold < train_folds + val_folds, "val", "test"))
    return pd.Series(split, index=groups.index, name="split")


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _inf_to_nan(X):
    X = np.asarray(X, dtype=np.float64)
    return np.where(np.isinf(X), np.nan, X)


def make_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    """+/-Inf -> NaN -> median imputer -> signed log1p -> StandardScaler.
    Fitted on TRAIN ONLY (callers must only call .fit on the training frame)."""
    num = Pipeline([
        ("inf_to_nan", FunctionTransformer(_inf_to_nan, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("num", num, numeric_cols)], verbose_feature_names_out=False)
