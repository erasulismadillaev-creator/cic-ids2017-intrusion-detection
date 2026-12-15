"""Quantify the limitations stated in REPORT.md (run after notebooks 01-04) -> results/D_limitations_audit.json

1. burst sharing: test attacks with TRAIN flows of the same attack type within k minutes;
2. borderline sessions: how many test attacks are affected, and recall without them;
3. whether HGB and the MLP miss the same unseen-DDoS flows (S1, seed 42).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["Label", "y", "time", "split", "Flow ID", "Flow Duration"]
d = {s: pd.read_pickle(ROOT / f"data/processed/{s}.pkl")[COLS] for s in ("train", "val", "test", "s1")}
scores = {(m, k): pd.read_pickle(ROOT / f"results/scores/{m}_seed{k}.pkl") for m in ("HGB", "MLP") for k in (42, 1024, 2026)}


def alarm(model, seed, part):
    s = scores[(model, seed)]
    return np.asarray(s["scores"][part]) >= s["threshold"]


out = {}
minute = {s: d[s]["time"].dt.floor("min") for s in ("train", "test")}
gap = []
for lab, g in d["test"][d["test"].y == 1].groupby("Label"):
    tr = np.unique(minute["train"][d["train"].Label == lab].to_numpy())
    te = minute["test"][g.index].to_numpy()
    gap.append(np.array([np.abs(tr - t).min() / np.timedelta64(1, "m") for t in te]))
gap = np.concatenate(gap)
out["test attacks with same-type train flows within k min (%)"] = {k: round(100 * float((gap <= k).mean()), 1) for k in (1, 2, 5)}

b = pd.concat([x.assign(part=s, pos=np.arange(len(x))) for s, x in d.items()]).sort_values("time", kind="stable").reset_index(drop=True)
prev = b.groupby("Flow ID", sort=False)["split"].shift()
start = b["time"].where(b["Flow Duration"].between(60e6, 100e6, inclusive="left"))
last = start.groupby(b["Flow ID"], sort=False).shift().groupby(b["Flow ID"], sort=False).ffill()
b["border"] = prev.notna() & (prev != b["split"]) & ((b["time"] - last).dt.total_seconds() <= 180)
border = b[b.part == "test"].sort_values("pos")["border"].to_numpy()
y = d["test"].y.to_numpy() == 1
out["borderline test attacks"] = int((border & y).sum())
out["mean recall without borderline flows"] = {m: round(float(np.mean([alarm(m, k, "test")[y & ~border].mean() for k in (42, 1024, 2026)])), 4) for m in ("HGB", "MLP")}

a = d["s1"].y.to_numpy() == 1
h, m = ~alarm("HGB", 42, "s1")[a], ~alarm("MLP", 42, "s1")[a]
out["S1 DDoS missed by both / missed by either (seed 42)"] = round(float((h & m).sum() / (h | m).sum()), 3)

(ROOT / "results" / "D_limitations_audit.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
