# Network Intrusion Detection on CIC-IDS2017 under a Leakage-Free Protocol
### DLC — Deep Learning in Cybersecurity · Assignment 1 (25 pts) · Astana IT University 2026–2027

| Item | Details |
|---|---|
| **Group** | CS-2403 |
| **Team** | Ismadillaev Yerasyl · Nurislam Kuramys |
| **Dataset** | CIC-IDS2017 (Canadian Institute for Cybersecurity), `GeneratedLabelledFlows` / `TrafficLabelling`: 8 offline CSVs, Monday–Friday, 3 – 7 July 2017 |
| **Task** | Binary flow classification BENIGN vs ATTACK; the 14 attack types are kept for analysis |
| **Code** | `notebooks/01…04` (executed, with outputs) + `src/ids/` · repository `erasulismadillaev-creator/cic-ids2017-intrusion-detection` |
| **Hardware** | Apple M1 (8 cores), 8 GB RAM, macOS, **CPU only** · Python 3.15, PyTorch 2.15, scikit-learn 1.10, pandas 3.1 |

---

## Executive summary

**1. The raw data rewards shortcuts.** We ran a naive pipeline: all 78 flow features plus the destination port, duplicates kept, a random row split and gradient boosting. It reaches **PR-AUC 0.99984 with 247 errors on 254,767 test flows**. However, 23,920 of those test rows (9.4 %) are exact copies of training rows. In addition:

- 99.64 % of attacks come from one NAT address and go to one victim;
- a score that only knows *the attack share of the flow's capture minute* already reaches ROC-AUC 0.987.

**2. Our leakage-free protocol** works as follows:

- It removes 596,276 duplicate and 540 label-conflicting flows, leaving 2,233,927 clean flows.
- It drops all six identifier / time columns and three TCP-stack fingerprint features (`Init_Win_bytes_*`, `min_seg_size_forward`). Every column has a documented drop/keep decision (65 numeric features + protocol = 68 inputs).
- It holds out the whole **Friday-afternoon DDoS capture** as an unseen-attack scenario.
- It splits the remaining 2.02 M flows **70 / 15 / 15 by whole one-minute capture windows**, with long connections kept in the window where they started. An assert proves **zero shared windows and zero shared sessions**.
- Imputer and scaler are fitted on train only.

**3. Honest test results.** Mean ± std over seeds 42 / 1024 / 2026; thresholds are locked on validation at FPR ≤ 0.1 %.

| Model | PR-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR | Train (s) | Inference (ms / 1k flows) | Params |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8172 ± 0.0000 | 0.960 | 0.379 | 0.759 | 0.942 | 0.13 % | 48 | 0.03 | 69 |
| HistGradientBoosting | 0.9905 ± 0.0019 | 0.984 | 0.956 ± 0.002 | 0.984 | 0.996 | 0.13 % | 64 | 9.2 | 343 trees |
| **Residual MLP (PyTorch)** | **0.9910 ± 0.0012** | 0.985 | 0.957 ± 0.020 | 0.984 | 0.996 | 0.12 % | 205 | 1.0 | 80,577 |

- The MLP and gradient boosting are **tied** in quality, and both are far ahead of the linear model.
- HGB is more reproducible at the operating point: recall ±0.2 pp versus ±2.0 pp for the MLP.
- The MLP is ≈9× faster than HGB at inference.

**4. Regime shift.**

- **Unseen DDoS tool (S1):** recall drops to 63 % (HGB) / 61 % (MLP) / 11 % (LR).
- **Timing shift (S2, network 2× slower or faster):** the MLP is unaffected (recall 95.7 → 95.6 / 95.4 %). HGB loses 1.9 / 4.8 pp, mostly on slow DoS, Bot and PortScan. Timing augmentation recovers part of this loss.

**5. Error analysis.** Most errors are class overlap in flow-statistics space, not a misplaced boundary:

- missed attacks have only 41 % attack neighbours on average;
- missed DDoS flows are connection attempts the victim never answered;
- missed slowloris flows are the opening piece of the connection;
- missed Bot flows are bare keep-alives.

In addition, **43 % of HGB's false alarms are probably mislabelled traffic**: Bot C&C beacons from the infected hosts that continue after the labelled Bot capture ends, and are labelled BENIGN.

---

## 0. Reproducibility

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# data (not redistributed): CIC-IDS2017 -> "GeneratedLabelledFlows.zip" from https://www.unb.ca/cic/datasets/ids-2017.html
unzip GeneratedLabelledFlows.zip && mkdir -p data/raw/cicids2017 && mv TrafficLabelling/*.csv data/raw/cicids2017/
cd notebooks && for nb in 01 02 03 04; do jupyter nbconvert --to notebook --execute --inplace ${nb}_*.ipynb; done
python ../tools/make_screenshots.py --lab   # optional: regenerate screenshots/
```

- **Runtime on the M1 laptop:** notebook 01 ≈ 3.5 min, 02 ≈ 18 min, 03 ≈ 36 min, 04 ≈ 3.5 min.
- **Memory:** the full dataset (2.83 M labelled flows) takes 2.7 GB in memory as float64 and fits into 8 GB RAM. We therefore use the **full dataset**; no subsampling was needed for training or evaluation.
- **Hyper-parameter search:** to fit the compute budget, the search runs on a fixed-seed 30 % sample of whole training windows (Part B). It is always scored on the full validation split.
- **Seeds:** data split 42; models 42 / 1024 / 2026.

![JupyterLab with the executed MLP notebook](screenshots/LAB-03-mlp.png)

---

## Part A — Leakage-free data engineering & split audit (7 pts)

### A.1 Loading, shape and class counts (`notebooks/01`, A.1)

The eight CSVs contain 3,119,345 rows.

- 288,602 rows of the Thursday-morning file are completely empty and are dropped, leaving **2,830,743 labelled flows × (78 flow features + 6 identifiers + Label)**.
- Files are read as `cp1252`, because the Web-attack labels contain an en dash.
- Timestamps use a 12-hour clock without AM/PM; hours 1–7 are shifted by +12 h.

| Label | Flows | % | Label | Flows | % |
|---|---|---|---|---|---|
| BENIGN | 2,273,097 | 80.30 | Bot | 1,966 | 0.07 |
| DoS Hulk | 231,073 | 8.16 | Web Attack – Brute Force | 1,507 | 0.05 |
| PortScan | 158,930 | 5.61 | Web Attack – XSS | 652 | 0.02 |
| DDoS | 128,027 | 4.52 | Infiltration | 36 | 0.001 |
| DoS GoldenEye | 10,293 | 0.36 | Web Attack – SQL Injection | 21 | 0.001 |
| FTP-Patator | 7,938 | 0.28 | Heartbleed | 11 | 0.0004 |
| SSH-Patator | 5,897 | 0.21 | | | |
| DoS slowloris | 5,796 | 0.20 | **ATTACK total** | **557,646** | **19.70** |
| DoS Slowhttptest | 5,499 | 0.19 | imbalance | 1 : 4.1 | |

![Class counts and attack timeline](figures/A1_class_counts_attack_timeline.png)

Every attack type is a **short burst on one day**. This is the key fact behind both the leakage risks and the split design: a random row split places flows of the same burst in train and in test.

### A.2 Data-quality audit (exact counts)

| Check | Count |
|---|---|
| NaN cells | **1,358** (all in `Flow Bytes/s`) |
| +Inf / −Inf cells | **4,376** (`Flow Bytes/s` 1,509, `Flow Packets/s` 2,867) / 0 |
| constant columns | **8** (bulk-rate counters, `Bwd PSH/URG Flags`) |
| near-constant columns (top value > 99 %) | **4** (`Fwd URG Flags`, `RST`, `CWE`, `ECE Flag Count`) |
| identical duplicate column | **1** (`Fwd Header Length.1` = `Fwd Header Length`) |
| duplicate records (all columns incl. IDs and time) | 203 |
| duplicate flow-feature vectors | 596,546 |
| duplicate vector **with the same label** | **596,276** (21 %) |
| vectors with conflicting labels | 270 (carried by 82,865 rows) |
| rows with impossible negative durations / IATs / header lengths | 2,926 |

NaN and ±Inf come from a division by a zero flow duration in CICFlowMeter. They are converted to NaN and imputed with the **train median**. Negative values are CICFlowMeter artefacts and are kept: the signed `log1p` transform handles them. `-1` in `Init_Win_bytes_*` means "not observed".

### A.3 The naive pipeline is "too good to be true"

The naive setup uses all flow features plus `Destination Port`, keeps duplicates, makes a random stratified row split on a 30 % sample and trains HistGradientBoosting:

- **PR-AUC 0.999841, ROC-AUC 0.999958, 247 errors on 254,767 test flows**;
- **23,920 test rows (9.4 %) are exact copies of training rows**.

The model can read the victim's port, and flows of the same burst sit on both sides of the split. The rest of Part A removes the copies and the identifiers, and limits burst sharing to neighbouring minutes (see the limitation in A.7).

### A.4 Leakage audit of the identifier columns → all dropped

| Column | Rule | Share of ATTACK flows | Share of BENIGN flows |
|---|---|---|---|
| Source IP | == 172.16.0.1 (NAT of the attacker network) | **99.64 %** | 0.16 % |
| Destination IP | == 192.168.10.50 (main victim) | **99.64 %** | 1.25 % |
| Destination Port | == 80 | 68.7 % | 10.4 % |

**Time is just as revealing.** Using *the attack share of the flow's capture minute* as a score gives **ROC-AUC 0.9868**, so knowing only *when* a flow happened almost identifies attacks.

- **Dropped from the inputs:** `Flow ID`, `Source IP`, `Source Port`, `Destination IP`, `Destination Port` and `Timestamp` all describe *where and when*, not *how the flow behaves*.
- **Kept outside the feature matrix:** they are used only for grouping, auditing and error analysis.

### A.5 De-duplication and conflicting labels

Flows are sorted by time, and the first occurrence of every (vector, label) pair is kept. Vectors with conflicting labels are removed completely, because no model can separate them. This happens **before** splitting, so an identical vector can never be in both train and test.

Result: **2,233,927 clean flows**. PortScan shrinks from 158,930 to 1,851 unique flows (the scan repeats the same probe), and DoS Hulk loses 58,224 copies.

### A.6 Sessions and the held-out scenario

**`Flow ID` is not a session key.**

- 62.0 % of flows (82.8 % of attack flows) re-use a Flow ID seen earlier. The NAT in front of the attacker recycles source ports within seconds.
- CICFlowMeter cuts a long connection into several flows with the same Flow ID when its **120-s flow timeout** expires.
- We define a flow as a *continuation* of a session iff an **earlier flow with the same Flow ID lasted ≥ 100 s and started ≤ 180 s before it**. 180 s is the 120-s timeout plus the 60-s timestamp resolution: all captures except Monday have minute-resolution timestamps.
- We test against "an earlier long piece", not only the previous flow, because a short FIN tail in the same minute would otherwise break the chain.
- SYN/FIN flags cannot be used instead: a SYN is counted in only ≈6 % of TCP flows.
- Result: **161,526 continuation flows (7.2 %)**, 2,072,401 sessions (`src/ids/data.py: session_ids`).

**Held-out scenario S1:**

- The whole **Friday 15:30–17:02 capture** (LOIT DDoS + its benign background) is removed before splitting: 128,013 DDoS + 84,789 benign flows.
- 344 flows of sessions that started earlier are dropped from S1.
- No model sees this capture or the DDoS tool. Related DoS tools are in training.

### A.7 Session-aware, time-blocked 70 / 15 / 15 split with zero overlap

- **Group key** = the one-minute capture window in which a flow's *session* starts. Continuation pieces stay with their first window; this affects 7.70 % of flows, and none moves to another day.
- `StratifiedGroupKFold(20, shuffle, seed 42)`, stratified on the attack type, assigns **whole groups** to folds: folds 0–13 → train, 14–16 → val, 17–19 → test. Rows are never shuffled individually.
- The window length was chosen on the label mix only:

| Window | Groups | Rows train/val/test % | Attack share train/val/test | Attack types present (of 13) |
|---|---|---|---|---|
| **1 min** | 2,361 | 67.8 / 15.1 / 17.1 | 0.111 / 0.100 / 0.075 | 13 / 12 / 11 |
| 2 min | 1,184 | 70.3 / 14.0 / 15.7 | 0.116 / 0.039 / 0.102 | 13 / 11 / 12 |
| 5 min | 477 | 70.0 / 13.9 / 16.0 | 0.105 / 0.031 / 0.156 | 13 / 6 / 9 |
| 10 min | 242 | 67.4 / 18.6 / 14.1 | 0.069 / 0.275 / 0.041 | 11 / 10 / 7 |

| Split | Flows | Groups | Sessions | Attacks | Attack share |
|---|---|---|---|---|---|
| train | 1,370,726 (67.8 %) | 1,338 | 1,257,763 | 151,866 | 11.1 % |
| val | 304,868 (15.1 %) | 332 | 284,787 | 30,459 | 10.0 % |
| test | 345,187 (17.1 %) | 691 | 322,723 | 25,897 | 7.5 % |
| S1 (held-out) | 212,802 | 1 capture | 207,128 | 128,013 | 60.2 % |

**Proof of zero overlap.** For all six pairs (train/val/test/S1) the number of shared time windows **and** shared sessions is 0, and `assert` passes (`results/A_zero_overlap_proof.csv`, screenshot `A10-split.png`).

**Remaining limitation.** The session boundaries are inferred, because the timestamps have minute resolution.

- 404,208 consecutive flows of the same 5-tuple lie in different splits. Their median gap is 32 min, so they are new connections on a re-used port, not one connection.
- A stricter check finds **51,079 flows (2.29 %)** where a 60–100 s piece of the same 5-tuple started ≤ 180 s earlier in another split. These *could* be timeout cuts after an idle tail. The effect on the test results is negligible: only 54 of the 25,897 test attacks are borderline, and recall without them is 95.8 % (HGB) and 95.7 % (MLP).

**Main limitation: attack bursts still span the splits.** The split separates whole minutes and whole sessions, not whole bursts. Each attack type runs for a few minutes to a few hours on one day, so neighbouring minutes of the same burst can land in train and test: **99.6 % of test attacks have training flows of the same attack type within 2 minutes**. The test split therefore measures detection of *known tools in a known campaign*. Splitting by whole day would avoid this, but most attack types would then be missing from train. The S1 capture is the honest measure for an unseen campaign.

**Class-distribution shift between splits:**

| Attack type | train | val | test | % of train | % of test |
|---|---|---|---|---|---|
| DoS Hulk | 129,941 | 25,577 | 17,197 | 9.48 | 4.98 |
| DoS GoldenEye | 5,449 | 776 | 4,061 | 0.40 | **1.18** |
| FTP-Patator | 4,113 | 963 | 857 | 0.30 | 0.25 |
| DoS slowloris | 3,698 | 912 | 773 | 0.27 | 0.22 |
| DoS Slowhttptest | 2,838 | 1,020 | 1,370 | 0.21 | 0.40 |
| SSH-Patator | 2,238 | 510 | 471 | 0.16 | 0.14 |
| PortScan | 1,064 | 147 | 640 | 0.08 | 0.19 |
| Web Attack – Brute Force | 1,017 | 228 | 225 | 0.07 | 0.07 |
| Bot | 994 | 222 | 201 | 0.07 | 0.06 |
| Web Attack – XSS | 464 | 90 | 98 | 0.03 | 0.03 |
| Infiltration | 26 | 6 | 4 | 0.002 | 0.001 |
| Web Attack – SQL Injection | 13 | 8 | **0** | 0.001 | 0 |
| Heartbleed | 11 | **0** | **0** | 0.001 | 0 |

![Split class shift and windows](figures/A2_split_class_shift.png)

11 of 13 attack types occur in every split, but the mix inside the attack class shifts:

- test has fewer DoS Hulk flows and three times more GoldenEye;
- **Heartbleed** (11 flows) is a *single* TLS connection cut by the timeout, so all of it stays in train;
- **SQL injection** reaches val but not test.

This is reported rather than "fixed": moving single flows of one session into test would be exactly the leakage the protocol forbids.

**Feature drift.** Kolmogorov–Smirnov over the 65 kept features: max 0.054 train–val (`Fwd IAT Max`), max 0.062 train–test (`Idle Max`), median 0.034. The protocol-mix Jensen–Shannon divergence is ≤ 0.0006 bits. This is a small but real shift, concentrated in timing features.

### A.8 Feature audit on train only — every column documented

The full table is `results/A_feature_decisions.csv` (84 rows: column, decision, reason, train AUC).

| Decision | Columns | Reason |
|---|---|---|
| dropped (6) | Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp | identify where/when, not behaviour (A.4) |
| dropped (8) | Bwd PSH Flags, Bwd URG Flags, Fwd/Bwd Avg Bytes/Bulk, Packets/Bulk, Bulk Rate | constant on train |
| dropped (1) | Fwd Header Length.1 | exact duplicate |
| dropped (3) | Init_Win_bytes_forward, Init_Win_bytes_backward, min_seg_size_forward | TCP-stack / host fingerprint (below) |
| kept (65 + 1) | packet counts, sizes, IATs, active/idle times, flag counts, rates; Protocol one-hot | behavioural flow statistics |

**Fingerprint test (session/capture leakage inside the flow features).** For each attack type we take the most common value of a feature. We then compare the share of the attack's flows that carry this value with the share of benign flows that carry it.

- 97 % of DoS Hulk flows carry `Init_Win_bytes_backward` = 235, against 0.18 % of benign flows.
- 91 % of SSH-Patator flows carry 247.
- 29200, the Linux default of the Kali attacker, is the most common `Init_Win_bytes_forward` value in 8 of 10 attack types.

These values describe the **OS TCP stacks of the particular attacker and victim machines**, not the attack, so all three fields are dropped. Among the kept features **no single one exceeds the 0.95 univariate-AUC alarm line**; the strongest is `Fwd IAT Max` at 0.941.

![Univariate AUC of features on train](figures/A3_univariate_auc_train.png)

### A.9 Train-only preprocessing

The pipeline is a `ColumnTransformer` saved to `models/preprocessor.joblib` and **fitted on train only**:

- numeric columns: ±Inf → NaN → **median imputer** → signed `log1p` → **StandardScaler**;
- `Protocol`: one-hot (TCP / UDP / other).

Validation (mean −0.046 / std 0.977) and test (−0.045 / 1.002) deviate slightly from 0 / 1, which is the expected signature of a scaler that was not refit on them. The result is **68 model inputs**.

---

## Part B — Classical baselines & tuning (5 pts)

Both baselines use the same splits, the same preprocessor and the same threshold policy as the MLP. The policy is to **maximise recall subject to validation FPR ≤ 0.1 %**, i.e. at most one false alarm per 1,000 benign flows. The search runs on a fixed-seed sample of 30 % of the training windows (385,430 flows, 401 whole groups) and is scored on the full validation split. Final models are refit on the full training split.

**Logistic Regression** (`class_weight='balanced'`, L-BFGS). C was swept over 10⁻³ … 10⁴:

| C | 0.001 | 0.01 | 0.1 | 1 | **10** | 100 | 1000 | 10000 |
|---|---|---|---|---|---|---|---|---|
| val PR-AUC | 0.782 | 0.838 | 0.843 | 0.848 | **0.854** | 0.854 | 0.852 | 0.853 |

The optimum C = 10 lies inside the grid; above it the curve is flat (±0.003).

**HistGradientBoosting** (`class_weight='balanced'`, internal early stopping):

- **Stage 1:** factorial grid of learning rate {0.05, 0.1, 0.2} × max_depth {6, 12, None} × min_samples_leaf {20, 200} × L2 {0, 1} (36 fits, 397 s).
- **Stage 2:** every parameter whose optimum sat on the edge of its range was stepped one value further (leaf 1000, L2 = 10).
- **Selected:** lr 0.1, unlimited depth, leaf 200, L2 = 1, val PR-AUC 0.99292. The learning rate is interior. Both stage-2 steps score lower (0.99248 / 0.99241), so the optimum is not a grid-edge artefact.

![Baseline tuning](figures/B1_baseline_tuning.png)

**Final baselines on the full training split** (3 seeds; latency is the median of 5 batch predictions over the whole test split):

| | Train (s) | Inference (ms / 1k) | Threshold | Test PR-AUC | Recall | FPR |
|---|---|---|---|---|---|---|
| LogReg (deterministic) | 47.9 ± 0.5 | 0.031 | 0.986 | 0.8172 | 0.379 | 0.13 % |
| HGB seeds 42 / 1024 / 2026 | 77.6 / 62.6 / 53.2 | 11.7 / 7.0 / 8.8 | 0.72 / 0.75 / 0.76 | 0.9884 / 0.9920 / 0.9910 | 0.957 / 0.958 / 0.954 | 0.12–0.14 % |

**What the baselines rely on.** HGB permutation importance on validation ranks `Fwd Header Length` (Δ PR-AUC 0.049) first, then `Bwd Packet Length Mean` (0.011), `Fwd IAT Min` and `Bwd Header Length`. These are behaviour statistics, not identifiers. The largest LR coefficients are on correlated timing and size features with opposite signs (`Idle Min` −40, `Packet Length Variance` −38), which shows that the linear model fights collinearity.

![Baseline importance](figures/B2_baseline_importance.png)

---

## Part C — PyTorch MLP: design, imbalance handling and calibration (7 pts)

### C.1 Architecture (`src/ids/mlp.py`, custom `nn.Module`, 80,577 parameters)

`Linear(68→128) → BatchNorm1d → GELU → Dropout(0.2)` → **2 pre-activation residual blocks** `x + Dropout(Linear(Dropout(GELU(LN(Linear(GELU(LN(x))))))))` → `LayerNorm → Linear(128→32) → GELU → Dropout → Linear(32→1)`.

This gives 6 hidden linear layers with GELU, both BatchNorm1d and LayerNorm, and Dropout. We justify and ablate two explicit choices:

1. **Residual connections.** The identity path keeps gradients well-conditioned. It lets the network start close to a shallow model and refine it, which helps with heavy-tailed flow statistics.
2. **Cosine-annealing learning rate.** Large steps early and small steps late give smoother late epochs, which suits early stopping.

**Imbalance:** `BCEWithLogitsLoss(pos_weight = n_neg/n_pos = 8.03)`, computed on train only; **focal loss** (γ = 2, same class weight) is a tuning option.
**Optimiser:** AdamW.
**Early stopping:** on validation PR-AUC, patience 6, restoring the **best-epoch checkpoint**.

### C.2 Tuning on validation PR-AUC (seed 42, 24 runs, 15 min)

The grid is lr {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1} × weight decay {1e-4, 1e-2} × loss {weighted BCE, focal}. **Selected: lr 1e-2, weight decay 1e-2, weighted BCE** (val PR-AUC 0.99005).

- The learning rate is interior. At 3e-2 all four runs are worse. At 1e-1 two runs collapse (PR-AUC 0.100 = predicting the prior, and 0.819). At 3e-4 every run is still improving at the 15-epoch cap.
- The nine best configurations lie within 0.001, about the seed-to-seed spread.
- Weighted BCE beats focal loss at 4 of 6 learning rates: with ≈10 % attacks and a class weight, focusing on hard examples gives nothing extra.

![MLP tuning](figures/C1_mlp_tuning.png)

### C.3 Final training × 3 seeds and learning curves

| Seed | Best epoch / run | Val PR-AUC | Threshold | Train (s) | Test PR-AUC | Test recall | Test FPR |
|---|---|---|---|---|---|---|---|
| 42 | 21 / 27 | 0.99793 | 0.941 | 233 | 0.9914 | 0.967 | 0.117 % |
| 1024 | 23 / 29 | 0.99798 | 0.946 | 245 | 0.9919 | 0.970 | 0.118 % |
| 2026 | 10 / 16 | 0.99707 | 0.939 | 137 | 0.9897 | 0.934 | 0.132 % |

![Learning curves](figures/C2_mlp_learning_curves.png)

- **Training loss** falls smoothly (≈0.10 → 0.023).
- **Validation loss** is noisy (spike to 0.147 at epoch 4, seed 2026) and reaches its minimum together with the validation PR-AUC peak.
- **After the peak** validation PR-AUC stops improving while training loss keeps falling. Early stopping cuts this off and restores the best epoch (dotted line).
- **Seed 2026** stopped at epoch 10 and is 3.5 pp worse in recall. The MLP's ranking is stable (PR-AUC ±0.001), but its operating point is not.

### C.4 Ablation (seed 42, full train, validation)

| Variant | Val PR-AUC | Recall @ FPR ≤ 0.1 % | Best epoch |
|---|---|---|---|
| **final (residual + cosine + class weight + dropout)** | 0.99793 | 0.9684 | 21 |
| no residual connections | 0.99746 | 0.9628 | 16 |
| constant LR (no cosine) | 0.99730 | 0.9628 | 13 |
| no class weighting (pos_weight = 1) | 0.99764 | 0.9625 | 17 |
| no dropout | 0.99806 | 0.9685 | 17 |

Removing the residual connections, the cosine schedule or the class weight each costs ≈0.6 pp recall at the operating point, and each variant plateaus earlier. Removing dropout changes nothing measurable: with 1.37 M flows and 80k parameters the network is not over-fitting, so dropout is kept only as a cheap safeguard. Each effect is about one seed-to-seed standard deviation (≈0.0005 PR-AUC). The design choices help modestly and consistently; the representation matters more.

### C.5 Operating threshold — swept on validation, then locked

**Policy:** maximise recall subject to validation FPR ≤ 0.1 %. The validation split has 274k benign flows; a 1 % budget would mean ≈2,700 false alarms for 2.5 pp more recall.

| Operating point (val, seed 42) | Threshold | Precision | Recall | FPR | False alarms | Missed attacks |
|---|---|---|---|---|---|---|
| **selected: max recall s.t. FPR ≤ 0.1 %** | **0.941** | 0.992 | 0.968 | 0.083 % | **229** | 963 |
| F1-optimal | 0.698 | 0.984 | 0.985 | 0.176 % | 482 | 454 |
| naive 0.5 | 0.500 | 0.973 | 0.989 | 0.308 % | 844 | 324 |
| FPR budget 1 % | 0.216 | 0.919 | 0.994 | ≈1 % | 2,666 | 197 |

![Threshold selection](figures/C3_threshold_selection.png)

The threshold is locked and is never re-tuned on test or shift data. The same policy is used for LR and HGB.

---

## Part D — Multi-seed benchmark, regime shift and error analysis (6 pts)

### D.1 Multi-seed evaluation (held-out test, mean ± std, seeds 42 / 1024 / 2026)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR @ val-thr | Train (s) | Inference (ms / 1k) | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|
| LogReg | 0.8172 ± 0.0000 | 0.9770 ± 0.0000 | 0.9598 ± 0.0000 | 0.3785 ± 0.0000 | 0.7588 ± 0.0000 | 0.9424 ± 0.0000 | 0.0013 ± 0.0000 | 47.9 ± 0.5 | 0.031 ± 0.000 | 69 |
| HGB | 0.9905 ± 0.0019 | 0.9987 ± 0.0003 | 0.9841 ± 0.0015 | 0.9561 ± 0.0020 | 0.9837 ± 0.0006 | 0.9955 ± 0.0002 | 0.0013 ± 0.0001 | 64.5 ± 12.3 | 9.19 ± 2.36 | 343 trees / 10,633 leaves |
| **MLP** | **0.9910 ± 0.0012** | 0.9986 ± 0.0003 | 0.9845 ± 0.0014 | 0.9572 ± 0.0200 | 0.9841 ± 0.0059 | 0.9956 ± 0.0016 | 0.0012 ± 0.0001 | 205.0 ± 59.6 | 1.01 ± 0.01 | **80,577** |

L-BFGS logistic regression is deterministic, so its std is 0 by construction.

![Multi-seed benchmark](figures/D1_multiseed_benchmark.png)

- **MLP vs HGB:** tied on every quality metric, with the differences well inside one std.
- **Stability:** HGB is more stable at the operating point (recall std 0.002 vs 0.020).
- **Cost:** the MLP costs ≈3× more training time on CPU but is ≈9× cheaper at inference.
- **LR:** ranks flows reasonably (ROC-AUC 0.977) but finds only 38 % of attacks at the strict budget.

**Base-rate check (Bayes).** At the test prevalence of 7.5 %, alerts are 96–98 % precise. If only 1 flow in 1,000 were malicious, 56 % of HGB/MLP alerts and 77 % of LR alerts would be false. Flow-level detection is a triage signal.

### D.2 Regime-shift stress test

- **S1 — unseen attack scenario:** the held-out Friday-afternoon LOIT DDoS capture (A.6).
- **S2 — perturbed timing:** the test flows as seen on a **2× slower** network (durations, IATs, active/idle times ×2, per-second rates ÷2) or a **2× faster** one (×0.5). Packet counts and sizes are unchanged.

| Model | PR-AUC test | PR-AUC S1 | PR-AUC S2 slow | PR-AUC S2 fast | Recall test | **Recall S1 (unseen DDoS)** | Recall S2 slow | Recall S2 fast | FPR S1 | FPR S2 slow / fast |
|---|---|---|---|---|---|---|---|---|---|---|
| LogReg | 0.817 | 0.942 | 0.824 | 0.810 | 0.379 | **0.105** | 0.410 | 0.347 | 0.45 % | 0.14 / 0.12 % |
| HGB | 0.991 | 0.956 | 0.989 | 0.981 | 0.956 | **0.628** | 0.937 | 0.908 | 0.27 % | 0.18 / 0.09 % |
| MLP | 0.991 | 0.924 | 0.991 | 0.990 | 0.957 | **0.613** | 0.956 | 0.954 | 0.13 % | 0.13 / 0.15 % |

![Regime shift](figures/D3_regime_shift.png)

**S1, unseen DDoS tool:** HGB and the MLP lose about a third of their recall, LR almost three quarters. At the locked thresholds HGB and the MLP miss 37–39 % of the new tool, while the FPR on the capture's benign traffic stays ≤ 0.45 %. S1 PR-AUC must not be compared directly with the test value: PR-AUC depends on prevalence, and S1 is 60 % attacks against 7.5 % in test. Recall and FPR at the locked threshold are the comparable numbers. PR-AUC drops most for the MLP (0.991 → 0.924, ±0.031 over seeds) and least for HGB (→ 0.956).

**S2, timing shift:** the **MLP degrades most gracefully**: PR-AUC 0.991 → 0.991 / 0.990 and recall −0.1 / −0.3 pp. HGB loses 1.9 / 4.8 pp of recall, concentrated on timing-defined attacks (seed 42):

| HGB recall | test | slower | faster | | MLP recall | test | slower | faster |
|---|---|---|---|---|---|---|---|---|
| DoS Slowhttptest | 0.83 | **0.33** | **0.36** | | DoS Slowhttptest | 0.97 | 0.91 | 0.97 |
| Bot | 0.82 | 0.60 | 0.56 | | Bot | 0.62 | 0.58 | 0.82 |
| DoS slowloris | 0.73 | 0.53 | 0.74 | | DoS slowloris | 0.82 | 0.82 | 0.82 |
| PortScan | 0.99 | 0.99 | **0.82** | | PortScan | 0.99 | 0.99 | 0.99 |
| DoS GoldenEye | 0.92 | 0.95 | 0.82 | | SSH-Patator | 0.97 | 0.97 | 0.90 |

The trees rely on axis-aligned splits on exact durations and inter-arrival times, and a ×2 rescaling moves flows across those split points. After `log1p`, the same rescaling is roughly a constant shift of each timing input, which the MLP's smooth function absorbs.

**Mitigation probe.** HGB was retrained with 30 % extra training flows whose timing was rescaled by ×1.5 or ×1/1.5. These factors are deliberately different from the S2 factors.

- Recall on the slower network rises 92.4 → 94.3 %, on the faster one 90.7 → 91.7 %.
- The S2 FPRs drop (0.20 → 0.11 %, 0.11 → 0.07 %).
- Test PR-AUC improves slightly (0.9884 → 0.9911).
- S1 is unchanged (63 %): augmentation helps against the shift it simulates, not against a new tool.

### D.3 Error analysis

**Confusion matrices and per-type detection** (test, seed 42, locked thresholds):

![Confusion matrices](figures/D4_confusion_matrices.png)

| Attack type (test n) | LR | HGB | MLP |
|---|---|---|---|
| DoS Hulk (17,197) | 0.47 | 0.99 | 0.98 |
| DoS GoldenEye (4,061) | 0.29 | 0.92 | **0.95** |
| DoS Slowhttptest (1,370) | 0.18 | 0.83 | **0.97** |
| FTP-Patator (857) | 0.00 | 1.00 | 1.00 |
| DoS slowloris (773) | 0.30 | 0.73 | **0.82** |
| PortScan (640) | 0.08 | 0.99 | 0.99 |
| SSH-Patator (471) | 0.00 | 0.97 | 0.97 |
| Web Attack – Brute Force (225) | 0.00 | 0.92 | 0.92 |
| Bot (201) | 0.00 | **0.82** | 0.62 |
| Web Attack – XSS (98) | 0.00 | 0.98 | 0.97 |
| Infiltration (4) | 0.00 | 0.50 | 0.00 |
| BENIGN (319,290) → FPR | 0.13 % | 0.14 % | 0.12 % |

**Feature geometry.** For a 40k test sample (all errors included) we found the 10 nearest training flows in the standardised input space and measured the share that are attacks. For HGB:

| Outcome | Mean share of attack neighbours | Median |
|---|---|---|
| true positives | 90 % | 100 % |
| **missed attacks (FN)** | **41 %** | 20 % |
| **false alarms (FP)** | **55 %** | 60 % |
| true negatives | 0.3 % | 0 % |

![Error geometry](figures/D6_error_geometry_pca.png)

Errors live where the classes **overlap** in flow-statistics space. With 89 % benign training flows and an FPR ≤ 0.1 % constraint, a model must resolve that overlap in favour of BENIGN.

#### Case 1 — rare / low-support attacks missed as BENIGN

- **Bot** (994 training flows, 0.07 % of train). HGB misses 37 of 201 flows, the MLP 77.
  - The flows HGB misses are **one tiny packet each way within 25 µs**: bare TCP keep-alives with no C&C content.
  - The detected Bot flows are 4 + 3-packet HTTP polls.
  - 98 % of the missed flows' training neighbours are benign, so they are indistinguishable from benign keep-alives.
- **DoS slowloris** (3,698 training flows). HGB misses 212 of 773, the MLP 142.
  - Missed flows are the **opening 0.5-s piece** of a connection: 4 + 2 packets and a 231-byte partial HTTP header, which looks like an ordinary request.
  - The detected flows are the ≈100-s pieces in which the tool dribbles 8-byte header lines.
  - Only 0.3 % of the missed flows' neighbours are slowloris: the attack is only visible in its later, *slow* pieces.
- **Infiltration** (26 training flows, 4 in test). HGB finds 2, the MLP none. These are ≈1-min interactive sessions without a distinctive size or rate. With four test flows, every flow moves recall by 25 pp, so this estimate is unreliable by nature.

#### Case 2 — benign traffic that raises false alarms

HGB raises 444 false alarms on 319,290 benign test flows (FPR 0.14 %), the MLP 373. They are **not** one high-volume benign burst: HGB's alarms fall into 178 different one-minute windows, and the ten busiest windows hold only 16 % of them (MLP: 172 windows, 20 %). Two groups explain them.

1. **Probable label noise: 192 of 444 HGB alarms (43 %).**
    - All 192 go from one of the five Bot-infected hosts (192.168.10.5 / 8 / 9 / 14 / 15) to the **Bot C&C server 205.174.165.73:8080**. This is the same host pair the labelled Bot traffic uses.
    - The `Bot` label stops when the Friday-morning capture file ends (12:59). The infected hosts keep beaconing in the afternoon file, where the same traffic is labelled BENIGN: 197 test flows, plus 330 in train.
    - The nearest training neighbours of these flows are Bot flows, so these alarms are most likely correct detections of mislabelled traffic. This is consistent with the labelling problems reported for CIC-IDS2017 by Engelen et al. (2021).
    - Counted as Bot, HGB's test FPR would be **0.079 %** instead of 0.139 %.
    - The MLP flags only 12 of them: it evidently learned the 330 mislabelled training flows as benign, while HGB keeps treating the pattern as Bot. Part of the MLP's apparent FPR advantage on this test set therefore comes from fitting label noise.
2. **Unanswered or abandoned connections.**
    - The typical HGB alarm lasts ≈1 s, with 3 forward and 1 backward packet and **no payload**.
    - The non-C&C alarms go mostly to HTTPS (443) and HTTP (80), and their nearest training neighbours are DoS Hulk and Slowhttptest flows.
    - In flow statistics, a failed benign connection is the same object as a half-open DoS connection.
    - The MLP's alarms are even more concentrated on HTTPS (67 % of its alarms vs 25 % of benign traffic).

#### Case 3 — the MLP and the trees disagree

HGB and the MLP disagree on 1,254 test flows (0.36 %). The most disputed type is **DoS GoldenEye**: 176 flows are detected only by the MLP and 29 only by HGB. GoldenEye is 0.40 % of train but 1.18 % of test.

- **Not ambiguous:** 99.7 % of the 176 MLP-only flows' training neighbours are GoldenEye.
- **What they are:** 8-s connections with 2 forward packets, no answer and no payload.
- **How HGB scores them:** their median gets 0.005 from HGB. With zero payload and no response, such a flow most likely lands in tree leaves dominated by benign half-open connections. The trees decide on a few features, while the MLP reflects proximity in all 68 dimensions.

A **response probe** along the straight line from the median benign training flow to the median MLP-only GoldenEye flow shows the two decision functions:

- the MLP rises smoothly (largest step 0.07) and crosses its threshold at α = 0.50;
- HGB moves in 13 discrete jumps (largest 0.22) and never reaches its threshold.

The 167 GoldenEye flows missed by both models have only 1.9 % attack neighbours: genuine overlap.

![Disagreement probe](figures/D7_model_disagreement_probe.png)

#### Case 4 — the unseen DDoS tool through the same lens

- **Detected DDoS flows** have 59 % attack neighbours; their nearest training flow is PortScan or DoS Hulk.
- **Missed DDoS flows** have 15 %, and for **77 % of them the single nearest training flow is benign**.
- **What the missed flows are:** ≈6-s attempts with 5 forward packets and **no backward packet**, which the overloaded victim never answered. Such a flow carries no attack content in its statistics.
- **What the detected flows are:** the server's ≈2.3 kB answers, which resemble DoS Hulk.
- **Same flows for both models:** HGB and the MLP fail on almost the same flows: 98.9 % of all DDoS flows missed by either model are missed by both (seed 42). The limit is the per-flow representation, not the model.

---

## Discussion, limitations and future work

* **The protocol is the main contribution.** The naive pipeline reports PR-AUC 0.99984. Our protocol removes duplicates, identifiers, fingerprints and shared sessions / minutes. It still gives a high PR-AUC of 0.991, with 95.6–95.7 % recall at a 0.1 % false-alarm budget. Generalisation to a new attack tool is far lower (61–63 % recall).
* **The MLP vs trees question has no single winner.**
  - In-distribution, the two are tied.
  - The MLP degrades more gracefully under a rate shift and is 9× cheaper at inference.
  - HGB is more reproducible across seeds, slightly better on the unseen DDoS ranking, and much cheaper to train.
* **Limitations:**
  - Bursts of the same attack span train and test at minute level, so in-distribution scores are optimistic for new campaigns (A.7).
  - The session rule and the split were revised several times after full runs, because leakage checks on earlier versions failed. Test scores of those versions were visible, so the test split is not perfectly untouched. No hyper-parameter or threshold was chosen on test.
  - Session boundaries are inferred from minute-resolution timestamps; 2.29 % of flows are borderline (A.7).
  - Heartbleed and SQL injection cannot be evaluated on test.
  - Labels contain noise (Case 2).
  - Only HGB was retrained for the mitigation probe.
  - Inference latency is batch CPU latency on one laptop.
* **Future work:**
  - session- or host-level aggregation (detecting unanswered connection floods);
  - corrected labels (Engelen et al., 2021);
  - multi-class training for rare families;
  - rate-invariant features or per-network threshold calibration;
  - a second dataset (e.g. CSE-CIC-IDS2018) for a cross-dataset test.

## Screenshots

All screenshots were captured from the executed notebooks on our machine (`tools/make_screenshots.py`, headless Chrome) and are stored in `screenshots/`. Each shows a notebook cell with its code and output.

| Topic | Files |
|---|---|
| Environment / hardware, loading, class counts | `A1-env.png`, `A2-load.png`, `A3-classes.png` |
| Data quality, naive pipeline, identifier leakage, de-duplication | `A4-quality.png`, `A5-naive.png`, `A6-ids.png`, `A7-dedup.png` |
| Sessions, window choice, split + zero-overlap proof, class shift | `A8-heldout.png`, `A9-window.png`, `A10-split.png`, `A11-shift.png` |
| Fingerprint audit, feature decisions, drift, train-only preprocessing | `A12-fingerprint.png`, `A13-decisions.png`, `A14-drift.png`, `A15-prep.png` |
| Baseline tuning / final runs / importance | `B2-lr-grid.png`, `B3-hgb-grid.png`, `B4-final.png`, `B5-importance.png` |
| MLP architecture / grid / training logs / curves / ablation / threshold | `C1-arch.png` … `C6-threshold.png` |
| Benchmark table, base rate, shift, confusion matrices | `D2-table.png`, `D3-baserate.png`, `D4-shift.png`, `D4b-shift-attack.png`, `D5-cm.png` |
| Error geometry, cases 1–4, mitigation | `D6-geometry.png`, `D7-case1.png` … `D10-case4.png`, `D11-mitigation.png` |
| JupyterLab UI | `LAB-03-mlp.png`, `LAB-04-benchmark.png` |

![Benchmark table (notebook screenshot)](screenshots/D2-table.png)

## References

1. I. Sharafaldin, A. Habibi Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018. Dataset: CIC-IDS2017, Canadian Institute for Cybersecurity, University of New Brunswick.
2. G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE S&P Workshops (WTMC) 2021.
3. D. Arp et al. *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022.
4. S. Kaufman, S. Rosset, C. Perlich. *Leakage in Data Mining: Formulation, Detection, and Avoidance.* ACM TKDD 2012.
5. K. He et al. *Identity Mappings in Deep Residual Networks.* ECCV 2016.
6. I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR 2017; *Decoupled Weight Decay Regularization.* ICLR 2019.
7. T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017.
8. S. Ioffe, C. Szegedy. *Batch Normalization.* ICML 2015; J. L. Ba et al. *Layer Normalization.* 2016; N. Srivastava et al. *Dropout.* JMLR 2014; D. Hendrycks, K. Gimpel. *GELU.* 2016.
9. F. Pedregosa et al. *Scikit-learn.* JMLR 2011; A. Paszke et al. *PyTorch.* NeurIPS 2019.

## Generative-AI disclosure

In line with the course policy, we disclose that this project was developed with the help of **Claude (Anthropic)**, an AI coding assistant. It was used to:

- propose the experimental design (split rule, grids, stress tests, error cases);
- write and run the code in `src/` and `notebooks/`;
- generate figures and screenshots;
- draft this report and the defence notes.

Every number in this report was produced by executing the notebooks (and `tools/audit_limitations.py`) in this repository on our own laptop; the outputs are saved in the notebooks and in `results/`. The team is responsible for the submitted work. Each member must be able to explain every step during the individual defence.

## Team

Group **CS-2403**: **Ismadillaev Yerasyl**, **Nurislam Kuramys**.
