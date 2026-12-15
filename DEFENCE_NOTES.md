# Defence notes — likely questions and short answers (English)

Numbers refer to `REPORT.md` and the executed notebooks. Every member must be able to answer every question (individual defence).

## Data and leakage (Part A)

**Q: Describe the dataset.**
CIC-IDS2017, the offline CSVs of `GeneratedLabelledFlows` (8 files, Monday–Friday, 3–7 July 2017).
- After dropping 288,602 empty rows there are 2,830,743 labelled flows. Each has 78 CICFlowMeter features, 6 identifier columns (Flow ID, IPs, ports, Timestamp) and a Label.
- 80.3 % of flows are BENIGN; 14 attack types make up the remaining 19.7 %. The largest are DoS Hulk, PortScan and DDoS; the smallest are Heartbleed (11), SQL injection (21) and Infiltration (36).
- The task is binary (benign vs attack); the attack types are used for analysis.

**Q: What data-quality problems did you find?**
- 1,358 NaN and 4,376 +Inf cells, only in `Flow Bytes/s` / `Flow Packets/s` (division by zero duration).
- 8 constant columns, 4 near-constant columns, and 1 duplicated column (`Fwd Header Length.1`).
- 2,926 rows with impossible negative values.
- 596,276 duplicate (vector, label) rows (21 %), and 270 vectors with conflicting labels.

We handle them as follows: Inf → NaN → train-median imputation; constant and duplicate columns are dropped; duplicates and conflicting vectors are removed **before** splitting; negative values go through a signed `log1p`.

**Q: Why don't you trust the naive 0.9998 PR-AUC?**
The naive pipeline uses all columns including the port, a random row split and keeps duplicates. 9.4 % of its test rows are exact copies of training rows. Flows of the same attack burst are on both sides of the split. Identifiers almost give the answer away: 99.64 % of attacks come from 172.16.0.1 (the NAT of the attacker network) and go to 192.168.10.50. Even the capture minute alone gives AUC 0.987. The model learns the lab and the schedule, not attack behaviour.

**Q: Which features did you drop and why?**
18 columns in total:
- **6 identifiers** (Flow ID, Source/Destination IP and port, Timestamp): they describe where and when, not behaviour;
- **8 columns** that are constant on train;
- **1 exact duplicate column**;
- **3 TCP-stack fingerprints:** `Init_Win_bytes_forward/backward` and `min_seg_size_forward`. For example, 97 % of DoS Hulk flows have backward window 235, versus 0.18 % of benign flows. That value identifies the victim server's operating system, not the attack.

We kept 65 behavioural statistics plus the protocol (one-hot), giving 68 inputs. No kept feature has a univariate AUC above 0.95; the maximum is `Fwd IAT Max` at 0.941. Every column's decision is in `results/A_feature_decisions.csv`.

**Q: What is your session / group key, and why not Flow ID?**
- **Why not Flow ID:** it is re-used. 62 % of flows (83 % of attacks) re-use an earlier Flow ID, because the NAT recycles source ports.
- **Sessions:** CICFlowMeter cuts a long connection into pieces after its 120-s timeout. A flow continues a session if an earlier flow with the same 5-tuple lasted ≥ 100 s and started ≤ 180 s before (120 s timeout + 60 s timestamp resolution). This gives 7.2 % continuation flows and 2.07 M sessions.
- **Group key:** the one-minute capture window in which the session starts.
- **Split:** `StratifiedGroupKFold` with 20 folds assigns whole windows: 14 folds → train, 3 → val, 3 → test.
- **Proof:** an assert shows 0 shared windows and 0 shared sessions for all 6 pairs (train/val/test/S1).

**Q: Why 1-minute windows and not whole days?**
Every attack type happens on one day only. A day split would put entire attack types only in test, so the models could not learn them. One-minute windows let every type except Heartbleed and SQL injection appear in train, val and test. Longer windows (5 or 10 min) leave validation with only 6 attack types, or push its attack share to 27 %. We compared 1 / 2 / 5 / 10 minutes on the label mix only, never on model scores.

**Q: Is the split really leakage-free?**
- **Guaranteed:** no shared windows, no shared sessions under our rule, no duplicate vectors, no identifier inputs.
- **Main limitation:** bursts still span the splits. We separate minutes and sessions, not whole bursts: 99.6 % of test attacks have training flows of the same type within 2 minutes. The test split measures known tools in a known campaign; S1 measures an unseen one. A day split would remove most attack types from train.
- **Smaller limitation:** timestamps have only minute resolution, so session boundaries are inferred. 2.29 % of flows are borderline, but only 54 of them are test attacks; recall without them is unchanged (95.8 % / 95.7 %).
- **Separate unseen scenario:** S1, the whole Friday-afternoon DDoS capture, is held out completely.

**Q: How do the class distributions shift between splits?**
- The attack share is 11.1 % / 10.0 % / 7.5 % (train / val / test).
- Test has fewer DoS Hulk flows (5.0 % vs 9.5 %) and more GoldenEye (1.2 % vs 0.4 %), Slowhttptest and PortScan.
- Heartbleed (one TLS connection, 11 flows) stays in train only; SQL injection has 13 / 8 / 0 flows; Infiltration 26 / 6 / 4.
- Feature drift is small: max KS 0.062, protocol-mix JS ≤ 0.0006 bits.

**Q: How do you avoid leakage in preprocessing?**
The imputer (median), the signed log1p, the StandardScaler and the protocol one-hot are fitted **on train only** and saved in `models/preprocessor.joblib`. Train has exactly mean 0 / std 1; val (−0.046 / 0.977) and test (−0.045 / 1.002) do not, which shows the scaler was not refit on them. Hyperparameters and thresholds come from validation only. Be honest if asked: we revised the split rule several times after full runs, because leakage checks failed, so we had seen test scores of earlier versions.

## Models (Parts B, C)

**Q: Why PR-AUC as the primary metric?**
Attacks are a minority (7.5 % of test). ROC-AUC is dominated by the huge number of easy benign flows: LR has ROC-AUC 0.977 but finds only 38 % of attacks at our budget. PR-AUC measures ranking quality where it matters, among the alerts.

**Q: How did you tune the baselines?**
- **LR:** C ∈ 10⁻³ … 10⁴; best C = 10 (val PR-AUC 0.854), flat above it.
- **HGB:** lr {0.05, 0.1, 0.2} × depth {6, 12, None} × leaf {20, 200} × L2 {0, 1}, then a second stage one step beyond every edge optimum (leaf 1000, L2 10). Selected: lr 0.1, unlimited depth, leaf 200, L2 1 (val 0.99292). The stage-2 points were worse, so the optimum is not an edge artefact.
- **Search setup:** both searches ran on a 30 % sample of whole training windows (for compute) and were scored on the full validation split. Final models were refit on the full train split.

**Q: Describe your MLP.**
- **Layers:** `Linear(68→128) + BatchNorm1d + GELU + Dropout`, then 2 pre-activation residual blocks (LayerNorm → Linear → GELU → Dropout → LayerNorm → Linear, plus the identity), then a head `LayerNorm → Linear(128→32) → GELU → Dropout → Linear(32→1)`.
- **Size:** 80,577 trainable parameters.
- **Explicit choices:** residual connections (stable gradients, start close to a shallow model) and a cosine-annealing learning rate.
- **Ablation:** each choice is worth ≈0.6 pp recall at the operating point.

**Q: How do you handle class imbalance?**
- `BCEWithLogitsLoss(pos_weight = n_neg/n_pos = 8.03)`, computed on train only. Focal loss (γ = 2) was a tuning option; weighted BCE won at 4 of 6 learning rates.
- Without the class weight, val recall at the operating point drops by 0.6 pp.
- The threshold policy is a second imbalance control.

**Q: How did you tune lr and weight decay? Is the optimum at the grid edge?**
- **Grid:** lr {3e-4 … 1e-1} × wd {1e-4, 1e-2} × {BCE, focal}, 24 runs; best lr 1e-2, wd 1e-2, weighted BCE.
- **Not at the edge:** at 3e-2 all runs are worse, and at 1e-1 two runs collapse (PR-AUC 0.10 = predicting the prior).
- **Flat optimum:** the top-9 configurations are within 0.001.

**Q: How does early stopping work?**
After every epoch we compute validation PR-AUC. If it does not improve for 6 epochs we stop and **restore the best-epoch weights**. The best epochs were 21 / 23 / 10 for the three seeds. The learning curves show training loss still falling while validation PR-AUC has plateaued.

**Q: Why this threshold and not 0.5?**
- **Policy:** sweep thresholds on validation, maximise recall subject to FPR ≤ 0.1 % (at most 1 false alarm per 1,000 benign flows), then lock the threshold.
- **MLP seed 42:** threshold 0.941 → val recall 96.8 %, 229 false alarms.
- **Alternatives:** 0.5 would give 98.9 % recall with 844 alarms (3.7×); a 1 % budget 99.4 % with 2,666 alarms.
- **Why it matters:** the base rate of attacks in real networks is far lower than in the dataset (precision drops to ≈44 % at 0.1 % prevalence), so false alarms are the bottleneck.

## Results (Part D)

**Q: Which model is best?**
- **In distribution:** MLP and HGB are **tied**. PR-AUC 0.9910 ± 0.0012 vs 0.9905 ± 0.0019, recall 95.7 % vs 95.6 %, FPR 0.12–0.13 %.
- **HGB's advantage:** more stable across seeds (recall std 0.2 vs 2.0 pp) and faster to train (64 s vs 205 s).
- **MLP's advantage:** ≈9× faster at inference (1.0 vs 9.2 ms per 1k flows) and much more robust to timing shift.
- **LR:** PR-AUC 0.817, recall 38 %.

**Q: Why is the MLP less stable across seeds?**
Seed 2026 stopped early (best epoch 10) and at its locked threshold it detects about 3.5 pp fewer attacks (recall 93.4 % vs 96.7 / 97.0 %). Its PR-AUC (ranking) is almost the same (0.990 vs 0.991–0.992). The instability lies at the strict operating point, where a few hundred borderline flows decide recall.

**Q: How did you test regime shift, and what happened?**
- **S1 — unseen DDoS capture**, held out before splitting.
  - Recall drops to 63 % (HGB) / 61 % (MLP) / 11 % (LR); FPR stays ≤ 0.45 %.
  - Missed DDoS flows are attempts the overloaded server never answered: no backward packets, and the nearest training flow is benign for 77 % of them.
- **S2 — 2× slower / faster network** (timing features rescaled).
  - The MLP barely moves: recall −0.1 / −0.3 pp.
  - HGB loses 1.9 / 4.8 pp, mostly on Slowhttptest (0.83 → 0.33), Bot and PortScan, because its axis-aligned splits on exact timings get crossed.
  - Timing augmentation with different factors (×1.5) recovers part of the loss.

**Q: Give your three error cases.**
1. **Rare attacks missed as benign.**
   - Bot: the missed flows are bare keep-alives (one tiny packet each way), and 98 % of their neighbours are benign.
   - Slowloris: the missed flows are the opening 0.5-s piece of the connection, which looks like a normal HTTP request.
   - Infiltration: 26 training flows are too few to learn from.
2. **Benign flows causing false alarms.** They are not one burst (they spread over 178 windows).
   - 43 % of HGB's alarms are traffic from the 5 Bot-infected hosts to the Bot C&C server after the Bot label ends at 12:59. This is probably mislabelled data; counted as Bot, the FPR would be 0.079 %.
   - The rest are unanswered connections that look like half-open DoS.
3. **MLP vs trees disagree** (1,254 flows).
   - 176 GoldenEye flows are found only by the MLP. 99.7 % of their neighbours are GoldenEye, but the flows have no payload, and HGB scores them at 0.005.
   - A response probe shows HGB's step-wise function (13 jumps, never above its threshold) versus the MLP's smooth rise (crosses at α = 0.5).
4. **(Bonus) The unseen DDoS**, analysed in the same geometric way.

**Q: Explain an error in terms of feature geometry, decision boundaries and imbalance.**
- **Geometry:** for each test flow we look at its 10 nearest training flows. Missed attacks have on average 41 % attack neighbours and false alarms 55 %, compared with 90 % for detected attacks. Errors sit in regions where the classes overlap.
- **Imbalance:** 89 % of training flows are benign and our FPR budget is 0.1 %, so the boundary resolves the overlap in favour of BENIGN.
- **Boundaries:** trees cut along single features, which is fragile when timings shift. The MLP's smooth boundary follows proximity in all 68 dimensions.

**Q: Why does the MLP have fewer false alarms on the C&C traffic?**
Train contains 330 of these mislabelled flows. The MLP fits them as benign, while HGB keeps generalising the Bot pattern. On a noisy test set, fitting the noise looks better, which shows how label errors can distort a benchmark.

## Process

**Q: Hardware, runtime, subsampling?**
- **Machine:** Apple M1, 8 cores, 8 GB RAM, CPU only.
- **Data:** the full dataset (2.7 GB in memory).
- **Runtime:** ≈ 60 min for all 4 notebooks.
- **Subsampling:** only the hyperparameter searches use a 30 % sample of whole training windows (seed 42). The final models and all evaluations use the full splits.

**Q: How did you use generative AI?**
Claude (Anthropic) was used as a coding assistant for code, experiments, figures and report drafting. This is disclosed in the report. Every number comes from notebooks we executed on our own laptop. It also proposed much of the experimental design. Say honestly which parts you checked yourself: the course asks for disclosed AI use *with verified contributions*.
