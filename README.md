# Network Intrusion Detection on CIC-IDS2017 — DLC Assignment 1 (leakage-free deep-learning benchmark)

**Course:** DLC — Deep Learning in Cybersecurity, Astana IT University (2026–2027) · **Group:** CS-2403
**Team:** Ismadillaev Yerasyl · Nurislam Kuramys

We follow the Assignment 1 protocol (Parts A–D) on the **CIC-IDS2017** network-flow dataset (Canadian Institute for Cybersecurity, offline `GeneratedLabelledFlows` CSVs, 2,830,743 labelled flows):

* **A:** EDA and data-quality audit, identifier and fingerprint leakage audit, de-duplication, a session-aware time-blocked 70/15/15 split with zero overlap, and train-only preprocessing;
* **B:** tuned Logistic Regression and HistGradientBoosting, with training time and inference latency;
* **C:** a residual PyTorch MLP (BatchNorm/LayerNorm, GELU, Dropout, AdamW, class-weighted / focal loss, early stopping with checkpoint restore, cosine LR) and a validation-locked threshold;
* **D:** a 3-seed benchmark, a regime-shift stress test (unseen DDoS capture, 2× slower / faster network timing) and error analysis.

📄 **Full report:** [`REPORT.md`](REPORT.md) · PDF for Moodle: [`report/DLC_Assignment1_Report_CS-2403.pdf`](report/DLC_Assignment1_Report_CS-2403.pdf)
🎤 **Defence notes:** [`DEFENCE_NOTES.md`](DEFENCE_NOTES.md)

## Key results

| Finding | Evidence |
|---|---|
| The naive pipeline (all columns incl. port, duplicates kept, random rows) is "too good to be true" | **PR-AUC 0.99984**, 247 errors / 254,767; 9.4 % of test rows are copies of training rows (`notebooks/01`, A.3) |
| Identifiers leak the label | 99.64 % of attacks come from one NAT address to one victim; the attack share of a flow's capture minute alone gives AUC 0.987 |
| Leakage-free protocol | 596k duplicates removed; IPs, ports, Flow ID, time and 3 TCP-fingerprint features dropped (every column documented); split by session-aware 1-minute windows → **0 shared windows / 0 shared sessions** |
| Honest test results (mean ± std, 3 seeds, FPR ≤ 0.1 % on validation) | LogReg PR-AUC 0.8172, recall 0.38 · HGB **0.9905 ± 0.0019**, recall 0.956 · MLP **0.9910 ± 0.0012**, recall 0.957 ± 0.020 |
| Cost (Apple M1 CPU) | train 48 s / 64 s / 205 s · inference 0.03 / 9.2 / 1.0 ms per 1,000 flows (LR / HGB / MLP) · MLP 80,577 parameters |
| Regime shift | unseen DDoS tool: recall 11 % / 63 % / 61 % · 2× faster network: HGB −4.8 pp recall, MLP −0.3 pp |
| Error analysis | errors are class overlap (unanswered connections, keep-alives); 43 % of HGB's false alarms are probably mislabelled Bot C&C traffic |

![Benchmark](figures/D1_multiseed_benchmark.png)

## Repository layout

```
notebooks/   01_data_audit_and_split.ipynb      Part A  (executed, with outputs)
             02_classical_baselines.ipynb       Part B
             03_pytorch_mlp.ipynb               Part C
             04_benchmark_shift_errors.ipynb    Part D
src/ids/     data.py      loading of the 8 CSVs, sessions, group split, train-only preprocessor
             mlp.py       IDSMLP (residual), focal loss, training loop with early stopping
             metrics.py   PR-AUC etc., validation threshold policy (FPR <= 0.1 %), latency timing
             slices.py    shared loading of splits / shift slices (S1, S2), score bookkeeping
results/     all tables as CSV / JSON (per-seed metrics, grids, split audit, shift, error cases)
figures/     all plots used in the report
screenshots/ screenshots of every key notebook cell + JupyterLab (captured on our machine)
models/      fitted preprocessor, LogReg / HGB (seed 42), MLP checkpoints (3 seeds)
tools/       make_screenshots.py, build_report_pdf.py, audit_limitations.py
run_in_colab.ipynb  one-click run of notebooks 01-04 in Google Colab, with timing
report/      PDF version of REPORT.md
```

## How to reproduce

1. Request the dataset from the [CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) (registration form). Download `GeneratedLabelledFlows.zip`: the "TrafficLabelling" CSVs that still contain Flow ID, IPs, ports and Timestamp. The data is not redistributed in this repository.
2. Unzip it and put the eight CSVs of its `TrafficLabelling` folder directly into `data/raw/cicids2017/`.
3. Run:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks
for nb in 01 02 03 04; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ${nb}_*.ipynb; done
```

### In Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erasulismadillaev-creator/cic-ids2017-intrusion-detection/blob/main/run_in_colab.ipynb)

Put the 8 CSV files (or a zip of the `TrafficLabelling` folder) into a Google Drive folder `cicids2017`, then open [`run_in_colab.ipynb`](run_in_colab.ipynb) and choose `Runtime → Run all`. It clones this repository, copies the data, runs notebooks 01 → 04, prints the time of every step, and saves the executed notebooks to Drive. Expect ≈ 2.5–3.5 h on the free Colab CPU runtime (2 vCPU); a GPU is not used. Library versions differ from the Mac run, so numbers can differ slightly.

**Hardware used:** Apple M1 (8 cores), 8 GB RAM, CPU only. The full dataset is used and takes 2.7 GB in memory.
**Runtime:** ≈ 60 min in total (01: 3.5 min, 02: 18 min, 03: 36 min, 04: 3.5 min).
**Seeds:** split 42; models 42 / 1024 / 2026.

## Academic integrity

- **Dataset:** I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018 (CIC-IDS2017, University of New Brunswick).
- **Libraries:** PyTorch, scikit-learn, pandas, NumPy, SciPy, matplotlib, seaborn.
- **Generative AI disclosure:** this project was developed with the help of Claude (Anthropic) for code, experiments and report drafting; see the disclosure section of [`REPORT.md`](REPORT.md).
