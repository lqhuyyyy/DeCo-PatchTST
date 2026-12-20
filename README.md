# DeCo-PatchTST: Lightweight Decoupled Gossip and Dual-Scope Continual Consolidation for Week-Ahead Residential Load Forecasting

Official codebase, preprocessed benchmarks, Dual-GPU Kaggle notebooks, statistical test suites, experimental results, and ACM ICIIT manuscript draft for **DeCo-PatchTST** — a communication-efficient **Decentralized Federated Continual Learning (DFCL)** framework for week-ahead ($L = 336 \rightarrow H = 336$, $\Delta t = 30\text{ min}$) residential electricity load and rooftop solar PV forecasting.

---

## Key Contributions

1. **Decoupled Factorized Patch Architecture (`DeCoPatchTST` + Zero-Param Physical `ReLU`):**
   - Replaces original `PatchTST`'s heavy Flatten-Linear head (`903.5K` params) with a strictly on-device **Factorized Patch-to-Patch Head** (`21 × 16`, `6.5K` params) + **Local `RevIN`** + cyclical calendar fusion, decoupled from a univariate **Pre-LayerNorm Shared Temporal Backbone** (`70.8K` params).
   - Reduces P2P message size by **`13.7×`** vs. original `PatchTST` (`138.4 KB` vs. `1,902.8 KB` FP16) and **`5.0–5.3×`** vs. recent SOTA baselines (`iTransformer` `686.9 KB`, `TSMixer` `733.0 KB`), matching centralized `LightGBM` (`p > 0.10`) and `iTransformer` (`p > 0.08`) on residential loads over **5 seeds**.
   - Adding zero-parameter physical `ReLU` clamping on rooftop PV (`Ausgrid_GG`) cuts `sMAPE` from **`115.3%` → `33.7%`** (Axis A) and **`113.7%` → `34.8%`** (Axis B), achieving the lowest PV MAE overall (`0.0608` Axis A, beating `LightGBM 0.0616`; `0.0599` Axis B).
2. **Dual-Scope Continual Consolidation (`Dual-Scope EWC` + Fisher-Guided Gossip + Optional Tiny Replay):**
   - Extends diagonal Fisher EWC locally to `RevIN + FactorizedPatchHead` in the same backward pass (**`0.0 KB` extra P2P bandwidth**), paired with Fisher-guided similarity-weighted backbone gossip (`173.0 KB` amortized FP16/round) and optional tiny on-device replay (`|B| ∈ {0, 4, 12}`).
   - Isolated **3-seed** ablations show `Dual-Scope EWC` yields highly significant improvements across every memory budget: strict zero-replay (`|B|=0`: `p = 4.5e-7` London, `3.0e-9` Ausgrid `GC`), tight 1-year cycle (`|B|≤4`: `p = 3.2e-5` / `0.0011`), and full replay (`|B|≤12`: `p = 1.4e-5` / `0.0014` over backbone-only `V7`).
3. **Two-Year (8-Season) Multi-Seed Benchmark Against Fair Centralized CL:**
   - Verified over **3 seeds** under both non-overlapping (`stride=336`) and dense **3-seed Rolling-Origin (`stride=48`, 2,880–3,840 cohort test weeks)** splits on 45 London meters (`2012–2013` + `2013 dToU` shift) and 60 Ausgrid prosumers (`GC`, `GG`, `Net_Load`).
   - Significantly outperforms `Centralized_FedAvg`, `Centralized_FedProx`, `Decoupled_Gossip`, and `Joint_Offline_Oracle` on **all 4/4 tasks** (`p < 0.034`), outperforms fair server-coordinated **`Centralized_FedAvg+CL`** (equipped with identical full-model EWC + Tiny Replay) by up to **`6.8%`** with `2–3×` narrower 95% CIs, and lowers 2013 `dToU` MAE by **`6.2%`** vs. `FedAvg` (`p = 0.017`) and **`5.3%`** vs. `FedAvg+CL`.

---

## Main Results Summary (Physical Units: kWh / 30 min)

### Axis A — 5-Seed Architecture Efficiency (`L = 336 → H = 336`, Mean ± 95% CI)
Two-sided paired Wilcoxon vs. unconstrained `DeCoPatchTST` on 5-seed per-meter MAE (`N = 45` London / `N = 60` Ausgrid): `*** p < 0.001`, `** p < 0.01`, `ns p ≥ 0.05`.

| Model | Params | P2P Msg (FP16) | London Load (`MAE ± CI` / `Skill`) | Ausgrid `GC` (`MAE ± CI` / `Skill`) | Ausgrid `GG` (`MAE ± CI` / `Skill`) | Ausgrid `Net_Load` (`MAE ± CI` / `Skill`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SeasonalNaive` | `0` | `0.0 KB` | `0.1399` (`0.00%`) | `0.1801` (`0.00%`) | `0.0688` (`0.00%`) | `0.2213` (`0.00%`) |
| `LightGBM` *(Centralized)* | Trees | N/A | `0.1149 ± 0.0001 ns` (`+17.89%`) | `0.1559 ± 0.0004 ns` (`+13.42%`) | `0.0616 ± 0.0003 ***` (`+10.41%`) | `0.1859 ± 0.0003 ns` (`+15.99%`) |
| `DLinear (+RevIN)` | `226.5K` | `442.3 KB` | `0.1256 ± 0.0001 ***` (`+10.21%`) | `0.1633 ± 0.0001 ***` (`+9.35%`) | `0.0659 ± 0.0008 **` (`+4.26%`) | `0.1934 ± 0.0004 ***` (`+12.60%`) |
| `DirectLSTM (2L, h=64)` | `73.6K` | `143.7 KB` | `0.1168 ± 0.0001 ***` (`+16.53%`) | `0.1622 ± 0.0005 ***` (`+9.95%`) | `0.0703 ± 0.0007 ***` (`-2.15%`) | `0.1986 ± 0.0005 ***` (`+10.27%`) |
| `PatchTST (Original)` | `974.2K` | `1,902.8 KB` | `0.1253 ± 0.0009 ***` (`+10.46%`) | `0.1637 ± 0.0013 ***` (`+9.13%`) | `0.0687 ± 0.0016 ***` (`+0.21%`) | `0.2005 ± 0.0016 ***` (`+9.42%`) |
| `iTransformer (ICLR'24)` | `351.7K` | `686.9 KB` | `0.1150 ± 0.0005 ns` (`+17.80%`) | `0.1539 ± 0.0005 ns` (`+14.57%`) | `0.0680 ± 0.0006 ***` (`+1.22%`) | `0.1880 ± 0.0009 ns` (`+15.05%`) |
| `TSMixer (TMLR'23)` | `375.3K` | `733.0 KB` | `0.1134 ± 0.0002 ***` (`+18.96%`) | `0.1522 ± 0.0009 **` (`+15.48%`) | `0.0687 ± 0.0012 ***` (`+0.16%`) | `0.1862 ± 0.0011 ***` (`+15.89%`) |
| **`DeCoPatchTST (Ours)`** | **`77.3K`** | **`138.4 KB`** | **`0.1146 ± 0.0002` (`+18.08%`)** | **`0.1544 ± 0.0009` (`+14.27%`)** | `0.0668 ± 0.0007` (`+2.91%`) | **`0.1886 ± 0.0013` (`+14.80%`)** |
| **`DeCoPatchTST + ReLU (PV)`** | **`77.3K`** | **`138.4 KB`** | — | — | **`0.0608 ± 0.0005 ***` (`+11.57%`)** | — |

### Axis B — Full 3-Seed 8-Season DFCL Benchmark + 3-Seed `Roll48` & 3-Seed Wilcoxon
All metrics (`AVG ± 95% CI`, `BWT`, `Roll48`) and paired Wilcoxon tests vs. `DeCo-PatchTST` aggregate all **3 seeds `{42, 100, 2027}`** (`* p < 0.05`, `** p < 0.01`, `*** p < 0.001`, `ns p ≥ 0.05`).

| Paradigm | Msg (KB) | London (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `GC` (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `GG` (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `Net_Load` (`AVG ± CI` / `BWT` / `Roll48`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Local_Static` | `0.0` | `0.1240±0.0013` / `+0.0000` / `0.1249***` | `0.1740±0.0018` / `+0.0000` / `0.1726***` | `0.0802±0.0038` / `+0.0000` / `0.0811***` | `0.2251±0.0016` / `+0.0000` / `0.2238***` |
| `Local_Naive_CL` | `0.0` | `0.1201±0.0020` / `-0.0038` / `0.1211***` | `0.1657±0.0020` / `-0.0074` / `0.1649***` | `0.0681±0.0008` / `+0.0029` / `0.0690***` | `0.2019±0.0033` / `-0.0048` / `0.2018***` |
| `Centralized_FedAvg` | `151.1` | `0.1202±0.0032` / `-0.0008` / `0.1212*` | `0.1718±0.0043` / `+0.0003` / `0.1708*` | `0.0681±0.0015` / `+0.0041` / `0.0698***` | `0.2065±0.0073` / `+0.0069` / `0.2058**` |
| `Centralized_FedProx` | `151.1` | `0.1211±0.0002` / `-0.0009` / `0.1221*` | `0.1727±0.0029` / `+0.0008` / `0.1716**` | `0.0693±0.0011` / `+0.0033` / `0.0709***` | `0.2088±0.0187` / `+0.0060` / `0.2080***` |
| `Centralized_FedAvg_CL` | `151.1` | `0.1185±0.0031` / `-0.0001` / `0.1196 ns` | `0.1683±0.0059` / `+0.0038` / `0.1674 ns` | `0.0651±0.0014` / `+0.0042` / `0.0662 ns` | `0.2011±0.0089` / `+0.0085` / `0.2002 ns` |
| `Standard_Gossip` | `151.1` | `0.1195±0.0038` / `-0.0039` / `0.1203*` | `0.1641±0.0038` / `-0.0051` / `0.1631*` | `0.0667±0.0021` / `+0.0030` / `0.0681***` | `0.1980±0.0013` / `-0.0003` / `0.1973 ns` |
| `Decoupled_Gossip` | `138.4` | `0.1199±0.0020` / `-0.0046` / `0.1208***` | `0.1646±0.0028` / `-0.0082` / `0.1637***` | `0.0672±0.0025` / `+0.0031` / `0.0685***` | `0.1972±0.0039` / `-0.0021` / `0.1971***` |
| **`DeCo-PatchTST (Ours)`** | **`173.0`** | **`0.1175±0.0015` / `-0.0011` / `0.1187`** | **`0.1568±0.0018` / `+0.0028` / `0.1563`** | **`0.0636±0.0012` / `+0.0038` / `0.0645`** | **`0.1900±0.0032` / `+0.0050` / `0.1900`** |
| **`DeCo-PatchTST + ReLU (PV)`** | **`173.0`** | — | — | **`0.0599±0.0007` / `+0.0018` / `0.0605***`** | — |
| `Joint_Offline_Oracle` | `0.0` | `0.1204±0.0013` / `-0.0012` / `0.1218**` | `0.1597±0.0003` / `+0.0036` / `0.1585**` | `0.0644±0.0021` / `+0.0026` / `0.0661***` | `0.1935±0.0020` / `+0.0036` / `0.1936***` |

### Dual-Scope EWC & Replay Budget Sweep (3 Seeds, `0.0 KB` Extra P2P Bandwidth)

| Regime & Variant | `|B|` (Flash) | Msg (KB) | London (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `GC` (`AVG ± CI` / `BWT` / `Roll48`) |
| :--- | :---: | :---: | :---: | :---: |
| Replay-Free: Backbone EWC + Fisher (`V5`) | `0` (`0 KB`) | `173.0` | `0.1198±0.0016` / `-0.0046` / `0.1207` | `0.1643±0.0029` / `-0.0080` / `0.1634` |
| **Replay-Free: Dual-Scope EWC + Fisher** | `0` (`0 KB`) | `173.0` | **`0.1187±0.0018`** / `-0.0039` / `0.1196` *(p=4.5e-7)* | **`0.1626±0.0036`** / `-0.0067` / `0.1616` *(p=3.0e-9)* |
| Tight Budget: Tiny Replay Only | `4` (`16.5 KB`) | `138.4` | `0.1196±0.0015` / `-0.0027` / `0.1208` | `0.1614±0.0029` / `-0.0022` / `0.1606` |
| **Tight Budget: Dual-Scope EWC + Replay** | `4` (`16.5 KB`) | `173.0` | **`0.1189±0.0015`** / `-0.0023` / `0.1201` *(p=3.2e-5)* | **`0.1608±0.0027`** / `-0.0019` / `0.1600` *(p=0.0011)* |
| **Full Budget: Dual-Scope EWC + Replay** | `12` (`49.5 KB`) | `173.0` | **`0.1171±0.0017` / `-0.0008` / `0.1183`** *(p=1.4e-5 vs V7)* | **`0.1565±0.0020` / `+0.0030` / `0.1561`** *(p=0.0014 vs V7)* |

> **Scope & Limitations Note:** `DeCo-PatchTST` achieves *raw-data localization* (keeping meter streams, `RevIN` statistics, local heads, local Fisher vectors, and optional replay buffers on-device) rather than formal Differential Privacy or Secure Aggregation guarantees. P2P rounds are evaluated in synchronous GPU simulation with exact analytical FP16 byte accounting.

---

## Repository Structure

```text
DeCo-PatchTST/
├── src/
│   ├── config.py               # Protocol constants (L=336, H=336, 8 seasons, P2P graph params)
│   ├── preprocess.py           # Deterministic preprocessing, P2P graph builder & Kaggle bundler
│   ├── dataset.py              # Leakage-free sliding-window loader (NumPy + PyTorch)
│   ├── metrics.py              # MAE, RMSE, sMAPE, Skill, BWT/FWT & FP16 comm accounting
│   ├── models.py               # DLinear, DirectLSTM, PatchTSTOriginal, iTransformer, TSMixer, DeCoPatchTST (+ReLU)
│   ├── dfcl_engine.py          # Modular DFCL engine (Dual-Scope EWC, FedProx, FedAvg+CL, Roll48, Diff-LR)
│   ├── verify_and_eda.py       # Data integrity check & Seasonal Naive floor
│   ├── plot_paper_figures.py   # Generates 300-DPI PNG + vector PDF figures (Fig 1–7)
│   └── export_paper_tables.py  # Exports finalized ACM LaTeX tables (Tables II–VII)
├── notebooks/
│   ├── 01_baselines_benchmark.ipynb                    # Kaggle GPU Notebook 1 (Axis A Baselines)
│   ├── 02_deco_patchtst_dfcl_and_plots.ipynb           # Kaggle GPU Notebook 2 (2-Seed DFCL, Matrices, Sensitivity)
│   ├── 03a_stats_and_rolling.ipynb                     # Kaggle GPU Notebook 3a (5-Seed Axis A, Seed 2027, Roll48)
│   ├── 03b_component_ablation_and_transfer.ipynb       # Kaggle GPU Notebook 3b (7-Variant 3-Seed Ablation & Diff-LR Transfer)
│   ├── 04a_packageA_sota_and_dual_ewc.ipynb            # Kaggle Dual-GPU (T4 x2) SOTA, FedProx/FedAvg+CL, PV ReLU & Dual-Scope EWC
│   └── 04b_packageA_full3seed_roll48_noniid_sens.ipynb # Kaggle Dual-GPU (T4 x2) Complete 3-Seed Roll48, Non-IID & Sensitivity
├── processed_data/             # Preprocessed 45-HH London & 60-HH Ausgrid tensors + P2P graphs
├── results_axisA/              # Verified Kaggle GPU CSV results for Axis A
├── results_dfcl/               # Verified Kaggle GPU CSV/NPZ results for Axis B & Matrices
├── results_rigor_03a/          # Verified 5-seed Axis A, Seed #3 Axis B & Wilcoxon
├── results_rigor_03b/          # Verified 7-variant 3-seed component ablation & Diff-LR transfer
├── results_pkgA_04a/           # Verified SOTA (iTransformer/TSMixer), FedProx/FedAvg+CL, PV ReLU & Dual-Scope EWC
├── results_pkgA_04b/           # Verified Seeds 42 & 100 Roll48 + Per-Node tensors & 3-Seed Sensitivity Grid
├── paper_figures/              # Publication-ready 300-DPI PNG & vector PDF figures (Fig 1–7)
├── paper_draft/                # Complete ACM sigconf LaTeX manuscript (main.tex, references.bib, Overleaf zip)
└── requirements.txt
```

---

## Raw Datasets (Optional Regeneration)

Preprocessed tensors and P2P graphs are already committed under `processed_data/` so all benchmarks can be reproduced directly without downloading multi-GB raw CSV files. To regenerate `processed_data/` from scratch via `python -m src.preprocess`:

1. **Smart Meters in London (UK Power Networks):** Download from Kaggle (`jeanmidev/smart-meters-in-london`) and extract into `London Data/`.
2. **Ausgrid Solar Home Electricity Data (2010–2013):** Download from Ausgrid / mirror (`https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip`) and extract into `ausgrid-solar-data-master/`.

---

## Reproducing Experiments

1. **Preprocessed Data:** Ready-to-use cleaned tensors and P2P graphs are included in `processed_data/` (or regenerate via `python -m src.preprocess`).
2. **Run Benchmarks on Kaggle GPU (`T4 x2` / `P100`):**
   - Upload `processed_data/` (or `iciit2027_kaggle_bundle.zip`) as a Kaggle Dataset.
   - Run notebooks `01` through `04b` (`04a` & `04b` natively distribute isolated subprocesses across `GPU T4 x2`).
3. **Regenerate Paper Figures & ACM LaTeX Tables Locally:**
   ```bash
   pip install -r requirements.txt
   python -m src.plot_paper_figures
   python -m src.export_paper_tables
   ```
4. **Compile ACM Manuscript:** Upload `paper_draft/iciit_overleaf_upload.zip` directly to Overleaf (`New Project → Upload Project`) and recompile `main.tex` (replace placeholder author names/emails marked `TODO(AUTHORS)` before submission).
