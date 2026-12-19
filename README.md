# DeCo-PatchTST: Lightweight Decoupled Gossip and Continual Consolidation for Week-Ahead Residential Load Forecasting

Official codebase, preprocessed benchmarks, Kaggle GPU notebooks, statistical test suites, experimental results, and ACM ICIIT manuscript draft for **DeCo-PatchTST** — a communication-efficient **Decentralized Federated Continual Learning (DFCL)** framework for week-ahead ($L = 336 \rightarrow H = 336$, $\Delta t = 30\text{ min}$) residential electricity load and rooftop solar PV forecasting.

---

## Key Contributions

1. **Decoupled Factorized Patch Architecture (`DeCoPatchTST`):**
   - Replaces original `PatchTST`'s heavy Flatten-Linear head (`903.5K` params) with a strictly on-device **Factorized Patch-to-Patch Head** (`21 × 16`, `6.5K` params) + **Local `RevIN`** + cyclical calendar fusion, decoupled from a univariate **Pre-LayerNorm Shared Temporal Backbone** (`70.8K` params).
   - Reduces P2P message size by **`13.7×`** (`138.4 KB` vs. `1,902.8 KB` in FP16), beats all deep baselines on residential loads over **5 seeds** (`p < 0.001`, paired Wilcoxon), lifts mean Skill by **`+5.2%`** over original `PatchTST`, and achieves statistical parity with centralized `LightGBM` on residential loads (`p > 0.10`).
2. **Decoupled Continual Gossip & 7-Variant Component Isolation:**
   - Integrates similarity-weighted P2P backbone gossip with a tiny on-device episodic replay buffer (`≤ 12` windows/meter, `< 50 KB`), local Elastic Weight Consolidation (EWC), and Fisher-guided peer consolidation (`173.0 KB` amortized FP16/round).
   - A dedicated **7-variant ablation over 3 seeds** transparently isolates every module: tiny on-device replay is the primary anti-forgetting driver (`p < 10⁻³`) because it anchors both shared backbone and local head end-to-end, while EWC + Fisher-guided gossip deliver complementary AVG MAE variance reduction (`15%` narrower 95% CI on London, `24%` on Ausgrid `GC`), improved Year-2 re-entry over replay-only across all 3 tasks, and significant Ausgrid `GC` gains (`p = 0.023`).
3. **Two-Year (8-Season) Multi-Protocol Benchmark & Honest Negative Transfer Study:**
   - Leakage-free chronological 8-season splits on **45 London smart meters** (`2012–2013`, capturing real `2013 dToU` dynamic tariff shift) and **60 Australian Ausgrid solar prosumers** (`2011–2013`, `GC`, `GG`, and volatile `Net_Load = GC - GG`), verified under both non-overlapping (`stride=336`) and dense **Rolling-Origin (`stride=48`, 2,880–3,840 cohort test weeks)** evaluation.
   - Includes a 3-seed cross-hemisphere transfer study (`London → Ausgrid`, fixed `1.0×` and differential `0.25×` LR) reporting early Round-1 acceleration alongside mild 8-season negative transfer.

---

## Main Results Summary (Physical Units: kWh / 30 min)

### Axis A — 5-Seed Architecture Efficiency (`L = 336 → H = 336`, Mean ± 95% CI)
Best P2P-capable neural model in bold (`LightGBM` is centralized and shown for reference). Paired Wilcoxon vs. `DeCoPatchTST` on 5-seed per-meter MAE (`N = 45` London / `N = 60` Ausgrid): `*** p < 0.001`, `** p < 0.01`, `ns p ≥ 0.05`.

| Model | Params | P2P Msg (FP16) | London Load (`MAE ± CI` / `Skill`) | Ausgrid `GC` (`MAE ± CI` / `Skill`) | Ausgrid `GG` (`MAE ± CI` / `Skill`) | Ausgrid `Net_Load` (`MAE ± CI` / `Skill`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SeasonalNaive` | `0` | `0.0 KB` | `0.1399` (`0.00%`) | `0.1801` (`0.00%`) | `0.0688` (`0.00%`) | `0.2213` (`0.00%`) |
| `LightGBM` *(Centralized)* | Trees | N/A | `0.1149 ± 0.0001 ns` (`+17.89%`) | `0.1559 ± 0.0004 ns` (`+13.42%`) | `0.0616 ± 0.0003 ***` (`+10.41%`) | `0.1859 ± 0.0003 ns` (`+15.99%`) |
| `DLinear (+RevIN)` | `226.5K` | `442.3 KB` | `0.1256 ± 0.0001 ***` (`+10.21%`) | `0.1633 ± 0.0001 ***` (`+9.35%`) | **`0.0659 ± 0.0008 **` (`+4.26%`)** | `0.1934 ± 0.0004 ***` (`+12.60%`) |
| `DirectLSTM (2L, h=64)` | `73.6K` | `143.7 KB` | `0.1168 ± 0.0001 ***` (`+16.53%`) | `0.1622 ± 0.0005 ***` (`+9.95%`) | `0.0703 ± 0.0007 ***` (`-2.15%`) | `0.1986 ± 0.0005 ***` (`+10.27%`) |
| `PatchTST (Original)` | `974.2K` | `1,902.8 KB` | `0.1253 ± 0.0009 ***` (`+10.46%`) | `0.1637 ± 0.0013 ***` (`+9.13%`) | `0.0687 ± 0.0016 ***` (`+0.21%`) | `0.2005 ± 0.0016 ***` (`+9.42%`) |
| **`DeCoPatchTST (Ours)`** | **`77.3K`** | **`138.4 KB`** | **`0.1146 ± 0.0002` (`+18.08%`)** | **`0.1544 ± 0.0009` (`+14.27%`)** | `0.0668 ± 0.0007` (`+2.91%`) | **`0.1886 ± 0.0013` (`+14.80%`)** |

### Axis B — 3-Seed 8-Season DFCL Benchmark + Dense Rolling-Origin (`Roll48`)
`AVG ± 95% CI` and `BWT` aggregate 3 seeds `{42, 100, 2027}`; `Roll48` MAE and paired Wilcoxon tests vs. `DeCo-PatchTST` are evaluated on seed `2027` (`* p < 0.05`, `** p < 0.01`, `*** p < 0.001`, `ns p ≥ 0.05`).

| Paradigm | Msg (KB) | London (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `GC` (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `GG` (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `Net_Load` (`AVG ± CI` / `BWT` / `Roll48`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Local_Static` | `0.0` | `0.1240±0.0013` / `+0.0000` / `0.1253***` | `0.1740±0.0018` / `+0.0000` / `0.1733***` | `0.0802±0.0038` / `+0.0000` / `0.0809***` | `0.2251±0.0016` / `+0.0000` / `0.2246***` |
| `Local_Naive_CL` | `0.0` | `0.1201±0.0020` / `-0.0038` / `0.1220**` | `0.1657±0.0020` / `-0.0074` / `0.1646***` | `0.0681±0.0008` / `+0.0029` / `0.0690***` | `0.2019±0.0033` / `-0.0048` / `0.2032***` |
| `Centralized_FedAvg` | `151.1` | `0.1202±0.0032` / `-0.0008` / `0.1202 ns` | `0.1718±0.0043` / `+0.0003` / `0.1699*` | `0.0681±0.0015` / `+0.0041` / `0.0705***` | `0.2065±0.0073` / `+0.0069` / `0.2055*` |
| `Standard_Gossip` | `151.1` | `0.1195±0.0038` / `-0.0039` / `0.1195 ns` | `0.1641±0.0038` / `-0.0051` / `0.1616 ns` | `0.0667±0.0021` / `+0.0030` / `0.0686***` | `0.1980±0.0013` / `-0.0003` / `0.1976 ns` |
| `Decoupled_Gossip` | `138.4` | `0.1199±0.0020` / `-0.0046` / `0.1211**` | `0.1646±0.0028` / `-0.0082` / `0.1622***` | `0.0672±0.0025` / `+0.0031` / `0.0693***` | `0.1972±0.0039` / `-0.0021` / `0.1969**` |
| **`DeCo-PatchTST (Ours)`** | **`173.0`** | **`0.1175±0.0015` / `-0.0011` / `0.1193`** | **`0.1568±0.0018` / `+0.0028` / `0.1556`** | **`0.0636±0.0012` / `+0.0038` / `0.0643`** | **`0.1900±0.0032` / `+0.0050` / `0.1913`** |
| `Joint_Offline_Oracle` | `0.0` | `0.1204±0.0013` / `-0.0012` / `0.1211*` | `0.1597±0.0003` / `+0.0036` / `0.1581*` | `0.0644±0.0021` / `+0.0026` / `0.0651*` | `0.1935±0.0020` / `+0.0036` / `0.1938*` |

### 7-Variant Component Isolation Ablation (3 Seeds, Mean ± 95% CI)
All metrics and paired Wilcoxon tests aggregate all 3 seeds `{42, 100, 2027}`.

| Variant | Msg (KB) | London (`AVG ± CI` / `Y2-Re`) | Ausgrid `GC` (`AVG ± CI` / `Y2-Re`) | Ausgrid `Net_Load` (`AVG ± CI` / `Y2-Re`) |
| :--- | :---: | :---: | :---: | :---: |
| `V1`: Random Graph (Matched Degree) | `138.4` | `0.1199 ± 0.0021` / `0.1114` | `0.1641 ± 0.0031` / `0.1630` | `0.1973 ± 0.0046` / `0.2088` |
| `V2`: Domain Graph (Decoupled) | `138.4` | `0.1199 ± 0.0020` / `0.1116` | `0.1646 ± 0.0028` / `0.1629` | `0.1972 ± 0.0039` / `0.2087` |
| `V3`: `V2` + Cosine Similarity | `138.4` | `0.1198 ± 0.0020` / `0.1116` | `0.1646 ± 0.0029` / `0.1629` | `0.1971 ± 0.0039` / `0.2089` |
| `V4`: `V3` + Local EWC Only | `138.4` | `0.1197 ± 0.0016` / `0.1116` | `0.1644 ± 0.0028` / **`0.1628`** | `0.1970 ± 0.0040` / `0.2088` |
| `V5`: `V4` + Fisher-Gossip (No Replay) | `173.0` | `0.1198 ± 0.0016` / `0.1116` | `0.1643 ± 0.0029` / `0.1629` | `0.1973 ± 0.0042` / `0.2089` |
| `V6`: `V3` + Tiny Replay Only (`≤ 12` win) | `138.4` | `0.1177 ± 0.0017` / `0.1114` | `0.1570 ± 0.0024` / `0.1634` | `0.1901 ± 0.0030` / `0.2027` |
| **`V7`: Full DeCo-PatchTST (All)** | **`173.0`** | **`0.1175 ± 0.0015`** / **`0.1111`** | **`0.1568 ± 0.0018`** / `0.1629` | **`0.1900 ± 0.0032`** / **`0.2022`** |

> **Scope & Limitations Note:** `DeCo-PatchTST` achieves *raw-data localization* (keeping meter streams, `RevIN` statistics, local heads, and replay buffers on-device) rather than formal Differential Privacy or Secure Aggregation guarantees. P2P rounds are evaluated in single-process synchronous simulation with exact analytical FP16 byte accounting.

---

## Repository Structure

```text
DeCo-PatchTST/
├── src/
│   ├── config.py               # Protocol constants (L=336, H=336, 8 seasons, P2P graph params)
│   ├── preprocess.py           # Deterministic preprocessing, P2P graph builder & Kaggle bundler
│   ├── dataset.py              # Leakage-free sliding-window loader (NumPy + PyTorch)
│   ├── metrics.py              # MAE, RMSE, sMAPE, Skill, BWT/FWT & FP16 comm accounting
│   ├── models.py               # DLinear, DirectLSTM, PatchTSTOriginal & DeCoPatchTST
│   ├── dfcl_engine.py          # Modular DFCL engine (ablation flags, Rolling-Origin, Diff-LR transfer)
│   ├── verify_and_eda.py       # Data integrity check & Seasonal Naive floor
│   ├── plot_paper_figures.py   # Generates 300-DPI PNG + vector PDF figures (Fig 1–6)
│   └── export_paper_tables.py  # Combines 3-seed/5-seed stats & exports ACM LaTeX tables
├── notebooks/
│   ├── 01_baselines_benchmark.ipynb               # Kaggle GPU Notebook 1 (Axis A Baselines)
│   ├── 02_deco_patchtst_dfcl_and_plots.ipynb      # Kaggle GPU Notebook 2 (2-Seed DFCL, Non-IID, Sensitivity)
│   ├── 03a_stats_and_rolling.ipynb                # Kaggle GPU Notebook 3a (5-Seed Axis A, Seed 2027, Roll48, Wilcoxon)
│   └── 03b_component_ablation_and_transfer.ipynb  # Kaggle GPU Notebook 3b (7-Variant 3-Seed Ablation & Diff-LR Transfer)
├── processed_data/             # Preprocessed 45-HH London & 60-HH Ausgrid tensors + P2P graphs
├── results_axisA/              # Verified Kaggle GPU CSV results for Axis A
├── results_dfcl/               # Verified Kaggle GPU CSV/NPZ results for Axis B, Non-IID & Sensitivity
├── results_rigor_03a/          # Verified 5-seed Axis A, Seed #3 Axis B, Roll48 & Wilcoxon tests
├── results_rigor_03b/          # Verified 7-variant 3-seed component ablation & Diff-LR transfer
├── paper_figures/              # Publication-ready 300-DPI PNG & vector PDF figures (Fig 1–6)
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
2. **Run Benchmarks on Kaggle GPU (T4 / P100):**
   - Upload `processed_data/` (or `nkt2027_kaggle_bundle.zip`) as a Kaggle Dataset.
   - Run `notebooks/01_baselines_benchmark.ipynb`, `02_deco_patchtst_dfcl_and_plots.ipynb`, `03a_stats_and_rolling.ipynb`, and `03b_component_ablation_and_transfer.ipynb` on Kaggle GPU.
3. **Regenerate Paper Figures & ACM LaTeX Tables Locally:**
   ```bash
   pip install -r requirements.txt
   python -m src.plot_paper_figures
   python -m src.export_paper_tables
   ```
4. **Compile ACM Manuscript:** Upload `paper_draft/iciit_overleaf_upload.zip` directly to Overleaf (`New Project → Upload Project`) and recompile `main.tex` (remember to replace the placeholder author names/emails marked with `TODO(AUTHORS)` before submission).
