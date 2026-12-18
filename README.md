# DeCo-PatchTST: Fisher-Guided Decoupled Gossip for Decentralized Federated Continual Week-Ahead Residential Load Forecasting

Official codebase, preprocessed benchmarks, Kaggle GPU notebooks, experimental results, and ACM ICIIT manuscript draft for **DeCo-PatchTST** — a communication-efficient **Decentralized Federated Continual Learning (DFCL)** framework for week-ahead ($L = 336 \rightarrow H = 336$, $\Delta t = 30\text{ min}$) residential electricity load and rooftop solar PV forecasting.

---

## Key Contributions

1. **Decoupled Factorized Patch Architecture (`DeCoPatchTST`):**
   - Replaces original `PatchTST`'s heavy Flatten-Linear head ($903.5\text{K}$ params) with a strictly local **Factorized Patch-to-Patch Head** ($21 \times 16$, $6.5\text{K}$ params) + **Local `RevIN`**, decoupled from a univariate **Pre-LayerNorm Shared Temporal Backbone** ($70.8\text{K}$ params).
   - Reduces P2P message size by **$13.7\times$** ($138.4\text{ KB}$ vs. $1,902.8\text{ KB}$ in FP16) while lifting mean week-ahead Forecast Skill by **$+6.4\%$** over original `PatchTST`.
2. **Unified Fisher-Guided Similarity-Weighted P2P Gossip:**
   - Couples Elastic Weight Consolidation (normalized diagonal Fisher importance $\tilde{F}_i$) directly into similarity-weighted serverless P2P gossip over domain-aware topologies (`ACORN`/Tariff clusters in London; GPS Haversine neighborhoods in Ausgrid), paired with a tiny private local replay buffer ($\le 12$ windows/meter).
3. **Two-Year (8-Season) Multi-Drift & Cross-Hemisphere Benchmark:**
   - Leakage-free chronological 8-season splits on **45 London smart meters** (`2012–2013`, capturing real `2013 dToU` dynamic tariff shift) and **60 Australian Ausgrid solar prosumers** (`2011–2013`, `GC`, `GG`, and volatile `Net_Load = GC - GG`).

---

## Main Results Summary (8-Season Average, Physical Units: kWh / 30 min)

### Axis A — Architecture Efficiency (`L = 336 → H = 336`)
| Model | Params | P2P Msg (FP16) | London Load (`MAE` / `Skill`) | Ausgrid `GC` (`MAE` / `Skill`) | Ausgrid `GG` (`MAE` / `Skill`) | Ausgrid `Net_Load` (`MAE` / `Skill`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SeasonalNaive` | `0` | `0 KB` | `0.1399` (`0.00%`) | `0.1801` (`0.00%`) | `0.0688` (`0.00%`) | `0.2213` (`0.00%`) |
| `LightGBM` *(Centralized)* | Trees | N/A | `0.1150` (`+17.82%`) | `0.1560` (`+13.36%`) | **`0.0617` (`+10.34%`)** | **`0.1866` (`+15.70%`)** |
| `DLinear (+RevIN)` | `226.5K` | `442.3 KB` | `0.1256` (`+10.21%`) | `0.1635` (`+9.24%`) | `0.0653` (`+5.16%`) | `0.1937` (`+12.50%`) |
| `DirectLSTM (2L, h=64)` | `73.6K` | `143.7 KB` | `0.1168` (`+16.48%`) | `0.1625` (`+9.77%`) | `0.0695` (`-1.00%`) | `0.1991` (`+10.04%`) |
| `PatchTST (Original)` | `974.2K` | `1,902.8 KB` | `0.1258` (`+10.06%`) | `0.1636` (`+9.18%`) | `0.0704` (`-2.37%`) | `0.2023` (`+8.59%`) |
| **`DeCoPatchTST (Ours)`** | **`77.3K`** | **`138.4 KB`** | **`0.1144` (`+18.20%`)** | **`0.1557` (`+13.55%`)** | `0.0659` (`+4.17%`) | **`0.1876` (`+15.24%`)** |

### Axis B — 8-Season DFCL Ablation (2-Seed Mean)
| Paradigm | Msg (KB) | London (`AVG` / `BWT`) | Ausgrid `GC` (`AVG` / `BWT`) | Ausgrid `GG` (`AVG` / `BWT`) | Ausgrid `Net_Load` (`AVG` / `BWT`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Local_Static` | `0.0` | `0.1237` / `+0.0000` | `0.1736` / `+0.0000` | `0.0803` / `+0.0000` | `0.2248` / `+0.0000` |
| `Local_Naive_CL` | `0.0` | `0.1197` / `-0.0037` | `0.1657` / `-0.0079` | `0.0682` / `+0.0030` | `0.2014` / `-0.0047` |
| `Centralized_FedAvg` | `151.1` | `0.1208` / `-0.0010` | `0.1723` / `+0.0001` | `0.0679` / `+0.0044` | `0.2068` / `+0.0066` |
| `Standard_Gossip` | `151.1` | `0.1199` / `-0.0044` | `0.1649` / `-0.0060` | `0.0666` / `+0.0034` | `0.1979` / `-0.0006` |
| `Decoupled_Gossip` | `138.4` | `0.1196` / `-0.0045` | `0.1653` / `-0.0092` | `0.0668` / `+0.0036` | `0.1974` / `-0.0028` |
| **`DeCo-PatchTST (Ours)`** | **`173.0`** | **`0.1174` / `-0.0011`** | **`0.1571` / `+0.0018`** | **`0.0639` / `+0.0039`** | **`0.1895` / `+0.0047`** |
| `Joint_Offline_Oracle` | `0.0` | `0.1207` / `-0.0015` | `0.1596` / `+0.0032` | `0.0648` / `+0.0020` | `0.1935` / `+0.0031` |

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
│   ├── dfcl_engine.py          # 7-paradigm DFCL engine & Fisher-Guided P2P Gossip
│   ├── verify_and_eda.py       # Data integrity check & Seasonal Naive floor
│   ├── plot_paper_figures.py   # Generates 300-DPI PNG + vector PDF figures
│   └── export_paper_tables.py  # Generates ACM LaTeX tables & Markdown summary
├── notebooks/
│   ├── 01_baselines_benchmark.ipynb          # Kaggle GPU Notebook 1 (Axis A Baselines)
│   └── 02_deco_patchtst_dfcl_and_plots.ipynb # Kaggle GPU Notebook 2 (DFCL, Transfer & Sensitivity)
├── processed_data/             # Preprocessed 45-HH London & 60-HH Ausgrid tensors + P2P graphs
├── results_axisA/              # Verified Kaggle GPU CSV results for Axis A
├── results_dfcl/               # Verified Kaggle GPU CSV/NPZ results for Axis B & Transfer
├── paper_figures/              # Publication-ready 300-DPI PNG & vector PDF figures (Fig 1–6)
├── paper_draft/                # Complete ACM sigconf LaTeX manuscript (main.tex, references.bib)
└── requirements.txt
```

---

## Reproducing Experiments

1. **Preprocessed Data:** Ready-to-use cleaned tensors and P2P graphs are included in `processed_data/` (or regenerate from raw London/Ausgrid datasets via `python -m src.preprocess`).
2. **Run Benchmarks on Kaggle GPU (T4 / P100):**
   - Upload `processed_data/` (or `nkt2027_kaggle_bundle.zip`) as a Kaggle Dataset.
   - Import `notebooks/01_baselines_benchmark.ipynb` and `notebooks/02_deco_patchtst_dfcl_and_plots.ipynb` into Kaggle, attach the dataset, enable GPU, and click **Run All**.
3. **Regenerate Paper Figures & LaTeX Tables Locally:**
   ```bash
   pip install -r requirements.txt
   python -m src.plot_paper_figures
   python -m src.export_paper_tables
   ```
4. **Compile ACM Manuscript:** Upload `paper_draft/iciit_overleaf_upload.zip` directly to Overleaf (`New Project → Upload Project`) and recompile `main.tex`.
