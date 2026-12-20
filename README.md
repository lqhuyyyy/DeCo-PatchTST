# DeCo-PatchTST: Lightweight Decoupled Gossip and Dual-Scope Continual Consolidation for Week-Ahead Residential Load Forecasting

Anonymous code repository for **DeCo-PatchTST** — a communication-efficient **Decentralized Federated Continual Learning (DFCL)** framework for week-ahead ($L = 336 \rightarrow H = 336$, $\Delta t = 30\text{ min}$) residential electricity load and rooftop solar PV forecasting.

---

## Method Overview

1. **Decoupled Factorized Patch Architecture (`src/models.py` — `DeCoPatchTST`):**
   - **Shared Pre-LayerNorm Temporal Backbone ($\theta_i$, `70.8K` params, `138.4 KB` FP16):** Channel-independent patching ($P=16, S=8 \rightarrow 42$ tokens) + 2-layer Pre-LayerNorm Transformer encoder exchanged over P2P (`13.7x` smaller than original `PatchTST`, `5.0–5.3x` smaller than `iTransformer`/`TSMixer`).
   - **Strictly On-Device Local Module ($\phi_i$, `6.5K` params, never transmitted):** Local `RevIN` + Factorized Patch-to-Patch Head (`21 × 16`) with cyclical calendar fusion and optional zero-parameter physical `ReLU` clamping (`non_negative=True`) for solar PV generation (`GG`).
2. **Dual-Scope Continual Consolidation & Fisher-Guided Gossip (`src/dfcl_engine.py`):**
   - **Dual-Scope EWC (`estimate_dual_fisher`):** Estimates diagonal Fisher importance for *both* shared backbone $\theta_i$ and local head $\phi_i$ in a single backward pass (`0 KB` extra P2P communication, keeping local Fisher strictly on-device).
   - **Similarity-Weighted Fisher-Guided P2P Gossip (`aggregate_fisher_guided_gossip`):** Weights peer backbone updates via cosine update similarity and normalized backbone Fisher importance (`173.0 KB` amortized FP16/round), paired with an optional tiny on-device replay buffer ($|B| \in \{0, 4, 12\}$).

---

## Repository Structure

```text
DeCo-PatchTST/
├── src/
│   ├── config.py          # Protocol constants (L=336, H=336, 8 seasons, P2P graph params)
│   ├── preprocess.py      # Deterministic preprocessing & domain-aware P2P graph builder
│   ├── dataset.py         # Leakage-free 8-season sliding-window loader (standard & rolling stride=48)
│   ├── metrics.py         # MAE, RMSE, sMAPE, Skill, AVG/BWT/Y2-Reentry & FP16 comm accounting
│   ├── models.py          # DeCoPatchTST (+ReLU), PatchTSTOriginal, iTransformer, TSMixer, DLinear, DirectLSTM
│   ├── dfcl_engine.py     # DFCL engine (Fisher-Gossip, Dual-Scope EWC, FedAvg, FedProx, FedAvg+CL, Ablations)
│   └── verify_and_eda.py  # Dataset integrity check & Seasonal Naive floor
├── notebooks/
│   ├── 01_baselines_benchmark.ipynb                    # Axis A architecture baselines
│   ├── 02_deco_patchtst_dfcl_and_plots.ipynb           # Axis B 8-season DFCL & hyperparameter sensitivity
│   ├── 03a_stats_and_rolling.ipynb                     # 5-seed Axis A, rolling-origin & paired Wilcoxon tests
│   ├── 03b_component_ablation_and_transfer.ipynb       # 7-variant component ablation & cross-hemisphere transfer
│   ├── 04a_packageA_sota_and_dual_ewc.ipynb            # SOTA baselines, FedProx/FedAvg+CL, PV ReLU & Dual-Scope EWC
│   └── 04b_packageA_full3seed_roll48_noniid_sens.ipynb # Full 3-seed Roll48, Non-IID & 3-seed sensitivity grid
└── requirements.txt
```

---

## Datasets & Reproduction

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download public raw datasets:**
   - **Smart Meters in London (UK Power Networks):** Download from Kaggle (`jeanmidev/smart-meters-in-london`) and extract into `London Data/`.
   - **Ausgrid Solar Home Electricity Data (2010–2013):** Download from Ausgrid (`https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip`) and extract into `ausgrid-solar-data-master/`.
3. **Run deterministic preprocessing & P2P graph construction:**
   ```bash
   python -m src.preprocess
   python -m src.verify_and_eda
   ```
4. **Run GPU experiments:** Execute `notebooks/01` through `04b` (notebooks `04a`/`04b` natively distribute isolated workers across multi-GPU setups with automatic single-GPU fallback).
