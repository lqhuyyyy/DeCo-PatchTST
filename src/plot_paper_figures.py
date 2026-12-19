"""
Generate final polished ACM 2-column publication-ready figures (300 DPI PNG + vector PDF)
incorporating ALL verified Kaggle runs (01, 02, 03a, 03b, and Package A 04a + 04b).

Outputs saved to paper_figures/ (and synced to paper_draft/figures/):
  - fig1_architecture_pareto.(png|pdf)          [5-Seed Axis A incl. iTransformer, TSMixer & PV ReLU]
  - fig2_forgetting_heatmaps.(png|pdf)          [8x8 continual error matrices R_ij]
  - fig3_continual_retention_and_reentry.(png|pdf)
  - fig4_london_noniid_tariff_drift.(png|pdf)   [Multi-Seed Non-IID incl. FedProx & FedAvg+CL]
  - fig5_component_ablation.(png|pdf)           [7-Variant Isolated Ablation, 3 Seeds +/- 95% CI]
  - fig6_dual_ewc_budget_sweep.(png|pdf)        [NEW: Dual-Scope EWC + Replay Budget Sweep (3 Seeds)]
  - fig7_sensitivity_fisher_ewc.(png|pdf)       [UPGRADED: Full 3-Seed 4x4 Sensitivity Heatmap]
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AXISA_DIR = os.path.join(ROOT, "results_axisA", "results_axisA")
DFCL_DIR = os.path.join(ROOT, "results_dfcl", "results_dfcl")
RIGOR_A_DIR = os.path.join(ROOT, "results_rigor_03a", "results_rigor_03a")
RIGOR_B_DIR = os.path.join(ROOT, "results_rigor_03b", "results_rigor_03b")
PKGA_A_DIR = os.path.join(ROOT, "results_pkgA_04a")
DRAFT_DIR = os.path.join(ROOT, "paper_draft")
OUT_DIR = os.path.join(ROOT, "paper_figures")
DRAFT_FIG_DIR = os.path.join(ROOT, "paper_draft", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DRAFT_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_both(fig, stem: str):
    for target_dir in (OUT_DIR, DRAFT_FIG_DIR):
        fig.savefig(os.path.join(target_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(target_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {stem}.png & .pdf")


# ---------------------------------------------------------------------------
# FIGURE 1: 5-Seed Axis A Accuracy Gain & Pareto Frontier (incl. iTransformer, TSMixer, PV ReLU)
# ---------------------------------------------------------------------------
def make_fig1():
    df_5s = pd.read_csv(os.path.join(RIGOR_A_DIR, "axisA_5seed_summary_ci.csv"))
    df_sota = pd.read_csv(os.path.join(PKGA_A_DIR, "axisA_sota_5seed_ci.csv"))
    df_all = pd.concat(
        [df_5s, df_sota[df_sota["Model"].isin(["iTransformer", "TSMixer", "DeCoPatchTST_NonNeg"])]],
        ignore_index=True,
    )
    df_par = pd.read_csv(os.path.join(AXISA_DIR, "axisA_model_complexity.csv"))
    df_sota_c = pd.read_csv(os.path.join(PKGA_A_DIR, "axisA_sota_complexity.csv"))

    kb_map = {
        "DLinear": float(df_par[df_par["Model"] == "DLinear"]["Shared_Msg_KB_FP16"].iloc[0]),
        "DirectLSTM": float(df_par[df_par["Model"] == "DirectLSTM"]["Shared_Msg_KB_FP16"].iloc[0]),
        "PatchTSTOriginal": float(df_par[df_par["Model"] == "PatchTSTOriginal"]["Shared_Msg_KB_FP16"].iloc[0]),
        "iTransformer": float(df_sota_c[df_sota_c["Model"] == "iTransformer"]["P2P_Msg_KB_FP16"].iloc[0]),
        "TSMixer": float(df_sota_c[df_sota_c["Model"] == "TSMixer"]["P2P_Msg_KB_FP16"].iloc[0]),
        "DeCoPatchTST": float(df_par[df_par["Model"] == "DeCoPatchTST (Proposed)"]["Shared_Msg_KB_FP16"].iloc[0]),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=300)

    datasets_order = ["London_energy", "Ausgrid_GC", "Ausgrid_GG", "Ausgrid_Net_Load"]
    ds_labels = ["London\n(Load)", "Ausgrid\n(GC)", "Ausgrid\n(PV GG)", "Ausgrid\n(Net Load)"]
    models_order = ["LightGBM", "DLinear", "DirectLSTM", "PatchTSTOriginal", "iTransformer", "TSMixer", "DeCoPatchTST"]
    short_labels = ["LightGBM (Cent.)", "DLinear", "DirectLSTM", "PatchTST (Orig.)", "iTransformer", "TSMixer", "DeCoPatchTST (Ours)"]
    colors = ["#64748b", "#2563eb", "#f59e0b", "#7c3aed", "#0891b2", "#16a34a", "#dc2626"]

    x = np.arange(len(datasets_order))
    width = 0.115
    for i, (m_name, lbl) in enumerate(zip(models_order, short_labels)):
        vals = []
        for ds in datasets_order:
            # Show DeCoPatchTST (+ReLU on PV GG hatched overlay) cleanly
            vals.append(float(df_all[(df_all["Dataset"] == ds) & (df_all["Model"] == m_name)]["Skill_%"].iloc[0]))
        bars = axes[0].bar(
            x + (i - 3) * width, vals, width=width, label=lbl,
            color=colors[i], edgecolor="#1e293b", linewidth=0.5, zorder=3,
        )
        if m_name == "DeCoPatchTST":
            # Add physical ReLU overlay bar on PV GG
            nn_skill = float(df_all[(df_all["Dataset"] == "Ausgrid_GG") & (df_all["Model"] == "DeCoPatchTST_NonNeg")]["Skill_%"].iloc[0])
            bx = bars[2].get_x()
            axes[0].bar(
                bx + width / 2.0, nn_skill - vals[2], bottom=vals[2], width=width,
                color="#fca5a5", edgecolor="#991b1b", linewidth=0.8, hatch="///", zorder=4,
                label="DeCoPatchTST (+ReLU PV)",
            )
            for idx_b, (b, v) in enumerate(zip(bars, vals)):
                top_v = nn_skill if idx_b == 2 else v
                ts_v = float(df_all[(df_all["Dataset"] == datasets_order[idx_b]) & (df_all["Model"] == "TSMixer")]["Skill_%"].iloc[0])
                lbl_y = max(top_v, ts_v) + 0.55 if idx_b != 2 else top_v + 0.55
                axes[0].text(
                    b.get_x() + b.get_width() * 0.62, lbl_y,
                    f"{top_v:.1f}%", ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold", color="#991b1b",
                )

    axes[0].axhline(0, color="#0f172a", linewidth=0.9, zorder=5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylim(-4.2, 22.0)
    axes[0].set_ylabel("5-Seed Forecast Skill vs. Seasonal Naive (%)")
    axes[0].set_title("(a) Week-Ahead (H = 336) Accuracy Gain (5 Seeds)", pad=10)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--", zorder=0)
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=4,
        frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4,
    )

    # Panel (b): Pareto Frontier (5-Seed Mean Skill across 4 tasks vs FP16 Payload KB)
    # Include both unconstrained DeCoPatchTST and DeCoPatchTST (+ReLU on PV GG)
    deco_uncon_sk = float(df_all[df_all["Model"] == "DeCoPatchTST"]["Skill_%"].mean())
    deco_relu_sk = float(np.mean([
        float(df_all[(df_all["Dataset"] == "London_energy") & (df_all["Model"] == "DeCoPatchTST")]["Skill_%"].iloc[0]),
        float(df_all[(df_all["Dataset"] == "Ausgrid_GC") & (df_all["Model"] == "DeCoPatchTST")]["Skill_%"].iloc[0]),
        float(df_all[(df_all["Dataset"] == "Ausgrid_GG") & (df_all["Model"] == "DeCoPatchTST_NonNeg")]["Skill_%"].iloc[0]),
        float(df_all[(df_all["Dataset"] == "Ausgrid_Net_Load") & (df_all["Model"] == "DeCoPatchTST")]["Skill_%"].iloc[0]),
    ]))

    neural_models = [
        ("DLinear", "DLinear", "#2563eb", "o", 95, (8, -14)),
        ("DirectLSTM", "DirectLSTM", "#f59e0b", "s", 95, (10, -4)),
        ("PatchTSTOriginal", "PatchTST (Orig.)", "#7c3aed", "D", 95, (-128, -18)),
        ("iTransformer", "iTransformer", "#0891b2", "^", 105, (8, -14)),
        ("TSMixer", "TSMixer", "#16a34a", "v", 105, (8, 5)),
    ]
    axes[1].spines["top"].set_visible(True)
    axes[1].spines["right"].set_visible(True)
    for m_key, m_lbl, col, mk, sz, offset in neural_models:
        sk = float(df_all[df_all["Model"] == m_key]["Skill_%"].mean())
        kb = kb_map[m_key]
        axes[1].scatter(kb, sk, s=sz, color=col, marker=mk, edgecolors="#0f172a", linewidth=0.8, zorder=5)
        axes[1].annotate(
            f"{m_lbl}\n({kb:.0f} KB, {sk:.1f}%)",
            (kb, sk), textcoords="offset points", xytext=offset, fontsize=7.6, color="#1e293b",
        )

    kb_deco = kb_map["DeCoPatchTST"]
    axes[1].scatter(kb_deco, deco_uncon_sk, s=220, color="#f87171", marker="*", edgecolors="#7f1d1d", linewidth=0.9, zorder=6)
    axes[1].annotate(
        f"DeCoPatchTST\n({kb_deco:.0f} KB, {deco_uncon_sk:.1f}%)",
        (kb_deco, deco_uncon_sk), textcoords="offset points", xytext=(14, -4), fontsize=7.8,
        fontweight="bold", color="#991b1b",
    )
    axes[1].scatter(kb_deco, deco_relu_sk, s=290, color="#dc2626", marker="*", edgecolors="#0f172a", linewidth=0.9, zorder=7)
    axes[1].annotate(
        f"DeCoPatchTST (+ReLU PV)\n({kb_deco:.0f} KB, {deco_relu_sk:.1f}%)",
        (kb_deco, deco_relu_sk), textcoords="offset points", xytext=(14, -4), fontsize=8.0,
        fontweight="bold", color="#7f1d1d",
    )

    axes[1].annotate(
        "", xy=(kb_deco * 1.15, deco_uncon_sk - 0.65),
        xytext=(kb_map["PatchTSTOriginal"] * 0.86, float(df_all[df_all["Model"] == "PatchTSTOriginal"]["Skill_%"].mean()) + 0.35),
        arrowprops=dict(arrowstyle="->", color="#dc2626", linestyle="--", lw=1.2, alpha=0.65),
    )
    axes[1].text(
        680, 9.95, "13.7× lighter vs. PatchTST\n5.0–5.3× lighter vs. SOTA", color="#b91c1c", fontsize=7.6,
        fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.8),
    )

    axes[1].set_xscale("log")
    axes[1].set_xlim(95, 3100)
    axes[1].set_ylim(5.8, 16.5)
    axes[1].set_xlabel("Transmitted Payload per P2P Message (KB, FP16, log scale)")
    axes[1].set_ylabel("5-Seed Mean Skill Across 4 Benchmarks (%)")
    axes[1].set_title("(b) Communication–Accuracy Pareto Frontier", pad=10)
    axes[1].grid(True, which="both", alpha=0.25, linestyle="--")

    fig.subplots_adjust(top=0.78, wspace=0.25)
    save_both(fig, "fig1_architecture_pareto")


# ---------------------------------------------------------------------------
# FIGURE 2: 8x8 Continual Forgetting Matrix Heatmaps
# ---------------------------------------------------------------------------
def make_fig2():
    mats = np.load(os.path.join(DFCL_DIR, "dfcl_matrices.npz"))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.2), dpi=300)
    s_labels = [f"S{i+1}" for i in range(8)]

    pairs = [
        ("London_energy", "Local_Naive_CL", "(a) London — Local Naive CL"),
        ("London_energy", "DeCo_PatchTST_Proposed", "(b) London — DeCo-PatchTST (Proposed)"),
        ("Ausgrid_Net_Load", "Local_Naive_CL", "(c) Ausgrid Net Load — Local Naive CL"),
        ("Ausgrid_Net_Load", "DeCo_PatchTST_Proposed", "(d) Ausgrid Net Load — DeCo-PatchTST (Proposed)"),
    ]
    for idx_p, (ds_tag, p_name, title) in enumerate(pairs):
        ax = axes[idx_p // 2, idx_p % 2]
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        R = mats[f"{ds_tag}__{p_name}__R_mae"]
        R_n = mats[f"{ds_tag}__Local_Naive_CL__R_mae"]
        R_p = mats[f"{ds_tag}__DeCo_PatchTST_Proposed__R_mae"]
        vmin, vmax = min(R_n.min(), R_p.min()), max(R_n.max(), R_p.max())

        im = ax.imshow(R, cmap="YlOrRd", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(8)); ax.set_xticklabels(s_labels)
        ax.set_yticks(range(8)); ax.set_yticklabels([f"After {s}" for s in s_labels])
        ax.set_xlabel("Evaluated Season Test Split (j)")
        ax.set_ylabel("Training Stage (i)")
        ax.axvline(3.5, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.axhline(3.5, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.65)

        avg_val = float(R[-1].mean())
        bwt_val = float(np.mean([R[j, j] - R[-1, j] for j in range(7)]))
        ax.set_title(f"{title}\nAVG = {avg_val:.4f}, BWT = {bwt_val:+.4f}", pad=8)

        for i in range(8):
            for j in range(8):
                ax.text(
                    j, i, f"{R[i, j]:.3f}", ha="center", va="center", fontsize=7.4,
                    fontweight="bold" if i == 7 else "normal",
                    color="white" if R[i, j] > (vmin + 0.60 * (vmax - vmin)) else "#0f172a",
                )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("MAE (kWh / 30 min)", fontsize=8.0)

    plt.tight_layout()
    save_both(fig, "fig2_forgetting_heatmaps")


# ---------------------------------------------------------------------------
# FIGURE 3: 2-Year Continual Retention & Zero-Shot Forward Transition
# ---------------------------------------------------------------------------
def make_fig3():
    mats = np.load(os.path.join(DFCL_DIR, "dfcl_matrices.npz"))
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), dpi=300)
    paradigms_style = [
        ("Local_Static", "Local Static", "--", "#94a3b8", "o", 1.5, 5.0),
        ("Local_Naive_CL", "Local Naive CL", "-.", "#f59e0b", "s", 1.7, 5.2),
        ("Centralized_FedAvg", "Centralized FedAvg", ":", "#6366f1", "v", 1.7, 5.5),
        ("Standard_Gossip", "Standard Gossip", ":", "#0284c7", "^", 1.7, 5.5),
        ("DeCo_PatchTST_Proposed", "DeCo-PatchTST (Proposed)", "-", "#dc2626", "*", 2.5, 9.0),
        ("Joint_Offline_Oracle", "Joint Offline Oracle", "--", "#10b981", "d", 1.7, 5.2),
    ]

    xs_fwd = np.arange(1, 8)
    for col_i, (ds_tag, title) in enumerate([
        ("London_energy", "(a) London: Zero-Shot Forward MAE Entering Season m"),
        ("Ausgrid_Net_Load", "(b) Ausgrid Net Load: Zero-Shot Forward MAE Entering Season m"),
    ]):
        ax = axes[0, col_i]
        for p_key, p_lbl, ls, col, mk, lw, ms in paradigms_style:
            R = mats[f"{ds_tag}__{p_key}__R_mae"]
            ax.plot(xs_fwd, [R[m - 1, m] for m in range(1, 8)], linestyle=ls, color=col, marker=mk, linewidth=lw, markersize=ms, label=p_lbl)
        ax.axvline(4, color="#334155", linestyle="--", alpha=0.65, lw=1.0)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.08 * (ymax - ymin))
        ax.text(
            4.12, ymax + 0.02 * (ymax - ymin), "Year 2 Re-entry\n(S5 Winter)",
            fontsize=8.0, color="#1e293b", va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.9),
        )
        ax.set_xticks(xs_fwd); ax.set_xticklabels([f"S{m}→S{m+1}" for m in range(1, 8)])
        ax.set_ylabel("Zero-Shot MAE (kWh / 30m)"); ax.set_title(title, pad=8)
        ax.grid(True, alpha=0.25, linestyle="--")

    xs_all = np.arange(8)
    for col_i, (ds_tag, title) in enumerate([
        ("London_energy", "(c) London: Final Retention Profile After S8 (S1–S8)"),
        ("Ausgrid_Net_Load", "(d) Ausgrid Net Load: Final Retention Profile After S8 (S1–S8)"),
    ]):
        ax = axes[1, col_i]
        for p_key, p_lbl, ls, col, mk, lw, ms in paradigms_style:
            R = mats[f"{ds_tag}__{p_key}__R_mae"]
            ax.plot(xs_all, R[7, :], linestyle=ls, color=col, marker=mk, linewidth=lw, markersize=ms, label=p_lbl)
        ax.axvline(3.5, color="#334155", linestyle="--", alpha=0.65, lw=1.0)
        ax.set_xticks(xs_all); ax.set_xticklabels([f"S{j+1}" for j in range(8)])
        ax.set_xlabel("Evaluated Season Split (Year 1: S1–S4 | Year 2: S5–S8)")
        ax.set_ylabel("Final MAE After S8 (kWh / 30m)"); ax.set_title(title, pad=8)
        ax.grid(True, alpha=0.25, linestyle="--")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=6, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.3)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig3_continual_retention_and_reentry")


# ---------------------------------------------------------------------------
# FIGURE 4: Multi-Seed London Non-IID ACORN Fairness & 2013 Dynamic Tariff Shift
# ---------------------------------------------------------------------------
def make_fig4():
    df_sub = pd.read_csv(os.path.join(DRAFT_DIR, "london_noniid_3seed_full.csv")).set_index("Paradigm")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=300)

    sub_p = [
        "Local_Naive_CL",
        "Centralized_FedAvg",
        "Centralized_FedProx",
        "Centralized_FedAvg_CL",
        "Standard_Gossip",
        "DeCo_PatchTST_Proposed",
    ]
    sub_lbl = [
        "Local Naive CL",
        "Centralized FedAvg",
        "Centralized FedProx",
        "Centralized FedAvg+CL",
        "Standard Gossip",
        "DeCo-PatchTST (Ours)",
    ]
    sub_c = ["#f59e0b", "#6366f1", "#8b5cf6", "#0d9488", "#0284c7", "#dc2626"]

    acorn_groups = ["Affluent", "Comfortable", "Adversity"]
    x = np.arange(len(acorn_groups)); w = 0.132
    for i, (p_key, p_lbl) in enumerate(zip(sub_p, sub_lbl)):
        vals = [float(df_sub.loc[p_key, f"{g}_mean"]) for g in acorn_groups]
        bars = axes[0].bar(x + (i - 2.5) * w, vals, width=w, color=sub_c[i], label=p_lbl, edgecolor="#1e293b", lw=0.5, zorder=3)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.0008, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, rotation=90,
                         fontweight="bold" if i == 5 else "normal", color="#991b1b" if i == 5 else "#1e293b")
    axes[0].set_xticks(x); axes[0].set_xticklabels(["Affluent\n(n=15)", "Comfortable\n(n=15)", "Adversity\n(n=15)"])
    axes[0].set_ylim(0.092, 0.165); axes[0].set_ylabel("3-Seed 8-Season MAE (kWh / 30 min)")
    axes[0].set_title("(a) Fairness Across Non-IID ACORN Groups (3 Seeds)", pad=10)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--", zorder=0)

    tariffs = ["Std_Y2", "dToU_Y2"]; x2 = np.arange(len(tariffs))
    for i, (p_key, p_lbl) in enumerate(zip(sub_p, sub_lbl)):
        vals = [float(df_sub.loc[p_key, f"{t}_mean"]) for t in tariffs]
        bars = axes[1].bar(x2 + (i - 2.5) * w, vals, width=w, color=sub_c[i], label=p_lbl, edgecolor="#1e293b", lw=0.5, zorder=3)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2.0, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=6.8, rotation=90,
                         fontweight="bold" if i == 5 else "normal", color="#991b1b" if i == 5 else "#1e293b")
    axes[1].annotate("−6.2% vs. FedAvg (p=0.017)\n−5.3% vs. FedAvg+CL", xy=(1 + 2.5 * w, 0.1172), xytext=(1 + 0.15 * w, 0.1282),
                     ha="center", fontsize=7.6, fontweight="bold", color="#b91c1c",
                     arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
                     bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5", lw=0.8))
    axes[1].set_xticks(x2); axes[1].set_xticklabels(["Standard Flat Tariff\n(Std, n=30)", "Dynamic Tariff Activated 2013\n(dToU, n=15)"])
    axes[1].set_ylim(0.106, 0.133); axes[1].set_ylabel("Year-2 (2013) MAE (kWh / 30 min)")
    axes[1].set_title("(b) Adaptation Under 2013 Dynamic Tariff Shift (Multi-Seed)", pad=10)
    axes[1].grid(axis="y", alpha=0.28, linestyle="--", zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=6, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_both(fig, "fig4_london_noniid_tariff_drift")


# ---------------------------------------------------------------------------
# FIGURE 5: 7-Variant Component Isolation Ablation (3 Seeds +/- 95% CI)
# ---------------------------------------------------------------------------
def make_fig5_ablation():
    df_abl = pd.read_csv(os.path.join(RIGOR_B_DIR, "component_ablation_7var_3seed.csv"))
    variants = [
        ("V1_RandomGraph_Decoupled", "V1: Random Graph"),
        ("V2_DomainGraph_Decoupled", "V2: Domain Graph"),
        ("V3_Domain_Cosine", "V3: +Cosine"),
        ("V4_Domain_Cosine_EWC", "V4: +EWC"),
        ("V5_ReplayFree_EWC_Fisher", "V5: +EWC+Fisher\n(No Replay)"),
        ("V6_Domain_Cosine_Replay", "V6: +Tiny Replay"),
        ("V7_Full_DeCo_PatchTST", "V7: Full\nDeCo-PatchTST"),
    ]
    colors = ["#94a3b8", "#64748b", "#38bdf8", "#6366f1", "#8b5cf6", "#f59e0b", "#dc2626"]
    tasks = [
        ("London_energy", "(a) London Load (45 HH)", (0.114, 0.123)),
        ("Ausgrid_GC", "(b) Ausgrid GC (60 HH)", (0.152, 0.170)),
        ("Ausgrid_Net_Load", "(c) Ausgrid Net Load (60 HH)", (0.184, 0.204)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300)
    x = np.arange(len(variants))
    for ax, (ds, title, ylim) in zip(axes, tasks):
        sub = df_abl[df_abl["Dataset"] == ds].set_index("Variant")
        means = [float(sub.loc[v, "AVG_MAE_mean"]) for v, _ in variants]
        cis = [float(sub.loc[v, "AVG_MAE_ci95"]) for v, _ in variants]
        bars = ax.bar(x, means, yerr=cis, capsize=3, color=colors, edgecolor="#1e293b", lw=0.6, error_kw=dict(ecolor="#0f172a", lw=0.9), zorder=3)
        for i, (b, m, c) in enumerate(zip(bars, means, cis)):
            ax.text(b.get_x() + b.get_width() / 2.0, m + c + (ylim[1] - ylim[0]) * 0.025, f"{m:.4f}",
                    ha="center", va="bottom", fontsize=7.0, rotation=90,
                    fontweight="bold" if i == 6 else "normal",
                    color="#991b1b" if i == 6 else "#1e293b")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in variants], rotation=32, ha="right", fontsize=7.8)
        ax.set_ylim(ylim[0], ylim[1] + (ylim[1] - ylim[0]) * 0.18)
        ax.set_ylabel("3-Seed 8S AVG MAE ± 95% CI")
        ax.set_title(title, pad=8)
        ax.grid(axis="y", alpha=0.28, linestyle="--", zorder=0)

    plt.tight_layout()
    save_both(fig, "fig5_component_ablation")


# ---------------------------------------------------------------------------
# FIGURE 6 (NEW): Dual-Scope EWC (Backbone + Local-Head EWC) & Replay Budget Sweep
# ---------------------------------------------------------------------------
def make_fig6_dual_ewc():
    df_d = pd.read_csv(os.path.join(PKGA_A_DIR, "dual_ewc_replay_sweep_3seed.csv"))
    df_v7 = pd.read_csv(os.path.join(RIGOR_B_DIR, "component_ablation_7var_3seed.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=300)
    specs = [
        ("London_energy", "(a) London Load (N=45, 3 Seeds)", (0.1145, 0.1232),
         ["p=4.5e-7***", "p=3.2e-5***", "p=1.4e-5***"]),
        ("Ausgrid_GC", "(b) Ausgrid GC (N=60, 3 Seeds)", (0.1530, 0.1705),
         ["p=3.0e-9***", "p=0.0011**", "p=0.0014**"]),
    ]

    x = np.arange(3)  # |B|=0, |B|=4, |B|=12
    w = 0.34
    for ax, (ds, title, ylim, p_tags) in zip(axes, specs):
        sub_d = df_d[df_d["Dataset"] == ds].set_index("Variant")
        v7_row = df_v7[(df_v7["Dataset"] == ds) & (df_v7["Variant"] == "V7_Full_DeCo_PatchTST")].iloc[0]

        base_m = [
            float(sub_d.loc["B0_BackboneEWC_Only", "AVG_MAE_mean"]),
            float(sub_d.loc["B4_ReplayOnly", "AVG_MAE_mean"]),
            float(v7_row["AVG_MAE_mean"]),
        ]
        base_ci = [
            float(sub_d.loc["B0_BackboneEWC_Only", "AVG_MAE_ci95"]),
            float(sub_d.loc["B4_ReplayOnly", "AVG_MAE_ci95"]),
            float(v7_row["AVG_MAE_ci95"]),
        ]
        dual_m = [
            float(sub_d.loc["B0_DualScopeEWC", "AVG_MAE_mean"]),
            float(sub_d.loc["B4_DualScopeEWC_Replay", "AVG_MAE_mean"]),
            float(sub_d.loc["B12_DualScopeEWC_Full", "AVG_MAE_mean"]),
        ]
        dual_ci = [
            float(sub_d.loc["B0_DualScopeEWC", "AVG_MAE_ci95"]),
            float(sub_d.loc["B4_DualScopeEWC_Replay", "AVG_MAE_ci95"]),
            float(sub_d.loc["B12_DualScopeEWC_Full", "AVG_MAE_ci95"]),
        ]

        b1 = ax.bar(x - w / 2, base_m, width=w, yerr=base_ci, capsize=3.5, color="#94a3b8", edgecolor="#1e293b", lw=0.7,
                    label="Without Local-Head EWC (Backbone-Only / Replay-Only)", zorder=3)
        b2 = ax.bar(x + w / 2, dual_m, width=w, yerr=dual_ci, capsize=3.5, color="#dc2626", edgecolor="#1e293b", lw=0.7,
                    label="Dual-Scope EWC + Fisher-Gossip (0 KB Extra Comm)", zorder=3)

        span = ylim[1] - ylim[0]
        for idx in range(3):
            ax.text(x[idx] - w / 2, base_m[idx] + base_ci[idx] + span * 0.015, f"{base_m[idx]:.4f}",
                    ha="center", va="bottom", fontsize=7.4, color="#334155")
            ax.text(x[idx] + w / 2, dual_m[idx] + dual_ci[idx] + span * 0.015, f"{dual_m[idx]:.4f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991b1b")
            top_y = max(base_m[idx] + base_ci[idx], dual_m[idx] + dual_ci[idx]) + span * 0.095
            ax.text(x[idx], top_y, p_tags[idx], ha="center", va="bottom", fontsize=7.6,
                    fontweight="bold", color="#b91c1c",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec="#fca5a5", lw=0.7))

        ax.set_xticks(x)
        ax.set_xticklabels([
            "Zero Replay (|B|=0)\n0 KB Local History",
            "Tight Budget (|B|≤4)\n16.5 KB (1-Yr Cycle)",
            "Full Budget (|B|≤12)\n49.5 KB (Default)",
        ], fontsize=8.2)
        ax.set_ylim(ylim[0], ylim[1] + span * 0.16)
        ax.set_ylabel("3-Seed 8S AVG MAE ± 95% CI")
        ax.set_title(title, pad=10)
        ax.grid(axis="y", alpha=0.28, linestyle="--", zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.4)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_both(fig, "fig6_dual_ewc_budget_sweep")


# ---------------------------------------------------------------------------
# FIGURE 7 (UPGRADED TO 3 SEEDS): Hyperparameter Sensitivity Heatmaps
# ---------------------------------------------------------------------------
def make_fig7_sensitivity():
    df_s = pd.read_csv(os.path.join(DRAFT_DIR, "sensitivity_fisher_ewc_london_3seed.csv"))
    piv_avg = df_s.pivot(index="fisher_beta", columns="lambda_ewc", values="AVG_MAE_mean")
    piv_re = df_s.pivot(index="fisher_beta", columns="lambda_ewc", values="Y2_Reentry_mean")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=300)
    configs = [
        (piv_avg, "(a) 3-Seed AVG MAE (Variation 0.28%)", "YlGnBu_r"),
        (piv_re, "(b) 3-Seed Year-2 Re-entry MAE (Monotonic)", "YlOrRd"),
    ]
    for ax, (piv, title, cmap) in zip(axes, configs):
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        mat = piv.to_numpy()
        im = ax.imshow(mat, cmap=cmap)
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f"{r:.1f}" for r in piv.index])
        ax.set_xlabel(r"EWC Consolidation Weight ($\lambda_{\mathrm{ewc}}$)")
        ax.set_ylabel(r"Fisher Gossip Strength ($\beta$)")
        ax.set_title(title, pad=8)

        best_r, best_c = np.unravel_index(np.argmin(mat), mat.shape)
        vmin, vmax = mat.min(), mat.max()
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                norm_v = (mat[r, c] - vmin) / max(vmax - vmin, 1e-12)
                is_dark = (norm_v > 0.62) if cmap == "YlOrRd" else (norm_v < 0.35)
                ax.text(c, r, f"{mat[r, c]:.5f}", ha="center", va="center", fontsize=8.0,
                        fontweight="bold" if (r == best_r and c == best_c) else "normal",
                        color="white" if is_dark else "#0f172a")
        ax.add_patch(Rectangle((best_c - 0.5, best_r - 0.5), 1, 1, fill=False, edgecolor="#dc2626", linewidth=2.2))
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("3-Seed Mean MAE (kWh / 30 min)", fontsize=8.0)

    plt.tight_layout()
    save_both(fig, "fig7_sensitivity_fisher_ewc")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5_ablation()
    make_fig6_dual_ewc()
    make_fig7_sensitivity()
    print(f"\nAll 7 updated ACM figures saved to {OUT_DIR} and synced to {DRAFT_FIG_DIR}")


if __name__ == "__main__":
    main()
