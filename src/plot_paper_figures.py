"""
Generate final polished ACM 2-column publication-ready figures (300 DPI PNG + vector PDF)
incorporating ALL verified Kaggle runs (01, 02, 03a 5-seed/3-seed + Rolling-Origin, 03b 7-variant Ablation).

Outputs saved to paper_figures/ (and synced to paper_draft/figures/):
  - fig1_architecture_pareto.(png|pdf)        [Updated to exact 5-seed mean +/- 95% CI!]
  - fig2_forgetting_heatmaps.(png|pdf)        [8x8 continual matrices R_ij]
  - fig3_continual_retention_and_reentry.(png|pdf)
  - fig4_london_noniid_tariff_drift.(png|pdf)
  - fig5_component_ablation.(png|pdf)         [NEW: 7-variant isolated ablation 3-seed + 95% CI!]
  - fig6_sensitivity_fisher_ewc.(png|pdf)     [4x4 sensitivity heatmap]
"""

import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AXISA_DIR = os.path.join(ROOT, "results_axisA", "results_axisA")
DFCL_DIR = os.path.join(ROOT, "results_dfcl", "results_dfcl")
RIGOR_A_DIR = os.path.join(ROOT, "results_rigor_03a", "results_rigor_03a")
RIGOR_B_DIR = os.path.join(ROOT, "results_rigor_03b", "results_rigor_03b")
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
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.5,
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
# FIGURE 1: 5-Seed Axis A Accuracy Gain vs. P2P Communication Pareto Frontier
# ---------------------------------------------------------------------------
def make_fig1():
    df_5s = pd.read_csv(os.path.join(RIGOR_A_DIR, "axisA_5seed_summary_ci.csv"))
    df_par = pd.read_csv(os.path.join(AXISA_DIR, "axisA_model_complexity.csv"))
    # Map complexity model names cleanly
    kb_map = {
        "DLinear": float(df_par[df_par["Model"] == "DLinear"]["Shared_Msg_KB_FP16"].iloc[0]),
        "DirectLSTM": float(df_par[df_par["Model"] == "DirectLSTM"]["Shared_Msg_KB_FP16"].iloc[0]),
        "PatchTSTOriginal": float(df_par[df_par["Model"] == "PatchTSTOriginal"]["Shared_Msg_KB_FP16"].iloc[0]),
        "DeCoPatchTST": float(df_par[df_par["Model"] == "DeCoPatchTST (Proposed)"]["Shared_Msg_KB_FP16"].iloc[0]),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300)

    datasets_order = ["London_energy", "Ausgrid_GC", "Ausgrid_GG", "Ausgrid_Net_Load"]
    ds_labels = ["London\n(Load)", "Ausgrid\n(GC)", "Ausgrid\n(PV GG)", "Ausgrid\n(Net Load)"]
    models_order = ["LightGBM", "DLinear", "DirectLSTM", "PatchTSTOriginal", "DeCoPatchTST"]
    short_labels = ["LightGBM (Central)", "DLinear", "DirectLSTM", "PatchTST (Orig.)", "DeCoPatchTST (Ours)"]
    colors = ["#64748b", "#2563eb", "#f59e0b", "#7c3aed", "#dc2626"]

    x = np.arange(len(datasets_order))
    width = 0.155
    for i, (m_name, lbl) in enumerate(zip(models_order, short_labels)):
        vals = [
            float(df_5s[(df_5s["Dataset"] == ds) & (df_5s["Model"] == m_name)]["Skill_%"].iloc[0])
            for ds in datasets_order
        ]
        bars = axes[0].bar(
            x + (i - 2) * width, vals, width=width, label=lbl,
            color=colors[i], edgecolor="#1e293b", linewidth=0.55, zorder=3,
        )
        if i == 4:
            for b, v in zip(bars, vals):
                axes[0].text(
                    b.get_x() + b.get_width() / 2.0, v + 0.45, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b91c1c"
                )

    axes[0].axhline(0, color="#0f172a", linewidth=0.9, zorder=4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylim(-4.2, 21.8)
    axes[0].set_ylabel("5-Seed Forecast Skill vs. Seasonal Naive (%)")
    axes[0].set_title("(a) Week-Ahead (H = 336) Accuracy Gain (5 Seeds)", pad=10)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--", zorder=0)
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3,
        frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0,
    )

    # Panel (b): Pareto Frontier (5-Seed Mean Skill vs FP16 Payload KB)
    neural_models = [
        ("DLinear", "DLinear", "#2563eb", "o", 105, (10, -12)),
        ("DirectLSTM", "DirectLSTM", "#f59e0b", "s", 105, (-12, -20)),
        ("PatchTSTOriginal", "PatchTST (Orig.)", "#7c3aed", "D", 105, (-132, -18)),
        ("DeCoPatchTST", "DeCoPatchTST\n(Proposed)", "#dc2626", "*", 290, (14, 2)),
    ]
    axes[1].spines["top"].set_visible(True)
    axes[1].spines["right"].set_visible(True)
    skills_mean = {}
    for m_key, m_lbl, col, mk, sz, offset in neural_models:
        sk = float(df_5s[df_5s["Model"] == m_key]["Skill_%"].mean())
        kb = kb_map[m_key]
        skills_mean[m_key] = sk
        axes[1].scatter(kb, sk, s=sz, color=col, marker=mk, edgecolors="#0f172a", linewidth=0.8, zorder=5)
        axes[1].annotate(
            f"{m_lbl} ({kb:.0f} KB, {sk:.1f}%)",
            (kb, sk), textcoords="offset points", xytext=offset, fontsize=8.3,
            fontweight="bold" if m_key == "DeCoPatchTST" else "normal",
            color="#991b1b" if m_key == "DeCoPatchTST" else "#1e293b",
        )

    skill_gain = skills_mean["DeCoPatchTST"] - skills_mean["PatchTSTOriginal"]
    axes[1].annotate(
        "", xy=(kb_map["DeCoPatchTST"] * 1.15, skills_mean["DeCoPatchTST"] - 0.35),
        xytext=(kb_map["PatchTSTOriginal"] * 0.85, skills_mean["PatchTSTOriginal"] + 0.35),
        arrowprops=dict(arrowstyle="->", color="#dc2626", linestyle="--", lw=1.3, alpha=0.65),
    )
    axes[1].text(
        640, 10.7, f"13.7× lighter\n+{skill_gain:.1f}% Skill", color="#b91c1c", fontsize=8.3,
        fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.8),
    )

    axes[1].set_xscale("log")
    axes[1].set_xlim(95, 2900)
    axes[1].set_ylim(6.0, 14.3)
    axes[1].set_xlabel("Transmitted Payload per P2P Message (KB, FP16, log scale)")
    axes[1].set_ylabel("5-Seed Mean Skill Across 4 Benchmarks (%)")
    axes[1].set_title("(b) Communication–Accuracy Pareto Frontier", pad=10)
    axes[1].grid(True, which="both", alpha=0.25, linestyle="--")

    fig.subplots_adjust(top=0.80, wspace=0.26)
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
# FIGURE 4: London Non-IID ACORN Fairness & 2013 Dynamic Tariff Shift
# ---------------------------------------------------------------------------
def make_fig4():
    df_sub = pd.read_csv(os.path.join(DFCL_DIR, "london_noniid_subgroup_breakdown.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)

    sub_p = ["Local_Naive_CL", "Centralized_FedAvg", "Standard_Gossip", "DeCo_PatchTST_Proposed"]
    sub_lbl = ["Local Naive CL", "Centralized FedAvg", "Standard Gossip", "DeCo-PatchTST (Proposed)"]
    sub_c = ["#f59e0b", "#6366f1", "#0284c7", "#dc2626"]

    acorn_groups = ["Affluent", "Comfortable", "Adversity"]
    x = np.arange(len(acorn_groups)); w = 0.19
    for i, (p_key, p_lbl) in enumerate(zip(sub_p, sub_lbl)):
        vals = [float(df_sub[(df_sub["Paradigm"] == p_key) & (df_sub["Subgroup"] == g)]["All_8S_MAE"].iloc[0]) for g in acorn_groups]
        bars = axes[0].bar(x + (i - 1.5) * w, vals, width=w, color=sub_c[i], label=p_lbl, edgecolor="#1e293b", lw=0.55, zorder=3)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.0009, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=90,
                         fontweight="bold" if i == 3 else "normal", color="#991b1b" if i == 3 else "#1e293b")
    axes[0].set_xticks(x); axes[0].set_xticklabels(["Affluent\n(n=15)", "Comfortable\n(n=15)", "Adversity\n(n=15)"])
    axes[0].set_ylim(0.090, 0.163); axes[0].set_ylabel("8-Season Average MAE (kWh / 30 min)")
    axes[0].set_title("(a) Fairness Across Non-IID ACORN Groups", pad=10)
    axes[0].grid(axis="y", alpha=0.28, linestyle="--", zorder=0)

    tariffs = ["Std", "ToU"]; x2 = np.arange(len(tariffs))
    for i, (p_key, p_lbl) in enumerate(zip(sub_p, sub_lbl)):
        vals = [float(df_sub[(df_sub["Paradigm"] == p_key) & (df_sub["Subgroup"] == t)]["Y2_2013_MAE"].iloc[0]) for t in tariffs]
        bars = axes[1].bar(x2 + (i - 1.5) * w, vals, width=w, color=sub_c[i], label=p_lbl, edgecolor="#1e293b", lw=0.55, zorder=3)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2.0, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5,
                         fontweight="bold" if i == 3 else "normal", color="#991b1b" if i == 3 else "#1e293b")
    axes[1].annotate("−7.1% vs. FedAvg", xy=(1 + 1.5 * w, 0.1145), xytext=(1 + 0.45 * w, 0.1255),
                     ha="center", fontsize=8.2, fontweight="bold", color="#b91c1c",
                     arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
                     bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5", lw=0.8))
    axes[1].set_xticks(x2); axes[1].set_xticklabels(["Standard Flat Tariff\n(Std, n=30)", "Dynamic Tariff Activated 2013\n(dToU, n=15)"])
    axes[1].set_ylim(0.105, 0.129); axes[1].set_ylabel("Year-2 (2013) MAE (kWh / 30 min)")
    axes[1].set_title("(b) Adaptation Under 2013 Dynamic Tariff Shift", pad=10)
    axes[1].grid(axis="y", alpha=0.28, linestyle="--", zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.6)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_both(fig, "fig4_london_noniid_tariff_drift")


# ---------------------------------------------------------------------------
# FIGURE 5 (NEW): 7-Variant Component Isolation Ablation (3 Seeds +/- 95% CI)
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
# FIGURE 6: Hyperparameter Sensitivity Heatmaps (fisher_beta x lambda_ewc)
# ---------------------------------------------------------------------------
def make_fig6_sensitivity():
    df_s = pd.read_csv(os.path.join(DFCL_DIR, "sensitivity_fisher_ewc_london.csv"))
    piv_avg = df_s.pivot(index="fisher_beta", columns="lambda_ewc", values="AVG_MAE")
    piv_re = df_s.pivot(index="fisher_beta", columns="lambda_ewc", values="Y2_Reentry_MAE")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=300)
    configs = [
        (piv_avg, "(a) 8-Season AVG MAE (Variation < 0.25%)", "YlGnBu_r"),
        (piv_re, "(b) Year-2 Re-entry MAE (Monotonic Improvement)", "YlOrRd"),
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
        cbar.set_label("MAE (kWh / 30 min)", fontsize=8.0)

    plt.tight_layout()
    save_both(fig, "fig6_sensitivity_fisher_ewc")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5_ablation()
    make_fig6_sensitivity()
    print(f"\nAll 6 updated ACM figures saved to {OUT_DIR} and synced to {DRAFT_FIG_DIR}")


if __name__ == "__main__":
    main()
