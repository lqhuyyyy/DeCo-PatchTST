"""
Generate compact-aspect vector PDF + 300-DPI PNG figures tailored specifically for a
tight 5-6 page ACM sigconf 2-column submission (paper_draft/figures/):
  1. fig1_compact_pareto.(pdf|png)       (13.2 x 3.7) — 5-Seed Axis A Skill + Pareto Frontier
  2. fig2_compact_retention.(pdf|png)    (12.6 x 3.2) — 2-Year Final Retention After S8 (London & Net Load)
  3. fig3_compact_dual_ewc.(pdf|png)     (11.8 x 3.4) — 3-Seed Dual-Scope EWC Budget Sweep (|B|=0,4,12)
  4. fig4_compact_sensitivity.(pdf|png)  (9.6 x 3.3)  — 3-Seed 4x4 London Sensitivity Grid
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
DRAFT_FIG_DIR = os.path.join(ROOT, "paper_draft", "figures")
os.makedirs(DRAFT_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_compact(fig, stem: str):
    fig.savefig(os.path.join(DRAFT_FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(DRAFT_FIG_DIR, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[SAVED COMPACT] {stem}.pdf & .png")


def make_fig1_compact():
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

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 3.6), dpi=300)
    datasets_order = ["London_energy", "Ausgrid_GC", "Ausgrid_GG", "Ausgrid_Net_Load"]
    ds_labels = ["London (Load)", "Ausgrid (GC)", "Ausgrid (PV GG)", "Ausgrid (Net)"]
    models_order = ["LightGBM", "DLinear", "DirectLSTM", "PatchTSTOriginal", "iTransformer", "TSMixer", "DeCoPatchTST"]
    short_labels = ["LightGBM (Cent.)", "DLinear", "DirectLSTM", "PatchTST (Orig.)", "iTransformer", "TSMixer", "DeCoPatchTST (Ours)"]
    colors = ["#64748b", "#2563eb", "#f59e0b", "#7c3aed", "#0891b2", "#16a34a", "#dc2626"]

    x = np.arange(len(datasets_order))
    width = 0.115
    for i, (m_name, lbl) in enumerate(zip(models_order, short_labels)):
        vals = [float(df_all[(df_all["Dataset"] == ds) & (df_all["Model"] == m_name)]["Skill_%"].iloc[0]) for ds in datasets_order]
        bars = axes[0].bar(x + (i - 3) * width, vals, width=width, label=lbl, color=colors[i], edgecolor="#1e293b", lw=0.45, zorder=3)
        if m_name == "DeCoPatchTST":
            nn_skill = float(df_all[(df_all["Dataset"] == "Ausgrid_GG") & (df_all["Model"] == "DeCoPatchTST_NonNeg")]["Skill_%"].iloc[0])
            axes[0].bar(bars[2].get_x() + width / 2.0, nn_skill - vals[2], bottom=vals[2], width=width,
                        color="#fca5a5", edgecolor="#991b1b", lw=0.75, hatch="///", zorder=4, label="DeCoPatchTST (+ReLU PV)")
            for idx_b, (b, v) in enumerate(zip(bars, vals)):
                top_v = nn_skill if idx_b == 2 else v
                ts_v = float(df_all[(df_all["Dataset"] == datasets_order[idx_b]) & (df_all["Model"] == "TSMixer")]["Skill_%"].iloc[0])
                lbl_y = max(top_v, ts_v) + 0.6 if idx_b != 2 else top_v + 0.6
                axes[0].text(b.get_x() + b.get_width() * 0.65, lbl_y, f"{top_v:.1f}%",
                             ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#991b1b")

    axes[0].axhline(0, color="#0f172a", lw=0.85, zorder=5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylim(-4.0, 22.3)
    axes[0].set_ylabel("5-Seed Skill vs. Naive (%)")
    axes[0].set_title("(a) Week-Ahead (H = 336) Accuracy Gain (5 Seeds)", pad=6)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--", zorder=0)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=4, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.2)

    deco_uncon_sk = float(df_all[df_all["Model"] == "DeCoPatchTST"]["Skill_%"].mean())
    deco_relu_sk = float(np.mean([
        float(df_all[(df_all["Dataset"] == "London_energy") & (df_all["Model"] == "DeCoPatchTST")]["Skill_%"].iloc[0]),
        float(df_all[(df_all["Dataset"] == "Ausgrid_GC") & (df_all["Model"] == "DeCoPatchTST")]["Skill_%"].iloc[0]),
        float(df_all[(df_all["Dataset"] == "Ausgrid_GG") & (df_all["Model"] == "DeCoPatchTST_NonNeg")]["Skill_%"].iloc[0]),
        float(df_all[(df_all["Dataset"] == "Ausgrid_Net_Load") & (df_all["Model"] == "DeCoPatchTST")]["Skill_%"].iloc[0]),
    ]))
    neural_models = [
        ("DLinear", "DLinear", "#2563eb", "o", 85, (8, -14)),
        ("DirectLSTM", "DirectLSTM", "#f59e0b", "s", 85, (10, -4)),
        ("PatchTSTOriginal", "PatchTST (Orig.)", "#7c3aed", "D", 85, (-125, -16)),
        ("iTransformer", "iTransformer", "#0891b2", "^", 95, (8, -14)),
        ("TSMixer", "TSMixer", "#16a34a", "v", 95, (8, 4)),
    ]
    axes[1].spines["top"].set_visible(True); axes[1].spines["right"].set_visible(True)
    for m_key, m_lbl, col, mk, sz, offset in neural_models:
        sk = float(df_all[df_all["Model"] == m_key]["Skill_%"].mean())
        kb = kb_map[m_key]
        axes[1].scatter(kb, sk, s=sz, color=col, marker=mk, edgecolors="#0f172a", lw=0.75, zorder=5)
        axes[1].annotate(f"{m_lbl}\n({kb:.0f} KB, {sk:.1f}%)", (kb, sk), textcoords="offset points", xytext=offset, fontsize=7.3, color="#1e293b")

    kb_deco = kb_map["DeCoPatchTST"]
    axes[1].scatter(kb_deco, deco_uncon_sk, s=195, color="#f87171", marker="*", edgecolors="#7f1d1d", lw=0.85, zorder=6)
    axes[1].annotate(f"DeCoPatchTST ({kb_deco:.0f} KB, {deco_uncon_sk:.1f}%)", (kb_deco, deco_uncon_sk),
                     textcoords="offset points", xytext=(12, -3), fontsize=7.5, fontweight="bold", color="#991b1b")
    axes[1].scatter(kb_deco, deco_relu_sk, s=260, color="#dc2626", marker="*", edgecolors="#0f172a", lw=0.85, zorder=7)
    axes[1].annotate(f"DeCoPatchTST (+ReLU PV) ({kb_deco:.0f} KB, {deco_relu_sk:.1f}%)", (kb_deco, deco_relu_sk),
                     textcoords="offset points", xytext=(12, -3), fontsize=7.6, fontweight="bold", color="#7f1d1d")
    axes[1].annotate("", xy=(kb_deco * 1.15, deco_uncon_sk - 0.65),
                     xytext=(kb_map["PatchTSTOriginal"] * 0.86, float(df_all[df_all["Model"] == "PatchTSTOriginal"]["Skill_%"].mean()) + 0.35),
                     arrowprops=dict(arrowstyle="->", color="#dc2626", linestyle="--", lw=1.15, alpha=0.65))
    axes[1].text(690, 9.9, "13.7× lighter vs. PatchTST\n5.0–5.3× lighter vs. SOTA", color="#b91c1c", fontsize=7.3,
                 fontweight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5", lw=0.75))
    axes[1].set_xscale("log"); axes[1].set_xlim(95, 3100); axes[1].set_ylim(5.8, 16.4)
    axes[1].set_xlabel("Transmitted Payload per P2P Message (KB, FP16, log)")
    axes[1].set_ylabel("5-Seed Mean Skill (%)")
    axes[1].set_title("(b) Communication–Accuracy Pareto Frontier", pad=6)
    axes[1].grid(True, which="both", alpha=0.22, linestyle="--")

    fig.subplots_adjust(top=0.76, wspace=0.23)
    save_compact(fig, "fig1_compact_pareto")


def make_fig2_compact_retention():
    mats = np.load(os.path.join(DFCL_DIR, "dfcl_matrices.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.1), dpi=300)
    styles = [
        ("Local_Static", "Local Static", "--", "#94a3b8", "o", 1.4, 4.5),
        ("Local_Naive_CL", "Local Naive CL", "-.", "#f59e0b", "s", 1.6, 4.8),
        ("Centralized_FedAvg", "Centralized FedAvg", ":", "#6366f1", "v", 1.6, 5.0),
        ("Standard_Gossip", "Standard Gossip", ":", "#0284c7", "^", 1.6, 5.0),
        ("DeCo_PatchTST_Proposed", "DeCo-PatchTST (Ours)", "-", "#dc2626", "*", 2.3, 8.5),
        ("Joint_Offline_Oracle", "Joint Offline Oracle", "--", "#10b981", "d", 1.6, 4.8),
    ]
    xs = np.arange(8)
    for ax, (ds_tag, title) in zip(axes, [
        ("London_energy", "(a) London Load: Final Post-Continual MAE After S8"),
        ("Ausgrid_Net_Load", "(b) Ausgrid Net Load: Final Post-Continual MAE After S8"),
    ]):
        for p_key, p_lbl, ls, col, mk, lw, ms in styles:
            R = mats[f"{ds_tag}__{p_key}__R_mae"]
            ax.plot(xs, R[7, :], linestyle=ls, color=col, marker=mk, lw=lw, markersize=ms, label=p_lbl)
        ax.axvline(3.5, color="#334155", linestyle="--", alpha=0.6, lw=0.95)
        ax.set_xticks(xs); ax.set_xticklabels([f"S{j+1}" for j in range(8)])
        ax.set_xlabel("Evaluated Season Split (Year 1: S1–S4 | Year 2: S5–S8)")
        ax.set_ylabel("Final MAE After S8 (kWh/30m)")
        ax.set_title(title, pad=6)
        ax.grid(True, alpha=0.25, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_compact(fig, "fig2_compact_retention")


def make_fig3_compact_dual_ewc():
    df_d = pd.read_csv(os.path.join(PKGA_A_DIR, "dual_ewc_replay_sweep_3seed.csv"))
    df_v7 = pd.read_csv(os.path.join(RIGOR_B_DIR, "component_ablation_7var_3seed.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.35), dpi=300)
    specs = [
        ("London_energy", "(a) London Load (N=45, 3 Seeds)", (0.1145, 0.1232),
         ["p=4.5e-7***", "p=3.2e-5***", "p=1.4e-5***"]),
        ("Ausgrid_GC", "(b) Ausgrid GC (N=60, 3 Seeds)", (0.1530, 0.1705),
         ["p=3.0e-9***", "p=0.0011**", "p=0.0014**"]),
    ]
    x = np.arange(3); w = 0.34
    for ax, (ds, title, ylim, p_tags) in zip(axes, specs):
        sub_d = df_d[df_d["Dataset"] == ds].set_index("Variant")
        v7_row = df_v7[(df_v7["Dataset"] == ds) & (df_v7["Variant"] == "V7_Full_DeCo_PatchTST")].iloc[0]
        base_m = [float(sub_d.loc["B0_BackboneEWC_Only", "AVG_MAE_mean"]), float(sub_d.loc["B4_ReplayOnly", "AVG_MAE_mean"]), float(v7_row["AVG_MAE_mean"])]
        base_ci = [float(sub_d.loc["B0_BackboneEWC_Only", "AVG_MAE_ci95"]), float(sub_d.loc["B4_ReplayOnly", "AVG_MAE_ci95"]), float(v7_row["AVG_MAE_ci95"])]
        dual_m = [float(sub_d.loc["B0_DualScopeEWC", "AVG_MAE_mean"]), float(sub_d.loc["B4_DualScopeEWC_Replay", "AVG_MAE_mean"]), float(sub_d.loc["B12_DualScopeEWC_Full", "AVG_MAE_mean"])]
        dual_ci = [float(sub_d.loc["B0_DualScopeEWC", "AVG_MAE_ci95"]), float(sub_d.loc["B4_DualScopeEWC_Replay", "AVG_MAE_ci95"]), float(sub_d.loc["B12_DualScopeEWC_Full", "AVG_MAE_ci95"])]

        ax.bar(x - w / 2, base_m, width=w, yerr=base_ci, capsize=3.0, color="#94a3b8", edgecolor="#1e293b", lw=0.65,
               label="Without Local-Head EWC (Backbone-Only / Replay-Only)", zorder=3)
        ax.bar(x + w / 2, dual_m, width=w, yerr=dual_ci, capsize=3.0, color="#dc2626", edgecolor="#1e293b", lw=0.65,
               label="Dual-Scope EWC + Fisher-Gossip (0 KB Extra Comm)", zorder=3)
        span = ylim[1] - ylim[0]
        for idx in range(3):
            ax.text(x[idx] - w / 2, base_m[idx] + base_ci[idx] + span * 0.015, f"{base_m[idx]:.4f}", ha="center", va="bottom", fontsize=7.2, color="#334155")
            ax.text(x[idx] + w / 2, dual_m[idx] + dual_ci[idx] + span * 0.015, f"{dual_m[idx]:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#991b1b")
            top_y = max(base_m[idx] + base_ci[idx], dual_m[idx] + dual_ci[idx]) + span * 0.115
            ax.text(x[idx], top_y, p_tags[idx], ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#b91c1c",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#fef2f2", ec="#fca5a5", lw=0.7))
        ax.set_xticks(x)
        ax.set_xticklabels(["Zero Replay (|B|=0)\n0 KB History", "Tight (|B|≤4)\n16.5 KB (1-Yr)", "Full (|B|≤12)\n49.5 KB"], fontsize=8.0)
        ax.set_ylim(ylim[0], ylim[1] + span * 0.21)
        ax.set_ylabel("3-Seed AVG MAE ± 95% CI")
        ax.set_title(title, pad=6)
        ax.grid(axis="y", alpha=0.25, linestyle="--", zorder=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    save_compact(fig, "fig3_compact_dual_ewc")


def make_fig4_compact_sensitivity():
    df_s = pd.read_csv(os.path.join(DRAFT_DIR, "sensitivity_fisher_ewc_london_3seed.csv"))
    piv_avg = df_s.pivot(index="fisher_beta", columns="lambda_ewc", values="AVG_MAE_mean")
    piv_re = df_s.pivot(index="fisher_beta", columns="lambda_ewc", values="Y2_Reentry_mean")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3), dpi=300)
    for ax, (piv, title, cmap) in zip(axes, [
        (piv_avg, "(a) 3-Seed AVG MAE (Var. 0.28%)", "YlGnBu_r"),
        (piv_re, "(b) 3-Seed Y2 Re-entry (Monotonic)", "YlOrRd"),
    ]):
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        mat = piv.to_numpy()
        im = ax.imshow(mat, cmap=cmap)
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f"{r:.1f}" for r in piv.index])
        ax.set_xlabel(r"EWC Weight ($\lambda_{\mathrm{ewc}}$)")
        ax.set_ylabel(r"Fisher Gossip ($\beta$)")
        ax.set_title(title, pad=6)
        best_r, best_c = np.unravel_index(np.argmin(mat), mat.shape)
        vmin, vmax = mat.min(), mat.max()
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                norm_v = (mat[r, c] - vmin) / max(vmax - vmin, 1e-12)
                is_dark = (norm_v > 0.62) if cmap == "YlOrRd" else (norm_v < 0.35)
                ax.text(c, r, f"{mat[r, c]:.4f}", ha="center", va="center", fontsize=7.8,
                        fontweight="bold" if (r == best_r and c == best_c) else "normal",
                        color="white" if is_dark else "#0f172a")
        ax.add_patch(Rectangle((best_c - 0.5, best_r - 0.5), 1, 1, fill=False, edgecolor="#dc2626", lw=2.0))
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7.2)
    plt.tight_layout()
    save_compact(fig, "fig4_compact_sensitivity")


if __name__ == "__main__":
    make_fig1_compact()
    make_fig2_compact_retention()
    make_fig3_compact_dual_ewc()
    make_fig4_compact_sensitivity()
