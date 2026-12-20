"""Verify ICIIT2027DatasetBundle, compute 8-season Concept Drift stats, and evaluate Seasonal Naive floor."""

import os
import json
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.dataset import ICIIT2027DatasetBundle


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-3) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return float(100.0 * np.mean(2.0 * np.abs(y_true - y_pred) / denom))


def evaluate_dataset(name: str):
    bundle = ICIIT2027DatasetBundle(PROCESSED_DIR, name)
    print(f"\n{'='*72}")
    print(f"VERIFICATION & SEASONAL DRIFT EDA: {name.upper()} (N={bundle.n_nodes}, C={bundle.n_channels}, T={bundle.total_steps})")
    print(f"{'='*72}")
    assert not np.isnan(bundle.values).any(), "NaN found in values!"
    assert not np.isinf(bundle.values).any(), "Inf found in values!"
    assert bundle.values.dtype == np.float32

    for ch_idx, ch_name in enumerate(bundle.channel_names):
        print(f"\n--- Channel [{ch_idx}]: {ch_name} ---")
        print(f"{'Season':<18} | {'Days':>4} | {'TrWin':>5} | {'ValW':>4} | {'TstW':>4} | {'Mean':>7} | {'Std':>7} | {'Naive MAE':>9} | {'Naive RMSE':>10} | {'Naive sMAPE%':>12}")
        print("-" * 102)
        all_mae, all_rmse, all_smape = [], [], []
        for s_idx, sp in enumerate(bundle.seasons):
            seg = bundle.values[:, ch_idx, sp["season_start"]:sp["season_end"]]
            # Evaluate Seasonal Naive (y_hat = X, i.e., previous week y[t-336]) across all nodes on Test split
            maes, rmses, smapes = [], [], []
            n_tr_list, n_val_list, n_tst_list = [], [], []
            for nid in range(bundle.n_nodes):
                X_tr, _, _, _ = bundle.get_node_windows(nid, s_idx, "train", ch_idx)
                X_va, _, _, _ = bundle.get_node_windows(nid, s_idx, "val", ch_idx)
                X_te, Y_te, _, _ = bundle.get_node_windows(nid, s_idx, "test", ch_idx)
                n_tr_list.append(len(X_tr))
                n_val_list.append(len(X_va))
                n_tst_list.append(len(X_te))
                # Seasonal Naive prediction: y_hat = X_te (exact 1 week prior)
                err = Y_te - X_te
                maes.append(float(np.mean(np.abs(err))))
                rmses.append(float(np.sqrt(np.mean(err ** 2))))
                smapes.append(smape(Y_te, X_te))

            m_mae, m_rmse, m_sm = np.mean(maes), np.mean(rmses), np.mean(smapes)
            all_mae.append(m_mae)
            all_rmse.append(m_rmse)
            all_smape.append(m_sm)
            print(
                f"{sp['name']:<18} | {sp['n_days']:>4} | {int(np.min(n_tr_list)):>5} | {int(np.min(n_val_list)):>4} | "
                f"{int(np.min(n_tst_list)):>4} | {seg.mean():>7.4f} | {seg.std():>7.4f} | "
                f"{m_mae:>9.4f} | {m_rmse:>10.4f} | {m_sm:>11.2f}%"
            )
        print("-" * 102)
        print(
            f"{'8-Season AVG':<18} | {'':>4} | {'':>5} | {'':>4} | {'':>4} | {'':>7} | {'':>7} | "
            f"{np.mean(all_mae):>9.4f} | {np.mean(all_rmse):>10.4f} | {np.mean(all_smape):>11.2f}%"
        )

    # Extra check for London: Std vs ToU Y1 (2012) vs Y2 (2013) shift!
    if name == "london":
        meta = pd.read_csv(os.path.join(PROCESSED_DIR, "london_metadata.csv"))
        y1_end = bundle.seasons[3]["season_end"]
        print("\n--- London Non-IID & Tariff Regime Shift Check (Y1 2012 vs Y2 2013) ---")
        for ag in ["Affluent", "Comfortable", "Adversity"]:
            ids = meta[meta["Acorn_grouped"] == ag]["node_id"].to_numpy()
            y1_m = bundle.values[ids, 0, :y1_end].mean()
            y2_m = bundle.values[ids, 0, y1_end:].mean()
            print(f"  ACORN {ag:<12} (n={len(ids)}): Y1 mean={y1_m:.4f}, Y2 mean={y2_m:.4f} kWh/30m")
        for tf in ["Std", "ToU"]:
            ids = meta[meta["stdorToU"] == tf]["node_id"].to_numpy()
            y1_m = bundle.values[ids, 0, :y1_end].mean()
            y2_m = bundle.values[ids, 0, y1_end:].mean()
            delta = 100.0 * (y2_m - y1_m) / y1_m
            print(f"  Tariff {tf:<11} (n={len(ids)}): Y1 mean={y1_m:.4f}, Y2 mean={y2_m:.4f} ({delta:+.2f}%)")


if __name__ == "__main__":
    evaluate_dataset("london")
    evaluate_dataset("ausgrid")
