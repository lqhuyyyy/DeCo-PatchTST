"""
Forecasting & Continual Learning Evaluation Metrics for ICIIT2027.
All forecasting metrics are computed strictly in original physical units (kWh / 30 min).
"""

from typing import Dict, List
import numpy as np


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    naive_mae: float = None,
    eps: float = 1e-3,
) -> Dict[str, float]:
    """Compute MAE, RMSE, sMAPE (%), and optional Skill Score (%) vs Seasonal Naive."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(100.0 * np.mean(2.0 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred) + eps)))
    out = {"MAE": mae, "RMSE": rmse, "sMAPE": smape}
    if naive_mae is not None and naive_mae > 1e-12:
        out["Skill"] = float(100.0 * (1.0 - mae / naive_mae))
    return out


def compute_cl_metrics(R: np.ndarray, reentry_errors: List[float] = None) -> Dict[str, float]:
    """
    Compute Continual Learning metrics from the K x K error matrix R (lower is better),
    where R[i, j] is test error (MAE or sMAPE) on season j after finishing training on season i.

    Sign convention (regression):
      - AVG      = mean(R[K-1, 0..K-1])             (final average error across all K seasons)
      - CUR      = mean(diag(R))                    (average error right after learning each season)
      - BWT      = mean_{j < K-1}(R[j, j] - R[K-1, j])
                   BWT < 0  => forgetting (error increased on past season j)
                   BWT == 0 => zero forgetting
                   BWT > 0  => positive backward transfer
      - Y2_Reentry = mean zero-shot error entering Year-2 seasons (S4..S7) BEFORE training on them.
    """
    R = np.asarray(R, dtype=np.float64)
    K = R.shape[0]
    assert R.shape == (K, K), f"Expected square matrix, got {R.shape}"

    avg_final = float(np.mean(R[K - 1, :]))
    cur_mean = float(np.mean(np.diag(R)))
    bwt = float(np.mean([R[j, j] - R[K - 1, j] for j in range(K - 1)]))
    # Max forgetting across past seasons (positive value means worst increase in error)
    max_forget = float(np.max([R[K - 1, j] - R[j, j] for j in range(K - 1)]))

    out = {
        "AVG": avg_final,
        "CUR": cur_mean,
        "BWT": bwt,
        "MaxForget": max_forget,
    }
    if reentry_errors is not None and len(reentry_errors) >= 4:
        # reentry_errors[m] is zero-shot error entering season m (index 0 is None or S0 baseline)
        y2_vals = [v for v in reentry_errors[4:] if v is not None and not np.isnan(v)]
        all_vals = [v for v in reentry_errors[1:] if v is not None and not np.isnan(v)]
        if y2_vals:
            out["Y2_Reentry"] = float(np.mean(y2_vals))
            out["S5_Winter_Reentry"] = float(reentry_errors[4])
        if all_vals:
            out["All_Reentry"] = float(np.mean(all_vals))
    return out


def compute_comm_cost(
    shared_params: int,
    n_nodes: int,
    n_undirected_edges: int,
    rounds_per_season: int,
    n_seasons: int,
    mode: str = "decentralized",
    include_fisher: bool = False,
    bytes_per_param: int = 2,  # FP16 default for edge P2P transmission (4 for FP32)
) -> Dict[str, float]:
    """
    Compute exact network communication payload:
      - mode='local'        : 0 KB
      - mode='centralized'  : 2 * n_nodes * payload per round (upload + broadcast)
      - mode='decentralized': 2 * n_undirected_edges * payload per round (bidirectional P2P)
    Note: Diagonal Fisher F_i is updated once at the end of each season, so it only needs
    to be broadcast once per season (rounds_per_season weight msgs + 1 Fisher msg per season).
    """
    weight_bytes = shared_params * bytes_per_param
    weight_kb = weight_bytes / 1024.0

    if mode == "local":
        msgs_per_round = 0
    elif mode == "centralized":
        msgs_per_round = 2 * n_nodes
    elif mode == "decentralized":
        msgs_per_round = 2 * n_undirected_edges
    else:
        raise ValueError(f"Unknown comm mode: {mode}")

    # Effective parameter-vector transmissions per edge per season
    eff_transmissions_per_season = rounds_per_season + (1 if include_fisher else 0)
    total_mb = (
        msgs_per_round * weight_bytes * eff_transmissions_per_season * n_seasons
    ) / (1024.0 * 1024.0)
    per_node_mb = total_mb / max(1, n_nodes)
    amortized_kb = weight_kb * (eff_transmissions_per_season / max(1, rounds_per_season))
    return {
        "shared_params": int(shared_params),
        "msg_kb_fp16": round(amortized_kb, 2),
        "msg_kb_fp32": round(amortized_kb * (4 / bytes_per_param), 2),
        "total_network_mb_fp16": round(total_mb, 2),
        "per_node_mb_fp16": round(per_node_mb, 2),
    }
