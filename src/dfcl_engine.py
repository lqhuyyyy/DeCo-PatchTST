"""
Decentralized Federated Continual Learning (DFCL) Simulation Engine for NKT2027.

Implements all 7 continual/federated paradigms on the EXACT same DeCoPatchTST backbone
for clean, apples-to-apples Ablation Studies on Kaggle GPU:
  1. Local_Static            : Train Season 0 only, freeze (Lower Bound 1 - Concept Drift)
  2. Local_Naive_CL          : Sequential per-node fine-tuning, no EWC/Replay/Gossip (Lower Bound 2)
  3. Centralized_FedAvg      : Server averages ALL parameters (theta + phi) across all N nodes
  4. Standard_Gossip         : Uniform P2P Gossip on ALL parameters (theta + phi), no EWC/Replay
  5. Decoupled_Gossip        : P2P Gossip on Shared Backbone (theta) only; RevIN + Head kept local
  6. DeCo_PatchTST_Proposed  : Fisher-Guided Similarity-Weighted Decoupled Gossip + EWC + Tiny Local Replay
  7. Joint_Offline_Oracle    : Cumulative training on Seasons [0..m] (Upper Bound)
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import NKT2027DatasetBundle
from src.metrics import compute_cl_metrics, compute_comm_cost, compute_forecast_metrics
from src.models import DeCoPatchTST


# ---------------------------------------------------------------------------
# Fast GPU Tensor Cache for All Nodes & Seasons (~3-10 MB VRAM total!)
# ---------------------------------------------------------------------------

def build_gpu_season_cache(
    bundle: NKT2027DatasetBundle,
    channel_idx: int,
    device: torch.device,
) -> Dict:
    """Pre-slice all (node, season, split) windows onto GPU once for ultra-fast DFCL runs."""
    cache = {s: {"train": {}, "val": {}, "test": {}, "reentry": {}} for s in range(len(bundle.seasons))}
    scalers = {}
    for nid in range(bundle.n_nodes):
        mu, sigma = bundle.fit_node_scaler_s0(nid, channel_idx)
        scalers[nid] = (mu, sigma)
        for s_idx in range(len(bundle.seasons)):
            for split in ("train", "val", "test", "reentry"):
                X, Y, Xt, Yt = bundle.get_node_windows(nid, s_idx, split, channel_idx)
                cache[s_idx][split][nid] = (
                    torch.from_numpy(X).to(device),
                    torch.from_numpy(Y).to(device),
                    torch.from_numpy(Xt).to(device),
                    torch.from_numpy(Yt).to(device),
                )
    return {"cache": cache, "scalers": scalers}


# ---------------------------------------------------------------------------
# Tiny Private Local Episodic Replay Buffer (<= 12 windows/node, < 50 KB)
# ---------------------------------------------------------------------------

class TinyReplayBuffer:
    """Stores compact stratified seasonal exemplars locally on each smart meter (never shared)."""

    def __init__(self, max_per_season: int = 2, max_total: int = 12):
        self.max_per_season = max_per_season
        self.max_total = max_total
        self.items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def add_season_exemplars(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        Xt: torch.Tensor,
        Yt: torch.Tensor,
    ) -> None:
        n = X.size(0)
        if n == 0:
            return
        # Pick evenly spaced representative weeks from the season (e.g. early & late week)
        idx = np.linspace(0, n - 1, min(self.max_per_season, n), dtype=int)
        self.items.append(
            (
                X[idx].detach().clone(),
                Y[idx].detach().clone(),
                Xt[idx].detach().clone(),
                Yt[idx].detach().clone(),
            )
        )
        # Keep buffer strictly bounded <= max_total windows
        while sum(it[0].size(0) for it in self.items) > self.max_total and len(self.items) > 1:
            self.items.pop(0)

    def get_batch(self) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if not self.items:
            return None
        return (
            torch.cat([it[0] for it in self.items], dim=0),
            torch.cat([it[1] for it in self.items], dim=0),
            torch.cat([it[2] for it in self.items], dim=0),
            torch.cat([it[3] for it in self.items], dim=0),
        )


# ---------------------------------------------------------------------------
# Diagonal Fisher Information Computation (Shared Backbone Only)
# ---------------------------------------------------------------------------

def estimate_backbone_fisher(
    model: DeCoPatchTST,
    X: torch.Tensor,
    Y: torch.Tensor,
    Xt: torch.Tensor,
    Yt: torch.Tensor,
    huber_delta: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    Estimate empirical diagonal Fisher information F_k = E[(dL/dtheta_k)^2]
    on Shared Backbone parameters using the local season's training windows.
    """
    model.eval()
    fisher = {
        name: torch.zeros_like(param, device=param.device)
        for name, param in model.backbone.named_parameters()
        if param.requires_grad
    }
    n = X.size(0)
    if n == 0:
        return fisher

    bs = min(16, n)
    n_batches = 0
    for start in range(0, n, bs):
        end = min(start + bs, n)
        model.zero_grad(set_to_none=True)
        pred = model(X[start:end], Xt[start:end], Yt[start:end])
        loss = F.huber_loss(pred, Y[start:end], delta=huber_delta)
        loss.backward()
        for name, param in model.backbone.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher[name] += param.grad.detach() ** 2
        n_batches += 1

    # Average and globally mean-normalize so F_tilde has mean ~ 1.0 (scale-invariant!)
    total_sum = 0.0
    total_cnt = 0
    for name in fisher:
        fisher[name] /= max(1, n_batches)
        total_sum += float(fisher[name].sum().item())
        total_cnt += fisher[name].numel()
    global_mean = max(total_sum / max(1, total_cnt), 1e-12)
    for name in fisher:
        fisher[name] = torch.clamp(fisher[name] / global_mean, max=10.0)
    return fisher


def flatten_delta(
    curr_state: Dict[str, torch.Tensor],
    prev_state: Dict[str, torch.Tensor],
) -> torch.Tensor:
    parts = [(curr_state[k] - prev_state[k]).reshape(-1) for k in curr_state]
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Aggregation Operators (Centralized FedAvg, Standard Gossip, Fisher-Guided Gossip)
# ---------------------------------------------------------------------------

def aggregate_fedavg_all(models: List[DeCoPatchTST]) -> None:
    """Centralized FedAvg averaging ALL parameters (theta + phi) across all nodes."""
    n = len(models)
    keys = list(models[0].state_dict().keys())
    avg_state = {}
    for k in keys:
        stacked = torch.stack([m.state_dict()[k].float() for m in models], dim=0)
        avg_state[k] = stacked.mean(dim=0).to(models[0].state_dict()[k].dtype)
    for m in models:
        m.load_state_dict(avg_state)


def aggregate_gossip_uniform(
    models: List[DeCoPatchTST],
    adjacency: np.ndarray,
    decoupled: bool = False,
    self_weight: float = 0.5,
) -> None:
    """
    Standard P2P Gossip averaging across graph neighbors N(i).
      - decoupled=False: averages ALL parameters (theta + phi)
      - decoupled=True : averages ONLY Shared Backbone (theta); RevIN + Head stay local
    """
    n = len(models)
    snapshots = [
        m.shared_state_dict() if decoupled else copy.deepcopy(m.state_dict())
        for m in models
    ]
    keys = list(snapshots[0].keys())

    for i in range(n):
        nbrs = np.where(adjacency[i] > 0)[0]
        if len(nbrs) == 0:
            continue
        raw_w = adjacency[i, nbrs].astype(np.float64)
        raw_w = raw_w / raw_w.sum() * (1.0 - self_weight)

        new_state = {}
        for k in keys:
            acc = self_weight * snapshots[i][k].float()
            for idx_n, j in enumerate(nbrs):
                acc = acc + float(raw_w[idx_n]) * snapshots[j][k].float()
            new_state[k] = acc.to(snapshots[i][k].dtype)

        if decoupled:
            models[i].load_shared_state_dict(new_state)
        else:
            models[i].load_state_dict(new_state)


def aggregate_fisher_guided_gossip(
    models: List[DeCoPatchTST],
    prev_shared: List[Dict[str, torch.Tensor]],
    fishers: List[Optional[Dict[str, torch.Tensor]]],
    adjacency: np.ndarray,
    self_weight: float = 0.5,
    sim_tau: float = 2.0,
    fisher_beta: float = 1.5,
) -> None:
    """
    PROPOSED: Fisher-Guided Similarity-Weighted Decoupled P2P Gossip.
      1. Exchanges ONLY Shared Backbone (theta_i) and normalized diagonal Fisher (F_i).
      2. Weights neighbors by graph prior A_ij * exp(tau * cos(Delta_theta_i, Delta_theta_j)).
      3. Performs parameter-wise Fisher-weighted consolidation:
         theta_{i,k} <- [w_ii*(1+beta*F_{i,k})*theta_{i,k} + sum_j w_ij*(1+beta*F_{j,k})*theta_{j,k}]
                        / [w_ii*(1+beta*F_{i,k}) + sum_j w_ij*(1+beta*F_{j,k})]
    """
    n = len(models)
    curr_shared = [m.shared_state_dict() for m in models]
    deltas = [flatten_delta(curr_shared[i], prev_shared[i]) for i in range(n)]
    delta_norms = [torch.norm(d) + 1e-8 for d in deltas]
    keys = list(curr_shared[0].keys())

    for i in range(n):
        nbrs = np.where(adjacency[i] > 0)[0]
        if len(nbrs) == 0:
            continue

        # Similarity-weighted peer mixing coefficients w_ij
        scores = []
        for j in nbrs:
            cos_sim = float(torch.dot(deltas[i], deltas[j]).item() / (delta_norms[i] * delta_norms[j]).item())
            cos_sim = float(np.clip(cos_sim, -1.0, 1.0))
            scores.append(float(adjacency[i, j]) * np.exp(sim_tau * cos_sim))
        scores = np.array(scores, dtype=np.float64)
        peer_weights = (scores / (scores.sum() + 1e-12)) * (1.0 - self_weight)

        fi = fishers[i]
        new_state = {}
        for k in keys:
            t_i = curr_shared[i][k].float()
            if fi is not None and k in fi:
                imp_i = self_weight * (1.0 + fisher_beta * fi[k].float())
            else:
                imp_i = torch.full_like(t_i, self_weight)

            num = imp_i * t_i
            den = imp_i.clone()

            for idx_n, j in enumerate(nbrs):
                wj = float(peer_weights[idx_n])
                fj = fishers[j]
                if fj is not None and k in fj:
                    imp_j = wj * (1.0 + fisher_beta * fj[k].float())
                else:
                    imp_j = wj
                num = num + imp_j * curr_shared[j][k].float()
                den = den + imp_j

            new_state[k] = (num / (den + 1e-8)).to(curr_shared[i][k].dtype)

        models[i].load_shared_state_dict(new_state)


# ---------------------------------------------------------------------------
# Main DFCL Experiment Runner (All 7 Paradigms + Warm-Start Cross-Domain)
# ---------------------------------------------------------------------------

def train_node_epochs(
    model: DeCoPatchTST,
    optimizer: torch.optim.Optimizer,
    X: torch.Tensor,
    Y: torch.Tensor,
    Xt: torch.Tensor,
    Yt: torch.Tensor,
    epochs: int,
    batch_size: int = 32,
    huber_delta: float = 0.5,
    replay_buf: Optional[TinyReplayBuffer] = None,
    lambda_rep: float = 0.35,
    ewc_anchor: Optional[Dict[str, torch.Tensor]] = None,
    ewc_fisher: Optional[Dict[str, torch.Tensor]] = None,
    lambda_ewc: float = 0.15,
) -> None:
    model.train()
    n = X.size(0)
    if n == 0:
        return
    rep_batch = replay_buf.get_batch() if replay_buf is not None else None

    for _ in range(epochs):
        perm = torch.randperm(n, device=X.device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(X[idx], Xt[idx], Yt[idx])
            loss = F.huber_loss(pred, Y[idx], delta=huber_delta)

            # Tiny Private Local Replay term
            if rep_batch is not None and lambda_rep > 0.0:
                rX, rY, rXt, rYt = rep_batch
                r_pred = model(rX, rXt, rYt)
                loss = loss + lambda_rep * F.huber_loss(r_pred, rY, delta=huber_delta)

            # Backbone EWC Consolidation term
            if ewc_anchor is not None and ewc_fisher is not None and lambda_ewc > 0.0:
                ewc_pen = 0.0
                for name, param in model.backbone.named_parameters():
                    if param.requires_grad and name in ewc_fisher:
                        ewc_pen = ewc_pen + (ewc_fisher[name] * (param - ewc_anchor[name]) ** 2).mean()
                loss = loss + lambda_ewc * ewc_pen

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()


@torch.no_grad()
def evaluate_nodes_on_season(
    models: List[DeCoPatchTST],
    gpu_cache: Dict,
    season_idx: int,
    split: str = "test",
) -> Tuple[float, float, float, np.ndarray]:
    """Evaluate all nodes on (season_idx, split) in physical kWh units."""
    maes, rmses, smapes = [], [], []
    for nid, model in enumerate(models):
        model.eval()
        X, Y, Xt, Yt = gpu_cache[season_idx][split][nid]
        if X.size(0) == 0:
            continue
        pred = model(X, Xt, Yt)
        m = compute_forecast_metrics(Y.cpu().numpy(), pred.cpu().numpy())
        maes.append(m["MAE"])
        rmses.append(m["RMSE"])
        smapes.append(m["sMAPE"])
    return float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(smapes)), np.array(maes, dtype=np.float32)


def run_dfcl_paradigm(
    bundle: NKT2027DatasetBundle,
    gpu_data: Dict,
    paradigm: str,
    device: torch.device,
    seed: int = 42,
    n_rounds_per_season: int = 4,
    local_epochs_per_round: int = 4,
    lr: float = 2e-3,
    lambda_ewc: float = 0.15,
    lambda_rep: float = 0.35,
    self_weight: float = 0.5,
    sim_tau: float = 2.0,
    fisher_beta: float = 1.5,
    init_shared_backbone: Optional[Dict[str, torch.Tensor]] = None,
    use_time_feats: bool = True,
) -> Dict:
    """
    Execute a full 8-season DFCL experiment for one paradigm.
    Returns R_mae [8x8], R_smape [8x8], CL metrics (AVG, CUR, BWT, Y2_Reentry),
    comm stats, per-node final MAE, and final consensus shared backbone.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    gpu_cache = gpu_data["cache"]
    n_nodes = bundle.n_nodes
    K = len(bundle.seasons)
    tf_dim = 5 if use_time_feats else 0

    # Initialize identical base architecture across all nodes
    base_model = DeCoPatchTST(
        seq_len=bundle.L,
        pred_len=bundle.H,
        time_feat_dim=tf_dim,
    ).to(device)
    if init_shared_backbone is not None:
        base_model.load_shared_state_dict({k: v.to(device) for k, v in init_shared_backbone.items()})

    models = [copy.deepcopy(base_model) for _ in range(n_nodes)]
    param_counts = models[0].count_params()

    # Continual learning state per node
    replay_buffers = [TinyReplayBuffer(max_per_season=2, max_total=12) for _ in range(n_nodes)]
    ewc_anchors: List[Optional[Dict[str, torch.Tensor]]] = [None] * n_nodes
    ewc_fishers: List[Optional[Dict[str, torch.Tensor]]] = [None] * n_nodes

    R_mae = np.zeros((K, K), dtype=np.float64)
    R_rmse = np.zeros((K, K), dtype=np.float64)
    R_smape = np.zeros((K, K), dtype=np.float64)
    reentry_mae: List[Optional[float]] = [None] * K
    reentry_smape: List[Optional[float]] = [None] * K
    season0_curve: List[float] = []

    use_ewc = paradigm == "DeCo_PatchTST_Proposed"
    use_replay = paradigm == "DeCo_PatchTST_Proposed"

    for s_idx in range(K):
        # 1. Prospective Zero-Shot Re-entry Evaluation BEFORE training on Season s_idx (for s_idx >= 1)
        if s_idx > 0:
            re_m, _, re_s, _ = evaluate_nodes_on_season(models, gpu_cache, s_idx, split="reentry")
            reentry_mae[s_idx] = re_m
            reentry_smape[s_idx] = re_s

        # 2. Training Phase for Season s_idx (skip if Local_Static and s_idx > 0)
        if not (paradigm == "Local_Static" and s_idx > 0):
            # Mild LR decay after Season 0 to protect acquired representations while adapting
            cur_lr = lr if s_idx == 0 else lr * 0.65
            optimizers = [
                torch.optim.AdamW(m.parameters(), lr=cur_lr, weight_decay=1e-4)
                for m in models
            ]

            for r in range(n_rounds_per_season):
                prev_shared = [m.shared_state_dict() for m in models]

                for nid in range(n_nodes):
                    if paradigm == "Joint_Offline_Oracle":
                        # Cumulative training data across Seasons [0..s_idx]
                        X = torch.cat([gpu_cache[t]["train"][nid][0] for t in range(s_idx + 1)], dim=0)
                        Y = torch.cat([gpu_cache[t]["train"][nid][1] for t in range(s_idx + 1)], dim=0)
                        Xt = torch.cat([gpu_cache[t]["train"][nid][2] for t in range(s_idx + 1)], dim=0)
                        Yt = torch.cat([gpu_cache[t]["train"][nid][3] for t in range(s_idx + 1)], dim=0)
                    else:
                        X, Y, Xt, Yt = gpu_cache[s_idx]["train"][nid]

                    train_node_epochs(
                        model=models[nid],
                        optimizer=optimizers[nid],
                        X=X,
                        Y=Y,
                        Xt=Xt,
                        Yt=Yt,
                        epochs=local_epochs_per_round,
                        batch_size=32,
                        replay_buf=replay_buffers[nid] if use_replay else None,
                        lambda_rep=lambda_rep if use_replay else 0.0,
                        ewc_anchor=ewc_anchors[nid] if use_ewc else None,
                        ewc_fisher=ewc_fishers[nid] if use_ewc else None,
                        lambda_ewc=lambda_ewc if use_ewc else 0.0,
                    )

                # Communication / Aggregation Step
                if paradigm == "Centralized_FedAvg":
                    aggregate_fedavg_all(models)
                elif paradigm == "Standard_Gossip":
                    aggregate_gossip_uniform(models, bundle.adjacency, decoupled=False, self_weight=self_weight)
                elif paradigm == "Decoupled_Gossip":
                    aggregate_gossip_uniform(models, bundle.adjacency, decoupled=True, self_weight=self_weight)
                elif paradigm == "DeCo_PatchTST_Proposed":
                    aggregate_fisher_guided_gossip(
                        models=models,
                        prev_shared=prev_shared,
                        fishers=ewc_fishers,
                        adjacency=bundle.adjacency,
                        self_weight=self_weight,
                        sim_tau=sim_tau,
                        fisher_beta=fisher_beta,
                    )

                # Track Season 0 convergence curve (useful for Cross-Domain warm-start plot!)
                if s_idx == 0:
                    val_m, _, _, _ = evaluate_nodes_on_season(models, gpu_cache, 0, split="val")
                    season0_curve.append(val_m)

            # 3. End-of-Season Continual Consolidation (Update Fisher EMA & Tiny Replay Buffer)
            if use_ewc or use_replay:
                for nid in range(n_nodes):
                    X, Y, Xt, Yt = gpu_cache[s_idx]["train"][nid]
                    if use_replay:
                        replay_buffers[nid].add_season_exemplars(X, Y, Xt, Yt)
                    if use_ewc:
                        f_curr = estimate_backbone_fisher(models[nid], X, Y, Xt, Yt)
                        if ewc_fishers[nid] is None:
                            ewc_fishers[nid] = f_curr
                        else:
                            ewc_fishers[nid] = {
                                k: 0.65 * ewc_fishers[nid][k] + 0.35 * f_curr[k]
                                for k in f_curr
                            }
                        ewc_anchors[nid] = models[nid].shared_state_dict()

        # 4. Evaluate full row R[s_idx, 0..K-1]
        for eval_s in range(K):
            m_mae, m_rmse, m_smape, _ = evaluate_nodes_on_season(models, gpu_cache, eval_s, split="test")
            R_mae[s_idx, eval_s] = m_mae
            R_rmse[s_idx, eval_s] = m_rmse
            R_smape[s_idx, eval_s] = m_smape

    # Compute per-node final MAE averaged over all 8 seasons (for fairness/subgroup breakdown!)
    per_node_maes = np.zeros((K, n_nodes), dtype=np.float32)
    for eval_s in range(K):
        _, _, _, node_arr = evaluate_nodes_on_season(models, gpu_cache, eval_s, split="test")
        per_node_maes[eval_s] = node_arr

    # Consensus shared backbone for Cross-Domain Transfer (London -> Ausgrid)
    keys = list(models[0].shared_state_dict().keys())
    consensus_backbone = {
        k: torch.stack([m.shared_state_dict()[k].float() for m in models], dim=0).mean(dim=0).cpu()
        for k in keys
    }

    # Exact communication accounting
    n_edges = int((bundle.adjacency > 0).sum() // 2)
    if paradigm in ("Local_Static", "Local_Naive_CL", "Joint_Offline_Oracle"):
        comm = compute_comm_cost(0, n_nodes, n_edges, n_rounds_per_season, K, mode="local")
    elif paradigm == "Centralized_FedAvg":
        comm = compute_comm_cost(param_counts["total"], n_nodes, n_edges, n_rounds_per_season, K, mode="centralized")
    elif paradigm == "Standard_Gossip":
        comm = compute_comm_cost(param_counts["total"], n_nodes, n_edges, n_rounds_per_season, K, mode="decentralized")
    elif paradigm == "Decoupled_Gossip":
        comm = compute_comm_cost(param_counts["shared"], n_nodes, n_edges, n_rounds_per_season, K, mode="decentralized")
    else:  # DeCo_PatchTST_Proposed
        comm = compute_comm_cost(
            param_counts["shared"], n_nodes, n_edges, n_rounds_per_season, K, mode="decentralized", include_fisher=True
        )

    return {
        "paradigm": paradigm,
        "R_mae": R_mae,
        "R_rmse": R_rmse,
        "R_smape": R_smape,
        "reentry_mae": reentry_mae,
        "reentry_smape": reentry_smape,
        "cl_mae": compute_cl_metrics(R_mae, reentry_mae),
        "cl_rmse": compute_cl_metrics(R_rmse),
        "cl_smape": compute_cl_metrics(R_smape, reentry_smape),
        "per_node_season_mae": per_node_maes,
        "season0_val_curve": season0_curve,
        "comm": comm,
        "param_counts": param_counts,
        "consensus_backbone": consensus_backbone,
    }
