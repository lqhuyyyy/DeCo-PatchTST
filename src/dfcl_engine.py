"""
Decentralized Federated Continual Learning (DFCL) Simulation Engine for ICIIT2027.

Supports:
  - All Axis-B paradigms on identical DeCoPatchTST architecture, including:
      Local_Static, Local_Naive_CL, Centralized_FedAvg, Centralized_FedProx,
      Centralized_FedAvg_CL (Server + EWC + Tiny Replay), Standard_Gossip,
      Decoupled_Gossip, DeCo_PatchTST_Proposed, Joint_Offline_Oracle
  - Modular Component Isolation Ablation flags:
      (use_cosine, use_ewc, use_head_ewc [Dual-Scope EWC], use_fisher_gossip,
       use_replay, replay_max_total, custom_adjacency, non_negative)
  - Matched-degree connected Random Graph generator for Domain vs Random topology ablation
  - Dense Rolling-Origin evaluation (stride=48 -> 8 test windows/season/node, strictly disjoint from Train/Val)
  - Differential Warm-Start LR (backbone_lr_mult) for Cross-Hemisphere Transfer
  - Per-node MAE arrays for paired Wilcoxon signed-rank statistical testing
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import ICIIT2027DatasetBundle
from src.metrics import compute_cl_metrics, compute_comm_cost, compute_forecast_metrics
from src.models import DeCoPatchTST


# ---------------------------------------------------------------------------
# Fast GPU Tensor Cache (Includes Both Non-Overlapping & Rolling-Origin Test)
# ---------------------------------------------------------------------------

def build_gpu_season_cache(
    bundle: ICIIT2027DatasetBundle,
    channel_idx: int,
    device: torch.device,
    include_rolling_test: bool = True,
) -> Dict:
    """
    Pre-slice all (node, season, split) windows onto GPU once.
    Splits cached:
      - 'train'        : daily-strided (stride=48, 42-44 windows/season)
      - 'val'          : non-overlapping (stride=336, 1 window/season)
      - 'test'         : non-overlapping (stride=336, 2 windows/season)
      - 'test_rolling' : dense rolling-origin inside disjoint 21-day Test segment
                         (stride=48 -> 8 windows/season/node, zero overlap with Train/Val!)
      - 'reentry'      : first 21 days of season (stride=336, 2 windows)
    """
    splits = ("train", "val", "test", "reentry", "test_rolling") if include_rolling_test else ("train", "val", "test", "reentry")
    cache = {s: {sp: {} for sp in splits} for s in range(len(bundle.seasons))}
    scalers = {}

    for nid in range(bundle.n_nodes):
        mu, sigma = bundle.fit_node_scaler_s0(nid, channel_idx)
        scalers[nid] = (mu, sigma)
        for s_idx in range(len(bundle.seasons)):
            for sp in ("train", "val", "test", "reentry"):
                X, Y, Xt, Yt = bundle.get_node_windows(nid, s_idx, sp, channel_idx)
                cache[s_idx][sp][nid] = (
                    torch.from_numpy(X).to(device),
                    torch.from_numpy(Y).to(device),
                    torch.from_numpy(Xt).to(device),
                    torch.from_numpy(Yt).to(device),
                )
            if include_rolling_test:
                Xr, Yr, Xtr, Ytr = bundle.get_node_windows(nid, s_idx, "test", channel_idx, stride=48)
                cache[s_idx]["test_rolling"][nid] = (
                    torch.from_numpy(Xr).to(device),
                    torch.from_numpy(Yr).to(device),
                    torch.from_numpy(Xtr).to(device),
                    torch.from_numpy(Ytr).to(device),
                )
    return {"cache": cache, "scalers": scalers}


# ---------------------------------------------------------------------------
# Matched-Degree Connected Random Graph Builder (For Topology Ablation)
# ---------------------------------------------------------------------------

def build_matched_random_graph(reference_adj: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Create an undirected connected random graph with the EXACT same number of nodes N
    and number of undirected edges |E| as reference_adj (uniform edge weight = 1.0).
    Used to cleanly isolate the benefit of Domain-Aware (ACORN/GPS) P2P graphs.
    """
    rng = np.random.default_rng(seed)
    n = reference_adj.shape[0]
    target_edges = int((reference_adj > 0).sum() // 2)
    adj = np.zeros((n, n), dtype=np.float32)

    # Start with a random spanning tree to guarantee 100% connectivity
    perm = rng.permutation(n)
    for idx in range(1, n):
        u = int(perm[idx])
        v = int(perm[rng.integers(0, idx)])
        adj[u, v] = 1.0
        adj[v, u] = 1.0

    # Add remaining random edges until exact |E| is reached
    existing = n - 1
    candidates = [(i, j) for i in range(n) for j in range(i + 1, n) if adj[i, j] == 0]
    rng.shuffle(candidates)
    for u, v in candidates[: max(0, target_edges - existing)]:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj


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
        if self.max_per_season == 1:
            idx = np.array([n // 2], dtype=int)
        else:
            idx = np.linspace(0, n - 1, min(self.max_per_season, n), dtype=int)
        self.items.append(
            (
                X[idx].detach().clone(),
                Y[idx].detach().clone(),
                Xt[idx].detach().clone(),
                Yt[idx].detach().clone(),
            )
        )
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
    """Empirical diagonal Fisher F_k = E[(dL/dtheta_k)^2] normalized to mean ~ 1.0."""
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


def estimate_dual_fisher(
    model: DeCoPatchTST,
    X: torch.Tensor,
    Y: torch.Tensor,
    Xt: torch.Tensor,
    Yt: torch.Tensor,
    huber_delta: float = 0.5,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Dual-Scope Diagonal Fisher Estimation in a single backward pass (0 extra P2P bytes):
      - bb_fisher    : Shared Backbone (theta_i) Fisher normalized independently to mean ~ 1.0
      - local_fisher : Local Private Module (phi_i = RevIN + Factorized Head) Fisher
                       normalized independently to mean ~ 1.0 and kept strictly on-device.
    """
    model.eval()
    bb_fisher = {
        name: torch.zeros_like(param, device=param.device)
        for name, param in model.backbone.named_parameters()
        if param.requires_grad
    }
    local_fisher = {}
    for prefix, mod in (("revin", model.revin), ("head", model.head)):
        for name, param in mod.named_parameters():
            if param.requires_grad:
                local_fisher[f"{prefix}.{name}"] = torch.zeros_like(param, device=param.device)

    n = X.size(0)
    if n == 0:
        return bb_fisher, local_fisher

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
                bb_fisher[name] += param.grad.detach() ** 2
        for prefix, mod in (("revin", model.revin), ("head", model.head)):
            for name, param in mod.named_parameters():
                if param.requires_grad and param.grad is not None:
                    local_fisher[f"{prefix}.{name}"] += param.grad.detach() ** 2
        n_batches += 1

    for fdict in (bb_fisher, local_fisher):
        total_sum = 0.0
        total_cnt = 0
        for name in fdict:
            fdict[name] /= max(1, n_batches)
            total_sum += float(fdict[name].sum().item())
            total_cnt += fdict[name].numel()
        global_mean = max(total_sum / max(1, total_cnt), 1e-12)
        for name in fdict:
            fdict[name] = torch.clamp(fdict[name] / global_mean, max=10.0)

    return bb_fisher, local_fisher


def flatten_delta(
    curr_state: Dict[str, torch.Tensor],
    prev_state: Dict[str, torch.Tensor],
) -> torch.Tensor:
    parts = [(curr_state[k] - prev_state[k]).reshape(-1) for k in curr_state]
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Aggregation Operators (FedAvg, Uniform Gossip, Modular Fisher/Cosine Gossip)
# ---------------------------------------------------------------------------

def aggregate_fedavg_all(models: List[DeCoPatchTST]) -> None:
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
    use_cosine: bool = True,
    use_fisher_gossip: bool = True,
) -> None:
    """
    Modular Decoupled P2P Gossip supporting clean component isolation:
      - use_cosine=False        -> peer weights proportional only to graph prior A_ij
      - use_fisher_gossip=False -> sets effective beta=0.0 (no Fisher coordinate weighting)
    """
    n = len(models)
    curr_shared = [m.shared_state_dict() for m in models]
    if use_cosine:
        deltas = [flatten_delta(curr_shared[i], prev_shared[i]) for i in range(n)]
        delta_norms = [torch.norm(d) + 1e-8 for d in deltas]
    keys = list(curr_shared[0].keys())
    eff_beta = fisher_beta if use_fisher_gossip else 0.0

    for i in range(n):
        nbrs = np.where(adjacency[i] > 0)[0]
        if len(nbrs) == 0:
            continue

        scores = []
        for j in nbrs:
            if use_cosine:
                cos_sim = float(torch.dot(deltas[i], deltas[j]).item() / (delta_norms[i] * delta_norms[j]).item())
                cos_sim = float(np.clip(cos_sim, -1.0, 1.0))
                scores.append(float(adjacency[i, j]) * np.exp(sim_tau * cos_sim))
            else:
                scores.append(float(adjacency[i, j]))
        scores = np.array(scores, dtype=np.float64)
        peer_weights = (scores / (scores.sum() + 1e-12)) * (1.0 - self_weight)

        fi = fishers[i] if eff_beta > 0.0 else None
        new_state = {}
        for k in keys:
            t_i = curr_shared[i][k].float()
            if fi is not None and k in fi:
                imp_i = self_weight * (1.0 + eff_beta * fi[k].float())
            else:
                imp_i = torch.full_like(t_i, self_weight)

            num = imp_i * t_i
            den = imp_i.clone()

            for idx_n, j in enumerate(nbrs):
                wj = float(peer_weights[idx_n])
                fj = fishers[j] if eff_beta > 0.0 else None
                if fj is not None and k in fj:
                    imp_j = wj * (1.0 + eff_beta * fj[k].float())
                else:
                    imp_j = wj
                num = num + imp_j * curr_shared[j][k].float()
                den = den + imp_j

            new_state[k] = (num / (den + 1e-8)).to(curr_shared[i][k].dtype)

        models[i].load_shared_state_dict(new_state)


# ---------------------------------------------------------------------------
# Main DFCL Experiment Runner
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
    local_ewc_anchor: Optional[Dict[str, torch.Tensor]] = None,
    local_ewc_fisher: Optional[Dict[str, torch.Tensor]] = None,
    lambda_head_ewc: float = 0.0,
    prox_anchor: Optional[Dict[str, torch.Tensor]] = None,
    mu_prox: float = 0.0,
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

            if rep_batch is not None and lambda_rep > 0.0:
                rX, rY, rXt, rYt = rep_batch
                r_pred = model(rX, rXt, rYt)
                loss = loss + lambda_rep * F.huber_loss(r_pred, rY, delta=huber_delta)

            if ewc_anchor is not None and ewc_fisher is not None and lambda_ewc > 0.0:
                ewc_pen = 0.0
                for name, param in model.backbone.named_parameters():
                    if param.requires_grad and name in ewc_fisher:
                        ewc_pen = ewc_pen + (ewc_fisher[name] * (param - ewc_anchor[name]) ** 2).mean()
                loss = loss + lambda_ewc * ewc_pen

            if local_ewc_anchor is not None and local_ewc_fisher is not None and lambda_head_ewc > 0.0:
                local_pen = 0.0
                for prefix, mod in (("revin", model.revin), ("head", model.head)):
                    for name, param in mod.named_parameters():
                        fkey = f"{prefix}.{name}"
                        if param.requires_grad and fkey in local_ewc_fisher:
                            local_pen = local_pen + (local_ewc_fisher[fkey] * (param - local_ewc_anchor[fkey]) ** 2).mean()
                loss = loss + lambda_head_ewc * local_pen

            if prox_anchor is not None and mu_prox > 0.0:
                prox_pen = 0.0
                for name, param in model.named_parameters():
                    if param.requires_grad and name in prox_anchor:
                        prox_pen = prox_pen + ((param - prox_anchor[name]) ** 2).sum()
                loss = loss + 0.5 * mu_prox * prox_pen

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
    bundle: ICIIT2027DatasetBundle,
    gpu_data: Dict,
    paradigm: str,
    device: torch.device,
    seed: int = 42,
    n_rounds_per_season: int = 4,
    local_epochs_per_round: int = 4,
    lr: float = 2e-3,
    backbone_lr_mult: float = 1.0,
    lambda_ewc: float = 0.15,
    lambda_rep: float = 0.35,
    self_weight: float = 0.5,
    sim_tau: float = 2.0,
    fisher_beta: float = 1.5,
    init_shared_backbone: Optional[Dict[str, torch.Tensor]] = None,
    use_time_feats: bool = True,
    # Explicit modular ablation overrides (None -> default from paradigm name)
    use_cosine: Optional[bool] = None,
    use_ewc: Optional[bool] = None,
    use_head_ewc: bool = False,
    lambda_head_ewc: float = 0.5,
    use_fisher_gossip: Optional[bool] = None,
    use_replay: Optional[bool] = None,
    replay_max_per_season: int = 2,
    replay_max_total: int = 12,
    mu_prox: float = 0.01,
    non_negative: bool = False,
    custom_adjacency: Optional[np.ndarray] = None,
    fast_eval_only_diag_and_final: bool = False,
) -> Dict:
    """Execute a full 8-season DFCL run with optional component isolation, Dual-Scope EWC & dense rolling-origin test."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    gpu_cache = gpu_data["cache"]
    has_rolling = "test_rolling" in gpu_cache[0]
    adj_mat = custom_adjacency if custom_adjacency is not None else bundle.adjacency
    n_nodes = bundle.n_nodes
    K = len(bundle.seasons)
    tf_dim = 5 if use_time_feats else 0

    base_model = DeCoPatchTST(
        seq_len=bundle.L,
        pred_len=bundle.H,
        time_feat_dim=tf_dim,
        non_negative=non_negative,
    ).to(device)
    if init_shared_backbone is not None:
        base_model.load_shared_state_dict({k: v.to(device) for k, v in init_shared_backbone.items()})

    models = [copy.deepcopy(base_model) for _ in range(n_nodes)]
    param_counts = models[0].count_params()

    replay_buffers = [
        TinyReplayBuffer(max_per_season=replay_max_per_season, max_total=max(1, replay_max_total))
        for _ in range(n_nodes)
    ]
    ewc_anchors: List[Optional[Dict[str, torch.Tensor]]] = [None] * n_nodes
    ewc_fishers: List[Optional[Dict[str, torch.Tensor]]] = [None] * n_nodes
    local_ewc_anchors: List[Optional[Dict[str, torch.Tensor]]] = [None] * n_nodes
    local_ewc_fishers: List[Optional[Dict[str, torch.Tensor]]] = [None] * n_nodes

    R_mae = np.zeros((K, K), dtype=np.float64)
    R_rmse = np.zeros((K, K), dtype=np.float64)
    R_smape = np.zeros((K, K), dtype=np.float64)
    R_roll_mae = np.zeros((K, K), dtype=np.float64) if has_rolling else None
    per_node_maes = np.zeros((K, n_nodes), dtype=np.float32)
    per_node_roll_maes = np.zeros((K, n_nodes), dtype=np.float32) if has_rolling else None
    reentry_mae: List[Optional[float]] = [None] * K
    reentry_smape: List[Optional[float]] = [None] * K
    season0_curve: List[float] = []

    is_proposed_family = paradigm == "DeCo_PatchTST_Proposed"
    is_fedavg_cl = paradigm == "Centralized_FedAvg_CL"
    is_fedprox = paradigm == "Centralized_FedProx"

    flag_cosine = (is_proposed_family if use_cosine is None else use_cosine)
    flag_ewc = ((is_proposed_family or is_fedavg_cl) if use_ewc is None else use_ewc)
    flag_head_ewc = bool(use_head_ewc)
    flag_fisher_gossip = (is_proposed_family if use_fisher_gossip is None else use_fisher_gossip)
    flag_replay = ((is_proposed_family or is_fedavg_cl) if use_replay is None else use_replay) and (replay_max_total > 0)
    need_fisher_est = flag_ewc or flag_fisher_gossip or flag_head_ewc

    for s_idx in range(K):
        if s_idx > 0:
            re_m, _, re_s, _ = evaluate_nodes_on_season(models, gpu_cache, s_idx, split="reentry")
            reentry_mae[s_idx] = re_m
            reentry_smape[s_idx] = re_s

        if not (paradigm == "Local_Static" and s_idx > 0):
            cur_lr = lr if s_idx == 0 else lr * 0.65
            # Support Differential LR on Season 0 (e.g., backbone_lr_mult=0.25 for warm-start transfer)
            bb_lr = cur_lr * (backbone_lr_mult if s_idx == 0 else 1.0)
            optimizers = [
                torch.optim.AdamW(
                    [
                        {"params": m.backbone.parameters(), "lr": bb_lr},
                        {"params": list(m.revin.parameters()) + list(m.head.parameters()), "lr": cur_lr},
                    ],
                    weight_decay=1e-4,
                )
                for m in models
            ]

            for r in range(n_rounds_per_season):
                prev_shared = [m.shared_state_dict() for m in models]
                prox_anchors = (
                    [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in models]
                    if is_fedprox
                    else None
                )

                for nid in range(n_nodes):
                    if paradigm == "Joint_Offline_Oracle":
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
                        replay_buf=replay_buffers[nid] if flag_replay else None,
                        lambda_rep=lambda_rep if flag_replay else 0.0,
                        ewc_anchor=ewc_anchors[nid] if flag_ewc else None,
                        ewc_fisher=ewc_fishers[nid] if flag_ewc else None,
                        lambda_ewc=lambda_ewc if flag_ewc else 0.0,
                        local_ewc_anchor=local_ewc_anchors[nid] if flag_head_ewc else None,
                        local_ewc_fisher=local_ewc_fishers[nid] if flag_head_ewc else None,
                        lambda_head_ewc=lambda_head_ewc if flag_head_ewc else 0.0,
                        prox_anchor=prox_anchors[nid] if is_fedprox else None,
                        mu_prox=mu_prox if is_fedprox else 0.0,
                    )

                # Aggregation
                if paradigm in ("Centralized_FedAvg", "Centralized_FedProx", "Centralized_FedAvg_CL"):
                    aggregate_fedavg_all(models)
                elif paradigm == "Standard_Gossip":
                    aggregate_gossip_uniform(models, adj_mat, decoupled=False, self_weight=self_weight)
                elif paradigm == "Decoupled_Gossip":
                    aggregate_gossip_uniform(models, adj_mat, decoupled=True, self_weight=self_weight)
                elif is_proposed_family:
                    aggregate_fisher_guided_gossip(
                        models=models,
                        prev_shared=prev_shared,
                        fishers=ewc_fishers,
                        adjacency=adj_mat,
                        self_weight=self_weight,
                        sim_tau=sim_tau,
                        fisher_beta=fisher_beta,
                        use_cosine=flag_cosine,
                        use_fisher_gossip=flag_fisher_gossip,
                    )

                if s_idx == 0:
                    val_m, _, _, _ = evaluate_nodes_on_season(models, gpu_cache, 0, split="val")
                    season0_curve.append(val_m)

            if need_fisher_est or flag_replay:
                for nid in range(n_nodes):
                    X, Y, Xt, Yt = gpu_cache[s_idx]["train"][nid]
                    if flag_replay:
                        replay_buffers[nid].add_season_exemplars(X, Y, Xt, Yt)
                    if need_fisher_est:
                        if flag_head_ewc:
                            f_curr, lf_curr = estimate_dual_fisher(models[nid], X, Y, Xt, Yt)
                            if local_ewc_fishers[nid] is None:
                                local_ewc_fishers[nid] = lf_curr
                            else:
                                local_ewc_fishers[nid] = {
                                    k: 0.65 * local_ewc_fishers[nid][k] + 0.35 * lf_curr[k]
                                    for k in lf_curr
                                }
                            local_ewc_anchors[nid] = models[nid].local_state_dict()
                        else:
                            f_curr = estimate_backbone_fisher(models[nid], X, Y, Xt, Yt)

                        if ewc_fishers[nid] is None:
                            ewc_fishers[nid] = f_curr
                        else:
                            ewc_fishers[nid] = {
                                k: 0.65 * ewc_fishers[nid][k] + 0.35 * f_curr[k]
                                for k in f_curr
                            }
                        ewc_anchors[nid] = models[nid].shared_state_dict()

        # Evaluate full row (or diagonal + final row only if fast_eval_only_diag_and_final=True)
        eval_seasons = range(K) if (not fast_eval_only_diag_and_final or s_idx == K - 1) else (s_idx,)
        for eval_s in eval_seasons:
            m_mae, m_rmse, m_smape, node_arr = evaluate_nodes_on_season(models, gpu_cache, eval_s, split="test")
            R_mae[s_idx, eval_s] = m_mae
            R_rmse[s_idx, eval_s] = m_rmse
            R_smape[s_idx, eval_s] = m_smape
            if s_idx == K - 1:
                per_node_maes[eval_s] = node_arr
            if has_rolling:
                rm_mae, _, _, rnode_arr = evaluate_nodes_on_season(models, gpu_cache, eval_s, split="test_rolling")
                R_roll_mae[s_idx, eval_s] = rm_mae
                if s_idx == K - 1:
                    per_node_roll_maes[eval_s] = rnode_arr

    keys = list(models[0].shared_state_dict().keys())
    consensus_backbone = {
        k: torch.stack([m.shared_state_dict()[k].float() for m in models], dim=0).mean(dim=0).cpu()
        for k in keys
    }

    n_edges = int((adj_mat > 0).sum() // 2)
    if paradigm in ("Local_Static", "Local_Naive_CL", "Joint_Offline_Oracle"):
        comm = compute_comm_cost(0, n_nodes, n_edges, n_rounds_per_season, K, mode="local")
    elif paradigm in ("Centralized_FedAvg", "Centralized_FedProx", "Centralized_FedAvg_CL"):
        comm = compute_comm_cost(param_counts["total"], n_nodes, n_edges, n_rounds_per_season, K, mode="centralized")
    elif paradigm == "Standard_Gossip":
        comm = compute_comm_cost(param_counts["total"], n_nodes, n_edges, n_rounds_per_season, K, mode="decentralized")
    elif paradigm == "Decoupled_Gossip" or not flag_fisher_gossip:
        comm = compute_comm_cost(param_counts["shared"], n_nodes, n_edges, n_rounds_per_season, K, mode="decentralized", include_fisher=False)
    else:
        comm = compute_comm_cost(param_counts["shared"], n_nodes, n_edges, n_rounds_per_season, K, mode="decentralized", include_fisher=True)

    out = {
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
    if has_rolling:
        out["R_roll_mae"] = R_roll_mae
        out["cl_roll_mae"] = compute_cl_metrics(R_roll_mae, reentry_mae)
        out["per_node_season_roll_mae"] = per_node_roll_maes
    return out
