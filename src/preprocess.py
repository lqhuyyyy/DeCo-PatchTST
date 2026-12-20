"""
Mốc 1: Deterministic Preprocessing, Leakage-Free 8-Season Splitting,
P2P Decentralized Graph Construction, and Kaggle Bundle Export
for Smart Meters in London (45 HH) & Ausgrid Solar Home (60 HH).

Outputs saved to processed_data/:
  - london_45hh_2012_2013.npz      (values [45, 1, 35088], valid_mask, long_gap_mask, time_feats [6, 35088])
  - ausgrid_60hh_2011_2013.npz     (values [60, 3, 35088], valid_mask, long_gap_mask, time_feats [6, 35088])
  - london_metadata.csv / ausgrid_metadata.csv
  - london_graph.npz / ausgrid_graph.npz
  - season_splits.json
  - eda_summary.json
  - iciit2027_kaggle_bundle.zip
"""

import json
import math
import os
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    AUSGRID_END,
    AUSGRID_N_PER_REGION,
    AUSGRID_RAW_DIR,
    AUSGRID_REGIONS,
    AUSGRID_SEASONS,
    AUSGRID_START,
    EVAL_STRIDE,
    HORIZON_H,
    LONDON_ACORN_GROUPS,
    LONDON_END,
    LONDON_RAW_DIR,
    LONDON_SEASONS,
    LONDON_START,
    LONDON_STD_PER_ACORN,
    LONDON_TOU_PER_ACORN,
    LOOKBACK_L,
    MAX_LOAD_KWH_30M,
    P2P_K_NEIGHBORS,
    PROCESSED_DIR,
    PV_CAPACITY_TOL,
    SEED,
    STEPS_PER_DAY,
    TEST_DAYS,
    TRAIN_STRIDE,
    VAL_DAYS,
)


# ---------------------------------------------------------------------------
# 1. Time Features & Leakage-Free Imputation Helpers
# ---------------------------------------------------------------------------

def build_time_features(start_date: str, end_date: str) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """
    Build cyclical 30-min interval-start time features of shape [6, T]:
      0: sin(time_of_day), 1: cos(time_of_day)   [period = 48]
      2: sin(day_of_week), 3: cos(day_of_week)   [period = 7]
      4: is_weekend                              [0.0 or 1.0]
      5: sin(day_of_year)                        [optional ablation]
    """
    dt_index = pd.date_range(
        start=f"{start_date} 00:00:00",
        end=f"{end_date} 23:30:00",
        freq="30min",
    )
    tod = dt_index.hour * 2 + (dt_index.minute // 30)  # 0..47
    dow = dt_index.day_of_week.to_numpy(dtype=np.float32)  # 0=Mon..6=Sun
    doy = dt_index.day_of_year.to_numpy(dtype=np.float32)

    feats = np.stack(
        [
            np.sin(2.0 * np.pi * tod / 48.0),
            np.cos(2.0 * np.pi * tod / 48.0),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            (dow >= 5).astype(np.float32),
            np.sin(2.0 * np.pi * doy / 365.25),
        ],
        axis=0,
    ).astype(np.float32)
    return feats, dt_index


def find_missing_runs(is_nan: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (start_idx, end_idx_exclusive) for contiguous NaN runs."""
    runs = []
    n = len(is_nan)
    i = 0
    while i < n:
        if is_nan[i]:
            j = i + 1
            while j < n and is_nan[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def impute_series(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    3-tier missing-value handling:
      - Tier 1 (gap <= 4 steps / 2h): linear interpolation
      - Tier 2 (5..48 steps / 2h..24h): seasonal copy from t-48 or t-336 (fallback t+48)
      - Tier 3 (gap > 48 steps / >1d): flagged in long_gap_mask so window builder excludes it,
        then filled seasonally strictly to keep array finite.
    Returns: (cleaned_arr, valid_mask, long_gap_mask, stats)
    """
    x = arr.astype(np.float64).copy()
    is_nan = np.isnan(x)
    valid_mask = (~is_nan).astype(np.uint8)
    long_gap_mask = np.zeros(len(x), dtype=np.uint8)

    runs = find_missing_runs(is_nan)
    max_gap = max((e - s for s, e in runs), default=0)
    tier_counts = {"short_le4": 0, "med_5_48": 0, "long_gt48": 0}

    # First pass: linear interpolation for short gaps <= 4 steps
    for s, e in runs:
        length = e - s
        if length <= 4:
            tier_counts["short_le4"] += length
            left = x[s - 1] if s > 0 and not np.isnan(x[s - 1]) else np.nan
            right = x[e] if e < len(x) and not np.isnan(x[e]) else np.nan
            if not np.isnan(left) and not np.isnan(right):
                x[s:e] = np.linspace(left, right, length + 2)[1:-1]
            elif not np.isnan(left):
                x[s:e] = left
            elif not np.isnan(right):
                x[s:e] = right

    # Second pass: seasonal fill for medium (5..48) and long (>48) gaps
    for s, e in runs:
        length = e - s
        if length > 4:
            if length <= 48:
                tier_counts["med_5_48"] += length
            else:
                tier_counts["long_gt48"] += length
                long_gap_mask[s:e] = 1
            for t in range(s, e):
                val = np.nan
                for lag in (-48, -336, 48, 336, -96, 96):
                    idx = t + lag
                    if 0 <= idx < len(x) and not np.isnan(x[idx]):
                        val = x[idx]
                        break
                if np.isnan(val):
                    val = np.nanmedian(x)
                x[t] = val

    # Safety check for any remaining NaN
    if np.isnan(x).any():
        x = np.nan_to_num(x, nan=float(np.nanmedian(x)))

    stats = {
        "n_missing": int(is_nan.sum()),
        "missing_pct": round(100.0 * float(is_nan.mean()), 4),
        "max_consecutive_gap": int(max_gap),
        "tier_counts": tier_counts,
    }
    return x.astype(np.float32), valid_mask, long_gap_mask, stats


# ---------------------------------------------------------------------------
# 2. Chronological 8-Season Split Specification (Zero Overlap Guarantee)
# ---------------------------------------------------------------------------

def build_season_splits(
    seasons_spec: List[Tuple[str, str, str]],
    dataset_start: str,
    total_steps: int,
) -> List[Dict]:
    """
    Create strictly disjoint Train / Val / Test step spans for each season:
      Train: [s_start, s_end - (VAL_DAYS + TEST_DAYS)*48)
      Val  : [val_start, val_end)    -> length = 14 days (1 full L=336 -> H=336 window)
      Test : [test_start, s_end)     -> length = 21 days (2 non-overlapping target weeks)
      Re-entry (Zero-shot FWT): first 21 days of season [s_start, s_start + 21*48)
        evaluated BEFORE training on season m.
    Guarantees:
      - Zero timestamp overlap between Train, Val, and Test within every season.
      - Train windows (X+Y) never touch Val or Test timestamps.
    """
    base_ts = pd.Timestamp(dataset_start)
    splits = []
    for idx, (name, s_date, e_date) in enumerate(seasons_spec):
        s_day = (pd.Timestamp(s_date) - base_ts).days
        e_day = (pd.Timestamp(e_date) - base_ts).days + 1  # exclusive
        s_step = s_day * STEPS_PER_DAY
        e_step = e_day * STEPS_PER_DAY
        assert 0 <= s_step < e_step <= total_steps, f"Out-of-bounds season {name}"

        n_days = e_day - s_day
        test_steps = TEST_DAYS * STEPS_PER_DAY
        val_steps = VAL_DAYS * STEPS_PER_DAY
        train_end = e_step - val_steps - test_steps
        val_end = e_step - test_steps

        assert train_end - s_step >= LOOKBACK_L + HORIZON_H, f"Train too short in {name}"
        assert val_end - train_end == LOOKBACK_L + HORIZON_H, f"Val exact 2-week check failed in {name}"
        assert e_step - val_end >= LOOKBACK_L + HORIZON_H, f"Test too short in {name}"

        # Count windows
        n_train_win = ((train_end - s_step) - (LOOKBACK_L + HORIZON_H)) // TRAIN_STRIDE + 1
        n_val_win = ((val_end - train_end) - (LOOKBACK_L + HORIZON_H)) // EVAL_STRIDE + 1
        n_test_win = ((e_step - val_end) - (LOOKBACK_L + HORIZON_H)) // EVAL_STRIDE + 1

        # Zero-shot re-entry window span: first 21 days (2 non-overlapping target weeks)
        reentry_end = s_step + TEST_DAYS * STEPS_PER_DAY
        n_reentry_win = ((reentry_end - s_step) - (LOOKBACK_L + HORIZON_H)) // EVAL_STRIDE + 1

        splits.append(
            {
                "season_idx": idx,
                "name": name,
                "start_date": s_date,
                "end_date": e_date,
                "n_days": n_days,
                "season_start": s_step,
                "season_end": e_step,
                "train_start": s_step,
                "train_end": train_end,
                "val_start": train_end,
                "val_end": val_end,
                "test_start": val_end,
                "test_end": e_step,
                "reentry_start": s_step,
                "reentry_end": reentry_end,
                "n_train_windows": int(n_train_win),
                "n_val_windows": int(n_val_win),
                "n_test_windows": int(n_test_win),
                "n_reentry_windows": int(n_reentry_win),
            }
        )
    return splits


# ---------------------------------------------------------------------------
# 3. P2P Decentralized Graph Builders (Connected & Symmetric)
# ---------------------------------------------------------------------------

def haversine_km(lat1: np.ndarray, lng1: np.ndarray, lat2: np.ndarray, lng2: np.ndarray) -> np.ndarray:
    """Pairwise Haversine distance matrix in kilometers."""
    r = 6371.0
    lat1_r, lng1_r = np.radians(lat1)[:, None], np.radians(lng1)[:, None]
    lat2_r, lng2_r = np.radians(lat2)[None, :], np.radians(lng2)[None, :]
    dlat = lat2_r - lat1_r
    dlng = lng2_r - lng1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlng / 2.0) ** 2
    return (2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).astype(np.float32)


def ensure_connected_graph(adj: np.ndarray, affinity: np.ndarray) -> np.ndarray:
    """Guarantee single connected component by adding strongest inter-component bridges."""
    n = adj.shape[0]
    adj = np.maximum(adj, adj.T).copy()
    np.fill_diagonal(adj, 0.0)

    def get_components(a: np.ndarray) -> List[List[int]]:
        visited = [False] * n
        comps = []
        for start in range(n):
            if not visited[start]:
                stack = [start]
                visited[start] = True
                comp = []
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for v in np.where(a[u] > 0)[0]:
                        if not visited[v]:
                            visited[v] = True
                            stack.append(int(v))
                comps.append(comp)
        return comps

    while True:
        comps = get_components(adj)
        if len(comps) <= 1:
            break
        # Connect component 0 to the best node across all other components
        best_u, best_v, best_score = -1, -1, -1e9
        c0 = comps[0]
        others = [v for comp in comps[1:] for v in comp]
        for u in c0:
            for v in others:
                if affinity[u, v] > best_score:
                    best_score = float(affinity[u, v])
                    best_u, best_v = u, v
        w = max(float(affinity[best_u, best_v]), 0.15)
        adj[best_u, best_v] = w
        adj[best_v, best_u] = w
    return adj


def graph_diagnostics(adj: np.ndarray) -> Dict:
    """Compute connectivity, average degree, and algebraic connectivity (Fiedler eigenvalue)."""
    binary = (adj > 0).astype(np.float64)
    degrees = binary.sum(axis=1)
    lap = np.diag(degrees) - binary
    eigvals = np.sort(np.linalg.eigvalsh(lap))
    return {
        "n_nodes": int(adj.shape[0]),
        "n_undirected_edges": int(binary.sum() // 2),
        "avg_degree": round(float(degrees.mean()), 2),
        "min_degree": int(degrees.min()),
        "max_degree": int(degrees.max()),
        "fiedler_value_lambda2": round(float(eigvals[1]), 4),
        "is_connected": bool(eigvals[1] > 1e-6),
    }


def build_london_graph(meta: pd.DataFrame, k: int = P2P_K_NEIGHBORS) -> Tuple[np.ndarray, Dict]:
    """
    Domain-aware P2P graph for 45 London households:
      - Same ACORN & same Tariff: base affinity 1.0
      - Same ACORN & diff Tariff: base affinity 0.70
      - Diff ACORN & same Tariff: base affinity 0.30 (small-world bridge candidates)
      - Diff ACORN & diff Tariff: base affinity 0.15
    Sparsified deterministically to top-k intra-cluster + 1 inter-cluster bridge per node.
    """
    rng = np.random.default_rng(SEED)
    n = len(meta)
    acorn = meta["Acorn_grouped"].to_numpy()
    tariff = meta["stdorToU"].to_numpy()

    affinity = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            same_a = acorn[i] == acorn[j]
            same_t = tariff[i] == tariff[j]
            if same_a and same_t:
                affinity[i, j] = 1.0
            elif same_a:
                affinity[i, j] = 0.70
            elif same_t:
                affinity[i, j] = 0.30
            else:
                affinity[i, j] = 0.15

    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        # Pick (k - 1) neighbors from same ACORN (preferring same tariff + small deterministic tie-break)
        same_idx = [j for j in range(n) if j != i and acorn[j] == acorn[i]]
        scores = affinity[i, same_idx] + rng.uniform(0, 0.05, size=len(same_idx))
        top_intra = [same_idx[idx] for idx in np.argsort(-scores)[: max(1, k - 1)]]
        for j in top_intra:
            adj[i, j] = affinity[i, j]
        # Pick 1 small-world bridge from a different ACORN group (preferring same tariff)
        diff_idx = [j for j in range(n) if acorn[j] != acorn[i]]
        d_scores = affinity[i, diff_idx] + rng.uniform(0, 0.05, size=len(diff_idx))
        bridge = diff_idx[int(np.argmax(d_scores))]
        adj[i, bridge] = affinity[i, bridge]

    adj = ensure_connected_graph(adj, affinity)
    return adj, graph_diagnostics(adj)


def build_ausgrid_graph(meta: pd.DataFrame, k: int = P2P_K_NEIGHBORS) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    GPS Haversine kNN P2P graph for 60 Ausgrid households:
      - Distance matrix D [60x60] in km from postcodes.csv (lat, lng)
      - Affinity W_ij = exp(-D_ij^2 / (2 * sigma^2)) with sigma = median non-zero kNN distance
      - Symmetrized kNN + guaranteed single connected component across NSW regions
    """
    n = len(meta)
    lat = meta["lat"].to_numpy(dtype=np.float64)
    lng = meta["lng"].to_numpy(dtype=np.float64)
    dist_km = haversine_km(lat, lng, lat, lng)

    # Bandwidth sigma based on median 6th-neighbor distance (min 10 km for stability)
    kth_dists = np.sort(dist_km, axis=1)[:, min(k, n - 1)]
    sigma_km = max(float(np.median(kth_dists[kth_dists > 0])), 10.0)
    affinity = np.exp(-(dist_km ** 2) / (2.0 * sigma_km ** 2)).astype(np.float32)
    np.fill_diagonal(affinity, 0.0)

    # Slightly break exact zero-distance ties (same postcode) by PV capacity similarity
    cap = meta["Generator Capacity"].to_numpy(dtype=np.float32)
    cap_diff = np.abs(cap[:, None] - cap[None, :])
    rank_dist = dist_km + 1e-3 * cap_diff

    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        order = np.argsort(rank_dist[i])
        nbrs = [int(j) for j in order if j != i][:k]
        for j in nbrs:
            adj[i, j] = max(float(affinity[i, j]), 0.15)

    adj = ensure_connected_graph(adj, affinity)
    diag = graph_diagnostics(adj)
    diag["sigma_km"] = round(sigma_km, 2)
    # Report mean edge length in km
    edge_dists = dist_km[np.triu(adj > 0, k=1)]
    diag["mean_edge_distance_km"] = round(float(edge_dists.mean()), 2)
    diag["median_edge_distance_km"] = round(float(np.median(edge_dists)), 2)
    return adj, dist_km, diag


# ---------------------------------------------------------------------------
# 4. London Preprocessing (45 Households, 2012-01-01 .. 2013-12-31)
# ---------------------------------------------------------------------------

def preprocess_london() -> Dict:
    print("\n" + "=" * 70)
    print("STEP A: PREPROCESSING LONDON SMART METERS (45 HH, 2012-2013)")
    print("=" * 70)

    info = pd.read_csv(os.path.join(LONDON_RAW_DIR, "informations_households.csv"))
    info = info[info["Acorn_grouped"].isin(LONDON_ACORN_GROUPS)].copy()

    # Scan daily_dataset.csv to rank candidate households in [LONDON_START, LONDON_END]
    daily = pd.read_csv(
        os.path.join(LONDON_RAW_DIR, "daily_dataset.csv"),
        usecols=["LCLid", "day", "energy_count", "energy_sum"],
    )
    daily["day"] = pd.to_datetime(daily["day"])
    s_ts, e_ts = pd.Timestamp(LONDON_START), pd.Timestamp(LONDON_END)
    n_days = (e_ts - s_ts).days + 1
    daily = daily[(daily["day"] >= s_ts) & (daily["day"] <= e_ts)]
    daily = daily[daily["LCLid"].isin(info["LCLid"])]

    agg = (
        daily.groupby("LCLid")
        .agg(
            days_present=("day", "nunique"),
            full_days=("energy_count", lambda x: int((x == 48).sum())),
            total_hh=("energy_count", "sum"),
            mean_daily_kwh=("energy_sum", "mean"),
        )
        .reset_index()
    )
    agg["coverage"] = agg["total_hh"] / (n_days * 48.0)
    cand = info.merge(agg, on="LCLid", how="inner")
    # Exclude dead/zero meters (mean daily < 0.5 kWh) and require >= 99% coverage
    cand = cand[(cand["coverage"] >= 0.99) & (cand["mean_daily_kwh"] >= 0.5)].copy()

    # Load hhblock data for top candidates per stratum to verify true half-hourly max gap
    selected_rows = []
    # Pre-rank candidates per (Acorn_grouped, stdorToU) by highest coverage & full_days
    pool_ids = set()
    stratum_pools = {}
    for ag in LONDON_ACORN_GROUPS:
        for tariff, target_n in [("Std", LONDON_STD_PER_ACORN), ("ToU", LONDON_TOU_PER_ACORN)]:
            sub = cand[(cand["Acorn_grouped"] == ag) & (cand["stdorToU"] == tariff)].sort_values(
                by=["coverage", "full_days", "LCLid"], ascending=[False, False, True]
            )
            # Take top pool (up to 3x target_n) so we can verify actual hhblock gaps & diversify blocks
            pool = sub.head(max(target_n * 3, 12)).copy()
            stratum_pools[(ag, tariff)] = (target_n, pool)
            pool_ids.update(pool["LCLid"].tolist())

    # Read ONLY needed block CSVs from hhblock_dataset
    needed_blocks = sorted(cand[cand["LCLid"].isin(pool_ids)]["file"].unique().tolist())
    hh_cols = [f"hh_{i}" for i in range(48)]
    hhblock_dir = os.path.join(LONDON_RAW_DIR, "hhblock_dataset", "hhblock_dataset")
    print(f"Reading {len(needed_blocks)} hhblock CSV files for {len(pool_ids)} top London candidates...")

    frames = []
    for blk in needed_blocks:
        df_b = pd.read_csv(os.path.join(hhblock_dir, f"{blk}.csv"))
        df_b = df_b[df_b["LCLid"].isin(pool_ids)]
        if len(df_b) > 0:
            df_b["day"] = pd.to_datetime(df_b["day"])
            df_b = df_b[(df_b["day"] >= s_ts) & (df_b["day"] <= e_ts)]
            frames.append(df_b)
    hh_all = pd.concat(frames, ignore_index=True)

    full_dates = pd.date_range(LONDON_START, LONDON_END, freq="D")
    total_steps = len(full_dates) * 48
    time_feats, _ = build_time_features(LONDON_START, LONDON_END)

    # Evaluate exact half-hourly series quality for each pool household
    series_cache = {}
    for lclid, grp in hh_all.groupby("LCLid"):
        grp = grp.drop_duplicates(subset=["day"]).set_index("day").reindex(full_dates)
        mat = grp[hh_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        raw_1d = mat.reshape(-1)
        cleaned, vmask, lgmask, st = impute_series(raw_1d)
        # Apply physical bounds: [0, MAX_LOAD_KWH_30M]
        n_neg = int((cleaned < 0).sum())
        n_cap = int((cleaned > MAX_LOAD_KWH_30M).sum())
        cleaned = np.clip(cleaned, 0.0, MAX_LOAD_KWH_30M)
        st["n_neg_clipped"] = n_neg
        st["n_upper_clipped"] = n_cap
        series_cache[lclid] = (cleaned, vmask, lgmask, st)

    # Select exact 45 cleanest households (lowest max_consecutive_gap, lowest missing_pct)
    final_meta_rows = []
    values_list, vmask_list, lgmask_list = [], [], []
    per_hh_stats = []

    for ag in LONDON_ACORN_GROUPS:
        for tariff in ["Std", "ToU"]:
            target_n, pool = stratum_pools[(ag, tariff)]
            scored = []
            for _, row in pool.iterrows():
                lid = row["LCLid"]
                if lid not in series_cache:
                    continue
                _, _, _, st = series_cache[lid]
                scored.append((st["max_consecutive_gap"], st["missing_pct"], lid, row))
            scored.sort(key=lambda x: (x[0], x[1], x[2]))
            chosen = scored[:target_n]
            assert len(chosen) == target_n, f"Not enough London households for {ag}/{tariff}: {len(chosen)}"
            for _, _, lid, row in chosen:
                cleaned, vmask, lgmask, st = series_cache[lid]
                values_list.append(cleaned[None, :])  # [1, T]
                vmask_list.append(vmask[None, :])
                lgmask_list.append(lgmask[None, :])
                row_d = {
                    "node_id": len(final_meta_rows),
                    "LCLid": lid,
                    "Acorn_grouped": row["Acorn_grouped"],
                    "Acorn": row["Acorn"],
                    "stdorToU": row["stdorToU"],
                    "block_file": row["file"],
                    "missing_pct": st["missing_pct"],
                    "max_gap_steps": st["max_consecutive_gap"],
                    "mean_kwh_30m": round(float(cleaned.mean()), 4),
                    "std_kwh_30m": round(float(cleaned.std()), 4),
                    "max_kwh_30m": round(float(cleaned.max()), 4),
                }
                final_meta_rows.append(row_d)
                per_hh_stats.append(st)

    values = np.stack(values_list, axis=0).astype(np.float32)       # [45, 1, 35088]
    valid_mask = np.stack(vmask_list, axis=0).astype(np.uint8)      # [45, 1, 35088]
    long_gap_mask = np.stack(lgmask_list, axis=0).astype(np.uint8)  # [45, 1, 35088]
    meta_df = pd.DataFrame(final_meta_rows)

    # Build P2P graph & 8-season splits
    adj, graph_diag = build_london_graph(meta_df, k=P2P_K_NEIGHBORS)
    splits = build_season_splits(LONDON_SEASONS, LONDON_START, total_steps)

    # Save artifacts
    np.savez_compressed(
        os.path.join(PROCESSED_DIR, "london_45hh_2012_2013.npz"),
        values=values,
        valid_mask=valid_mask,
        long_gap_mask=long_gap_mask,
        time_features=time_feats,
        channel_names=np.array(["energy"]),
        start_date=np.array(LONDON_START),
        end_date=np.array(LONDON_END),
    )
    meta_df.to_csv(os.path.join(PROCESSED_DIR, "london_metadata.csv"), index=False)
    np.savez_compressed(
        os.path.join(PROCESSED_DIR, "london_graph.npz"),
        adjacency=adj,
        acorn_codes=np.array([LONDON_ACORN_GROUPS.index(a) for a in meta_df["Acorn_grouped"]], dtype=np.int32),
        is_tou=np.array([1 if t == "ToU" else 0 for t in meta_df["stdorToU"]], dtype=np.int32),
    )

    # Print quick verification stats
    hourly_prof = values[:, 0, :].reshape(len(meta_df), -1, 48).mean(axis=(0, 1))
    summary = {
        "n_households": int(values.shape[0]),
        "n_channels": int(values.shape[1]),
        "channel_names": ["energy"],
        "total_steps": int(values.shape[2]),
        "n_days": int(n_days),
        "date_range": [LONDON_START, LONDON_END],
        "acorn_counts": meta_df["Acorn_grouped"].value_counts().to_dict(),
        "tariff_counts": meta_df["stdorToU"].value_counts().to_dict(),
        "avg_missing_pct": round(float(meta_df["missing_pct"].mean()), 4),
        "max_gap_across_cohort_steps": int(meta_df["max_gap_steps"].max()),
        "total_long_gap_points": int(long_gap_mask.sum()),
        "global_mean_kwh_30m": round(float(values.mean()), 4),
        "global_std_kwh_30m": round(float(values.std()), 4),
        "peak_halfhour_slot": int(np.argmax(hourly_prof)),
        "trough_halfhour_slot": int(np.argmin(hourly_prof)),
        "graph": graph_diag,
        "seasons": splits,
    }
    print(f"London saved: shape={values.shape}, avg_missing={summary['avg_missing_pct']}%, max_gap={summary['max_gap_across_cohort_steps']} steps")
    print(f"London peak slot={summary['peak_halfhour_slot']} (~{summary['peak_halfhour_slot']/2:.1f}h), trough slot={summary['trough_halfhour_slot']} (~{summary['trough_halfhour_slot']/2:.1f}h)")
    print(f"London P2P graph: {graph_diag}")
    return summary


# ---------------------------------------------------------------------------
# 5. Ausgrid Preprocessing (60 Households, 2011-06-01 .. 2013-05-31)
# ---------------------------------------------------------------------------

def assign_ausgrid_region(lat: float) -> str:
    if lat < -33.6:
        return "Sydney"
    elif lat < -33.1:
        return "CentralCoast"
    return "Newcastle_Hunter"


def preprocess_ausgrid() -> Dict:
    print("\n" + "=" * 70)
    print("STEP B: PREPROCESSING AUSGRID SOLAR HOME (60 HH, 2011-06 .. 2013-05)")
    print("=" * 70)

    pc = pd.read_csv(os.path.join(AUSGRID_RAW_DIR, "postcodes", "postcodes.csv"), comment="#")
    hh_cols = [
        f"{h}:{m:02d}"
        for h in range(24)
        for m in (30, 0)
        if not (h == 0 and m == 0)
    ]
    # Exact column order in Ausgrid CSV: 0:30, 1:00, 1:30, ..., 23:30, 0:00
    aus_time_cols = []
    for slot in range(1, 48):
        h, m = divmod(slot * 30, 60)
        aus_time_cols.append(f"{h}:{m:02d}")
    aus_time_cols.append("0:00")
    assert len(aus_time_cols) == 48

    s_ts, e_ts = pd.Timestamp(AUSGRID_START), pd.Timestamp(AUSGRID_END)
    full_dates = pd.date_range(AUSGRID_START, AUSGRID_END, freq="D")
    n_days = len(full_dates)
    total_steps = n_days * 48

    use_cols = ["Customer", "Generator Capacity", "Postcode", "Consumption Category", "date"] + aus_time_cols
    dfs = []
    for fn in ["Solar home 2010-2011.csv", "Solar home 2011-2012.csv", "Solar home 2012-2013.csv"]:
        fpath = os.path.join(AUSGRID_RAW_DIR, "data", fn)
        df = pd.read_csv(fpath, skiprows=1, usecols=use_cols)
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
        df = df[(df["date"] >= s_ts) & (df["date"] <= e_ts)]
        df = df[df["Consumption Category"].isin(["GC", "GG"])]
        dfs.append(df)
    aus = pd.concat(dfs, ignore_index=True)

    # Filter customers with 100% days for both GC and GG
    piv = aus.groupby(["Customer", "Consumption Category"])["date"].nunique().unstack(fill_value=0)
    full_custs = piv[(piv["GC"] == n_days) & (piv["GG"] == n_days)].index.tolist()
    meta_all = (
        aus[aus["Customer"].isin(full_custs)]
        .groupby("Customer")
        .agg(Postcode=("Postcode", "first"), capacity=("Generator Capacity", "first"))
        .reset_index()
        .merge(pc[["postcode", "lat", "lng"]], left_on="Postcode", right_on="postcode", how="left")
    )
    meta_all["region"] = meta_all["lat"].apply(assign_ausgrid_region)
    # Count households per postcode to favor dense realistic local neighborhoods
    pc_counts = meta_all["Postcode"].value_counts().to_dict()
    meta_all["pc_density"] = meta_all["Postcode"].map(pc_counts)

    # Stratified selection: 20 per region, spanning PV capacity quantiles while favoring dense postcodes
    chosen_custs = []
    for reg in AUSGRID_REGIONS:
        sub = meta_all[meta_all["region"] == reg].copy()
        # Sort by capacity so we pick evenly spaced indices across the full capacity spectrum
        # (preserving Non-IID PV capacity diversity from 1 kWp to 10 kWp)
        sub = sub.sort_values(by=["capacity", "pc_density", "Customer"], ascending=[True, False, True]).reset_index(drop=True)
        pick_idx = np.linspace(0, len(sub) - 1, AUSGRID_N_PER_REGION, dtype=int)
        # Ensure uniqueness
        pick_idx = sorted(set(pick_idx.tolist()))
        while len(pick_idx) < AUSGRID_N_PER_REGION:
            for j in range(len(sub)):
                if j not in pick_idx:
                    pick_idx.append(j)
                    if len(pick_idx) == AUSGRID_N_PER_REGION:
                        break
        chosen_custs.append(sub.iloc[pick_idx])

    chosen_df = pd.concat(chosen_custs, ignore_index=True)
    chosen_ids = chosen_df["Customer"].tolist()
    assert len(chosen_ids) == AUSGRID_N_PER_REGION * len(AUSGRID_REGIONS)

    aus_sub = aus[aus["Customer"].isin(chosen_ids)].copy()
    time_feats, dt_index = build_time_features(AUSGRID_START, AUSGRID_END)
    tod_slots = dt_index.hour * 2 + (dt_index.minute // 30)
    night_mask = (tod_slots >= 42) | (tod_slots <= 8)  # 21:00..04:00 guaranteed night in NSW

    values_list, vmask_list, lgmask_list = [], [], []
    final_meta_rows = []

    for node_idx, row in chosen_df.iterrows():
        cid = int(row["Customer"])
        cap_kwp = float(row["capacity"])
        pv_cap_30m = cap_kwp * 0.5 * PV_CAPACITY_TOL

        c_df = aus_sub[aus_sub["Customer"] == cid]
        ch_arrays = {}
        ch_vmasks = {}
        ch_lgmasks = {}
        ch_stats = {}

        for ch in ["GC", "GG"]:
            sub_ch = (
                c_df[c_df["Consumption Category"] == ch]
                .drop_duplicates(subset=["date"])
                .set_index("date")
                .reindex(full_dates)
            )
            # Columns 0:30..0:00 are interval-end for [00:00,00:30)..[23:30,24:00),
            # which aligns 1-to-1 with interval-start 00:00..23:30 (same as London hh_0..hh_47)!
            mat = sub_ch[aus_time_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            raw_1d = mat.reshape(-1)
            cleaned, vmask, lgmask, st = impute_series(raw_1d)

            if ch == "GC":
                cleaned = np.clip(cleaned, 0.0, MAX_LOAD_KWH_30M)
            else:
                # GG: clip negative noise, night dark-current noise, and physical PV ceiling
                cleaned = np.clip(cleaned, 0.0, pv_cap_30m)
                cleaned[night_mask] = 0.0

            ch_arrays[ch] = cleaned
            ch_vmasks[ch] = vmask
            ch_lgmasks[ch] = lgmask
            ch_stats[ch] = st

        # Channel 2: Net_Load = GC - GG (can be negative during solar export!)
        net_load = (ch_arrays["GC"] - ch_arrays["GG"]).astype(np.float32)
        net_vmask = np.minimum(ch_vmasks["GC"], ch_vmasks["GG"])
        net_lgmask = np.maximum(ch_lgmasks["GC"], ch_lgmasks["GG"])

        values_list.append(np.stack([ch_arrays["GC"], ch_arrays["GG"], net_load], axis=0))
        vmask_list.append(np.stack([ch_vmasks["GC"], ch_vmasks["GG"], net_vmask], axis=0))
        lgmask_list.append(np.stack([ch_lgmasks["GC"], ch_lgmasks["GG"], net_lgmask], axis=0))

        final_meta_rows.append(
            {
                "node_id": int(node_idx),
                "Customer": cid,
                "region": row["region"],
                "Postcode": int(row["Postcode"]),
                "lat": float(row["lat"]),
                "lng": float(row["lng"]),
                "Generator Capacity": cap_kwp,
                "missing_pct_GC": ch_stats["GC"]["missing_pct"],
                "missing_pct_GG": ch_stats["GG"]["missing_pct"],
                "max_gap_steps": max(ch_stats["GC"]["max_consecutive_gap"], ch_stats["GG"]["max_consecutive_gap"]),
                "mean_GC_kwh_30m": round(float(ch_arrays["GC"].mean()), 4),
                "mean_GG_kwh_30m": round(float(ch_arrays["GG"].mean()), 4),
                "mean_NetLoad_kwh_30m": round(float(net_load.mean()), 4),
            }
        )

    values = np.stack(values_list, axis=0).astype(np.float32)       # [60, 3, 35088]
    valid_mask = np.stack(vmask_list, axis=0).astype(np.uint8)      # [60, 3, 35088]
    long_gap_mask = np.stack(lgmask_list, axis=0).astype(np.uint8)  # [60, 3, 35088]
    meta_df = pd.DataFrame(final_meta_rows)

    adj, dist_km, graph_diag = build_ausgrid_graph(meta_df, k=P2P_K_NEIGHBORS)
    splits = build_season_splits(AUSGRID_SEASONS, AUSGRID_START, total_steps)

    np.savez_compressed(
        os.path.join(PROCESSED_DIR, "ausgrid_60hh_2011_2013.npz"),
        values=values,
        valid_mask=valid_mask,
        long_gap_mask=long_gap_mask,
        time_features=time_feats,
        channel_names=np.array(["GC", "GG", "Net_Load"]),
        start_date=np.array(AUSGRID_START),
        end_date=np.array(AUSGRID_END),
    )
    meta_df.to_csv(os.path.join(PROCESSED_DIR, "ausgrid_metadata.csv"), index=False)
    np.savez_compressed(
        os.path.join(PROCESSED_DIR, "ausgrid_graph.npz"),
        adjacency=adj,
        distance_km=dist_km,
        region_codes=np.array([AUSGRID_REGIONS.index(r) for r in meta_df["region"]], dtype=np.int32),
        pv_capacity=meta_df["Generator Capacity"].to_numpy(dtype=np.float32),
    )

    # Verify diurnal physics: GG must peak right around solar noon (~slot 24 = 12:00)
    gc_prof = values[:, 0, :].reshape(len(meta_df), -1, 48).mean(axis=(0, 1))
    gg_prof = values[:, 1, :].reshape(len(meta_df), -1, 48).mean(axis=(0, 1))

    summary = {
        "n_households": int(values.shape[0]),
        "n_channels": int(values.shape[1]),
        "channel_names": ["GC", "GG", "Net_Load"],
        "total_steps": int(values.shape[2]),
        "n_days": int(n_days),
        "date_range": [AUSGRID_START, AUSGRID_END],
        "region_counts": meta_df["region"].value_counts().to_dict(),
        "n_unique_postcodes": int(meta_df["Postcode"].nunique()),
        "pv_capacity_range_kwp": [float(meta_df["Generator Capacity"].min()), float(meta_df["Generator Capacity"].max())],
        "avg_missing_pct_GC": round(float(meta_df["missing_pct_GC"].mean()), 4),
        "avg_missing_pct_GG": round(float(meta_df["missing_pct_GG"].mean()), 4),
        "max_gap_across_cohort_steps": int(meta_df["max_gap_steps"].max()),
        "total_long_gap_points": int(long_gap_mask.sum()),
        "global_mean_GC_kwh_30m": round(float(values[:, 0, :].mean()), 4),
        "global_mean_GG_kwh_30m": round(float(values[:, 1, :].mean()), 4),
        "global_mean_NetLoad_kwh_30m": round(float(values[:, 2, :].mean()), 4),
        "GC_peak_halfhour_slot": int(np.argmax(gc_prof)),
        "GG_solar_noon_slot": int(np.argmax(gg_prof)),
        "graph": graph_diag,
        "seasons": splits,
    }
    print(f"Ausgrid saved: shape={values.shape}, avg_missing_GC={summary['avg_missing_pct_GC']}%, max_gap={summary['max_gap_across_cohort_steps']} steps")
    print(f"Ausgrid GC peak slot={summary['GC_peak_halfhour_slot']} (~{summary['GC_peak_halfhour_slot']/2:.1f}h), GG solar noon slot={summary['GG_solar_noon_slot']} (~{summary['GG_solar_noon_slot']/2:.1f}h)")
    print(f"Ausgrid P2P graph: {graph_diag}")
    return summary


# ---------------------------------------------------------------------------
# 6. Verification & Kaggle Bundle Packaging
# ---------------------------------------------------------------------------

def verify_zero_leakage(splits: List[Dict], label: str) -> None:
    """Assert strict chronological ordering and zero overlap between Train, Val, and Test."""
    prev_end = -1
    for sp in splits:
        assert sp["season_start"] >= prev_end, f"[{label}] Season overlap at {sp['name']}"
        assert sp["train_start"] < sp["train_end"] <= sp["val_start"] < sp["val_end"] <= sp["test_start"] < sp["test_end"]
        # Verify last train target end <= val_start and last val target end <= test_start
        last_train_target_end = sp["train_start"] + (sp["n_train_windows"] - 1) * TRAIN_STRIDE + LOOKBACK_L + HORIZON_H
        assert last_train_target_end <= sp["train_end"] <= sp["val_start"], f"[{label}] Train->Val leakage in {sp['name']}"
        last_val_target_end = sp["val_start"] + (sp["n_val_windows"] - 1) * EVAL_STRIDE + LOOKBACK_L + HORIZON_H
        assert last_val_target_end <= sp["val_end"] <= sp["test_start"], f"[{label}] Val->Test leakage in {sp['name']}"
        prev_end = sp["season_end"]
    print(f"[VERIFIED] {label}: 8 seasons strictly chronological with ZERO Train/Val/Test timestamp overlap.")


def package_kaggle_bundle() -> Tuple[str, float]:
    bundle_path = os.path.join(PROCESSED_DIR, "iciit2027_kaggle_bundle.zip")
    files_to_pack = [
        "london_45hh_2012_2013.npz",
        "ausgrid_60hh_2011_2013.npz",
        "london_metadata.csv",
        "ausgrid_metadata.csv",
        "london_graph.npz",
        "ausgrid_graph.npz",
        "season_splits.json",
        "eda_summary.json",
    ]
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in files_to_pack:
            zf.write(os.path.join(PROCESSED_DIR, fn), arcname=fn)
        # Also include src/config.py and src/dataset.py so Kaggle notebooks can import them directly!
        zf.write(os.path.join(os.path.dirname(__file__), "config.py"), arcname="src/config.py")
        zf.write(os.path.join(os.path.dirname(__file__), "dataset.py"), arcname="src/dataset.py")
        zf.write(os.path.join(os.path.dirname(__file__), "__init__.py"), arcname="src/__init__.py")
    size_mb = os.path.getsize(bundle_path) / (1024 * 1024)
    print(f"\nKaggle bundle created: {bundle_path} ({size_mb:.2f} MB)")
    return bundle_path, round(size_mb, 2)


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    london_summary = preprocess_london()
    ausgrid_summary = preprocess_ausgrid()

    verify_zero_leakage(london_summary["seasons"], "London")
    verify_zero_leakage(ausgrid_summary["seasons"], "Ausgrid")

    season_splits = {
        "protocol": {
            "lookback_L": LOOKBACK_L,
            "horizon_H": HORIZON_H,
            "train_stride": TRAIN_STRIDE,
            "eval_stride": EVAL_STRIDE,
            "val_days": VAL_DAYS,
            "test_days": TEST_DAYS,
            "disjoint_segments": True,
        },
        "london": london_summary["seasons"],
        "ausgrid": ausgrid_summary["seasons"],
    }
    with open(os.path.join(PROCESSED_DIR, "season_splits.json"), "w", encoding="utf-8") as f:
        json.dump(season_splits, f, indent=2)

    eda_summary = {
        "london": london_summary,
        "ausgrid": ausgrid_summary,
    }
    with open(os.path.join(PROCESSED_DIR, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    bundle_path, bundle_mb = package_kaggle_bundle()
    eda_summary["kaggle_bundle_mb"] = bundle_mb
    with open(os.path.join(PROCESSED_DIR, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    print("\n=== ALL MỐC 1 PREPROCESSING & VERIFICATION PASSED ===")


if __name__ == "__main__":
    main()
