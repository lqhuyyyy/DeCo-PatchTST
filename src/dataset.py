"""
Lightweight, Kaggle-ready Sliding Window Dataset Loader for ICIIT2027.
Works both with pure NumPy (for LightGBM / Seasonal Naive / local checks)
and with PyTorch (for DLinear / LSTM / PatchTST / Fisher-Guided DeCo-PatchTST on Kaggle GPU).
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


class ICIIT2027DatasetBundle:
    """Loads one preprocessed dataset ('london' or 'ausgrid') from processed_data/ or Kaggle input dir."""

    def __init__(self, data_dir: str, dataset_name: str = "london"):
        assert dataset_name in ("london", "ausgrid"), f"Unknown dataset: {dataset_name}"
        self.data_dir = data_dir
        self.dataset_name = dataset_name

        npz_name = (
            "london_45hh_2012_2013.npz"
            if dataset_name == "london"
            else "ausgrid_60hh_2011_2013.npz"
        )
        graph_name = f"{dataset_name}_graph.npz"

        raw = np.load(os.path.join(data_dir, npz_name), allow_pickle=False)
        self.values: np.ndarray = raw["values"]                 # [N, C, T] float32
        self.valid_mask: np.ndarray = raw["valid_mask"]         # [N, C, T] uint8
        self.long_gap_mask: np.ndarray = raw["long_gap_mask"]   # [N, C, T] uint8
        self.time_features: np.ndarray = raw["time_features"]   # [6, T] float32
        self.channel_names: List[str] = raw["channel_names"].tolist()

        g = np.load(os.path.join(data_dir, graph_name), allow_pickle=False)
        self.adjacency: np.ndarray = g["adjacency"]             # [N, N] float32

        with open(os.path.join(data_dir, "season_splits.json"), "r", encoding="utf-8") as f:
            sp_all = json.load(f)
        self.protocol: Dict = sp_all["protocol"]
        self.seasons: List[Dict] = sp_all[dataset_name]

        self.L: int = int(self.protocol["lookback_L"])
        self.H: int = int(self.protocol["horizon_H"])
        self.n_nodes: int = int(self.values.shape[0])
        self.n_channels: int = int(self.values.shape[1])
        self.total_steps: int = int(self.values.shape[2])

    def get_window_starts(
        self,
        node_id: int,
        season_idx: int,
        split: str = "train",
        channel_idx: Optional[int] = None,
        stride: Optional[int] = None,
    ) -> np.ndarray:
        """
        Return valid window start indices for (node_id, season_idx, split).
        split in {'train', 'val', 'test', 'reentry'}.
        Automatically skips any window overlapping a long missing gap (> 48 steps).
        """
        sp = self.seasons[season_idx]
        if split == "train":
            seg_start, seg_end = sp["train_start"], sp["train_end"]
            st = stride if stride is not None else int(self.protocol["train_stride"])
        elif split == "val":
            seg_start, seg_end = sp["val_start"], sp["val_end"]
            st = stride if stride is not None else int(self.protocol["eval_stride"])
        elif split == "test":
            seg_start, seg_end = sp["test_start"], sp["test_end"]
            st = stride if stride is not None else int(self.protocol["eval_stride"])
        elif split == "reentry":
            seg_start, seg_end = sp["reentry_start"], sp["reentry_end"]
            st = stride if stride is not None else int(self.protocol["eval_stride"])
        else:
            raise ValueError(f"Invalid split: {split}")

        win_len = self.L + self.H
        candidates = np.arange(seg_start, seg_end - win_len + 1, st, dtype=np.int64)
        if channel_idx is None:
            lg = self.long_gap_mask[node_id].max(axis=0)
        else:
            lg = self.long_gap_mask[node_id, channel_idx]

        valid_starts = [t for t in candidates if lg[t : t + win_len].sum() == 0]
        return np.array(valid_starts, dtype=np.int64)

    def get_node_windows(
        self,
        node_id: int,
        season_idx: int,
        split: str = "train",
        channel_idx: int = 0,
        use_doy: bool = False,
        stride: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Slice (X, Y, X_time, Y_time) for a single household & channel:
          X      : [M, L]
          Y      : [M, H]
          X_time : [M, F, L]  (F=5 by default: sin/cos tod, sin/cos dow, is_weekend)
          Y_time : [M, F, H]
        """
        starts = self.get_window_starts(node_id, season_idx, split, channel_idx, stride)
        tf = self.time_features if use_doy else self.time_features[:5]
        series = self.values[node_id, channel_idx]
        L, H = self.L, self.H

        if len(starts) == 0:
            return (
                np.empty((0, L), dtype=np.float32),
                np.empty((0, H), dtype=np.float32),
                np.empty((0, tf.shape[0], L), dtype=np.float32),
                np.empty((0, tf.shape[0], H), dtype=np.float32),
            )

        X = np.stack([series[t : t + L] for t in starts], axis=0)
        Y = np.stack([series[t + L : t + L + H] for t in starts], axis=0)
        X_t = np.stack([tf[:, t : t + L] for t in starts], axis=0)
        Y_t = np.stack([tf[:, t + L : t + L + H] for t in starts], axis=0)
        return X, Y, X_t, Y_t

    def fit_node_scaler_s0(self, node_id: int, channel_idx: int = 0) -> Tuple[float, float]:
        """Leakage-free per-household StandardScaler fitted ONLY on Season 0 Train segment."""
        sp0 = self.seasons[0]
        seg = self.values[node_id, channel_idx, sp0["train_start"] : sp0["train_end"]]
        mean = float(seg.mean())
        std = float(seg.std())
        if std < 1e-6:
            std = 1.0
        return mean, std


def make_torch_dataset(
    bundle: ICIIT2027DatasetBundle,
    node_id: int,
    season_idx: int,
    split: str = "train",
    channel_idx: int = 0,
    scaler: Optional[Tuple[float, float]] = None,
    use_doy: bool = False,
):
    """Build a PyTorch TensorDataset on Kaggle GPU without requiring torch locally."""
    import torch
    from torch.utils.data import TensorDataset

    X, Y, X_t, Y_t = bundle.get_node_windows(
        node_id=node_id,
        season_idx=season_idx,
        split=split,
        channel_idx=channel_idx,
        use_doy=use_doy,
    )
    if scaler is not None:
        mu, sigma = scaler
        X = (X - mu) / sigma
        Y = (Y - mu) / sigma
    return TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(Y),
        torch.from_numpy(X_t),
        torch.from_numpy(Y_t),
    )
