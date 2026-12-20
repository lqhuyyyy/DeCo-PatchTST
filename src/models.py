"""
Time-Series Forecasting Models for ICIIT2027 (Week-Ahead L=336 -> H=336):
  1. RevIN (Reversible Instance Normalization)
  2. DLinear (+ RevIN)
  3. DirectLSTM (2-layer LSTM, hidden=64, + RevIN)
  4. PatchTSTOriginal (Nie et al. ICLR 2023: BatchNorm + Flatten-Linear Head ~974K params)
  5. iTransformer (Liu et al. ICLR 2024: Inverted Variate-Wise Attention ~352K params)
  6. TSMixer (Chen et al. TMLR 2023: All-MLP Time & Feature Mixing ~375K params)
  7. DeCoPatchTST (Proposed Lightweight Decoupled Factorized PatchTST ~77.3K params:
       - Shared Backbone (~70.8K params): PatchEmb + 2-layer Pre-LayerNorm Transformer Encoder
       - Local Private Module (~6.5K params): RevIN + Factorized Patch-to-Patch Head [21x16] + TimeFusion
       - Optional non_negative=True (ReLU) for zero-inflated physical solar PV channels)
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Reversible Instance Normalization (RevIN)
# ---------------------------------------------------------------------------

class RevIN(nn.Module):
    """Per-instance reversible normalization (Kim et al., ICLR 2022) for 1D [B, L] series."""

    def __init__(self, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, 1))
            self.beta = nn.Parameter(torch.zeros(1, 1))

    def normalize(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, L]
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        x_norm = (x - mean) / std
        if self.affine:
            x_norm = x_norm * self.gamma + self.beta
        return x_norm, mean, std

    def denormalize(self, y_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        y = y_norm
        if self.affine:
            y = (y - self.beta) / (self.gamma + self.eps)
        return y * std + mean


# ---------------------------------------------------------------------------
# 2. DLinear Baseline (+ RevIN)
# ---------------------------------------------------------------------------

class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int = 49):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L] -> pad ends symmetrically
        pad = (self.kernel_size - 1) // 2
        front = x[:, :1].repeat(1, pad)
        end = x[:, -1:].repeat(1, pad)
        x_pad = torch.cat([front, x, end], dim=1).unsqueeze(1)  # [B, 1, L+2*pad]
        return self.avg(x_pad).squeeze(1)


class DLinear(nn.Module):
    """Decomposition-Linear model (Zeng et al., AAAI 2023) with RevIN for L=336 -> H=336."""

    def __init__(self, seq_len: int = 336, pred_len: int = 336, kernel_size: int = 49):
        super().__init__()
        self.revin = RevIN(affine=True)
        self.moving_avg = MovingAvg(kernel_size=kernel_size)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(
        self,
        x: torch.Tensor,
        x_time: Optional[torch.Tensor] = None,
        y_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_n, mean, std = self.revin.normalize(x)
        trend = self.moving_avg(x_n)
        seasonal = x_n - trend
        out = self.linear_seasonal(seasonal) + self.linear_trend(trend)
        return self.revin.denormalize(out, mean, std)


# ---------------------------------------------------------------------------
# 3. Direct 2-Layer LSTM Baseline (+ RevIN)
# ---------------------------------------------------------------------------

class DirectLSTM(nn.Module):
    """2-layer LSTM (hidden=64) with direct multi-horizon projection head for L=336 -> H=336."""

    def __init__(
        self,
        seq_len: int = 336,
        pred_len: int = 336,
        time_feat_dim: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.revin = RevIN(affine=True)
        self.use_time = time_feat_dim > 0
        self.lstm = nn.LSTM(
            input_size=1 + time_feat_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_len),
        )

    def forward(
        self,
        x: torch.Tensor,
        x_time: Optional[torch.Tensor] = None,
        y_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_n, mean, std = self.revin.normalize(x)
        inp = x_n.unsqueeze(-1)  # [B, L, 1]
        if self.use_time and x_time is not None:
            inp = torch.cat([inp, x_time.transpose(1, 2)], dim=-1)  # [B, L, 1+F]
        out_seq, _ = self.lstm(inp)
        y_n = self.head(out_seq[:, -1, :])  # [B, H]
        return self.revin.denormalize(y_n, mean, std)


# ---------------------------------------------------------------------------
# 4. PatchTST Original Baseline (BatchNorm + Heavy Flatten-Linear Head)
# ---------------------------------------------------------------------------

class _PatchTSTOrigLayer(nn.Module):
    """Original PatchTST encoder layer using BatchNorm1d along feature dim (Nie et al., 2023)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.bn2 = nn.BatchNorm1d(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(z, z, z, need_weights=False)
        z = z + self.drop(attn_out)
        z = self.bn1(z.transpose(1, 2)).transpose(1, 2)
        z = z + self.ffn(z)
        z = self.bn2(z.transpose(1, 2)).transpose(1, 2)
        return z


class PatchTSTOriginal(nn.Module):
    """
    Standard PatchTST (ICLR 2023) for L=336 -> H=336:
      - P=16, S=8 -> N=42 patches
      - BatchNorm1d Transformer Encoder
      - Heavy Flatten-Linear Head (42*64 -> 336: ~903K params alone!)
    """

    def __init__(
        self,
        seq_len: int = 336,
        pred_len: int = 336,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 2  # 42 for L=336, P=16, S=8

        self.revin = RevIN(affine=True)
        self.patch_emb = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [_PatchTSTOrigLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)]
        )
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(self.n_patches * d_model, pred_len),
        )

    def forward(
        self,
        x: torch.Tensor,
        x_time: Optional[torch.Tensor] = None,
        y_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_n, mean, std = self.revin.normalize(x)
        # Replication padding at right end by stride S
        x_pad = F.pad(x_n.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        patches = x_pad.unfold(dimension=1, size=self.patch_len, step=self.stride)  # [B, N, P]
        z = self.emb_drop(self.patch_emb(patches) + self.pos_emb)
        for layer in self.layers:
            z = layer(z)
        y_n = self.head(z)
        return self.revin.denormalize(y_n, mean, std)


# ---------------------------------------------------------------------------
# 5. iTransformer Baseline (Liu et al., ICLR 2024)
# ---------------------------------------------------------------------------

class iTransformer(nn.Module):
    """
    Inverted Transformer (ICLR 2024) for L=336 -> H=336:
      - Treats target load + cyclical calendar covariates as (1 + F) variate tokens of length L
      - Embeds each full series token into d_model, applies Pre-LN variate-wise attention
      - Projects target variate token back to H=336 with RevIN
    """

    def __init__(
        self,
        seq_len: int = 336,
        pred_len: int = 336,
        time_feat_dim: int = 5,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.time_feat_dim = time_feat_dim
        self.revin = RevIN(affine=True)
        self.variate_emb = nn.Linear(seq_len, d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.projector = nn.Linear(d_model, pred_len)

    def forward(
        self,
        x: torch.Tensor,
        x_time: Optional[torch.Tensor] = None,
        y_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_n, mean, std = self.revin.normalize(x)  # [B, L]
        if self.time_feat_dim > 0 and x_time is not None:
            tokens = torch.cat([x_n.unsqueeze(1), x_time], dim=1)  # [B, 1+F, L]
        else:
            tokens = x_n.unsqueeze(1)  # [B, 1, L]
        h = self.emb_drop(self.variate_emb(tokens))  # [B, 1+F, d_model]
        h = self.final_norm(self.encoder(h))
        y_n = self.projector(h[:, 0, :])  # Target variate token -> [B, H]
        return self.revin.denormalize(y_n, mean, std)


# ---------------------------------------------------------------------------
# 6. TSMixer Baseline (Chen et al., TMLR 2023)
# ---------------------------------------------------------------------------

class _TSMixerBlock(nn.Module):
    """Residual Time-Mixing + Feature-Mixing MLP block (Chen et al., TMLR 2023)."""

    def __init__(
        self,
        seq_len: int = 336,
        n_channels: int = 6,
        time_hidden: int = 128,
        feat_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm_time = nn.LayerNorm(n_channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(seq_len, time_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(time_hidden, seq_len),
            nn.Dropout(dropout),
        )
        self.norm_feat = nn.LayerNorm(n_channels)
        self.feat_mlp = nn.Sequential(
            nn.Linear(n_channels, feat_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_hidden, n_channels),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, L, C]
        u = self.norm_time(h).transpose(1, 2)  # [B, C, L]
        h = h + self.time_mlp(u).transpose(1, 2)
        h = h + self.feat_mlp(self.norm_feat(h))
        return h


class TSMixer(nn.Module):
    """All-MLP Time & Feature Mixing baseline (TMLR 2023) with RevIN for L=336 -> H=336."""

    def __init__(
        self,
        seq_len: int = 336,
        pred_len: int = 336,
        time_feat_dim: int = 5,
        n_blocks: int = 3,
        time_hidden: int = 128,
        feat_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.time_feat_dim = time_feat_dim
        n_channels = 1 + time_feat_dim
        self.revin = RevIN(affine=True)
        self.blocks = nn.ModuleList(
            [_TSMixerBlock(seq_len, n_channels, time_hidden, feat_hidden, dropout) for _ in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(n_channels)
        self.chan_proj = nn.Linear(n_channels, 1)
        self.temp_proj = nn.Linear(seq_len, pred_len)

    def forward(
        self,
        x: torch.Tensor,
        x_time: Optional[torch.Tensor] = None,
        y_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_n, mean, std = self.revin.normalize(x)
        if self.time_feat_dim > 0 and x_time is not None:
            h = torch.cat([x_n.unsqueeze(-1), x_time.transpose(1, 2)], dim=-1)  # [B, L, 1+F]
        else:
            h = x_n.unsqueeze(-1)  # [B, L, 1]
        for blk in self.blocks:
            h = blk(h)
        h_t = self.chan_proj(self.final_norm(h)).squeeze(-1)  # [B, L]
        y_n = self.temp_proj(h_t)  # [B, H]
        return self.revin.denormalize(y_n, mean, std)


# ---------------------------------------------------------------------------
# 7. PROPOSED MODEL: DeCoPatchTST (Decoupled Factorized PatchTST-Lite)
# ---------------------------------------------------------------------------

class SharedPatchBackbone(nn.Module):
    """
    Shared Temporal Backbone (theta_i) transmitted over P2P Gossip (~70.7K params):
      - Purely univariate channel-independent (100% compatible across London & Ausgrid!)
      - Pre-Norm LayerNorm Transformer Encoder (eliminates BatchNorm Non-IID drift!)
    """

    def __init__(
        self,
        seq_len: int = 336,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 2  # 42

        self.patch_emb = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LayerNorm: stable under P2P Non-IID Gossip
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x_norm.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        patches = x_pad.unfold(dimension=1, size=self.patch_len, step=self.stride)  # [B, 42, 16]
        z = self.emb_drop(self.patch_emb(patches) + self.pos_emb)
        z = self.final_norm(self.encoder(z))  # [B, 42, 64]
        return z


class FactorizedPatchHead(nn.Module):
    """
    Local Personalized Factorized Patch-to-Patch Head (~6.5K params, kept private at each meter):
      - Projects 42 past patches -> 21 future non-overlapping 8h patches (21 * 16 = 336)
      - Optionally fuses known future cyclical time features (sin/cos tod, dow, is_weekend)
      - Decodes each future patch token via a compact MLP (64 -> 64 -> 16)
    """

    def __init__(
        self,
        n_in_patches: int = 42,
        pred_len: int = 336,
        out_patch_len: int = 16,
        d_model: int = 64,
        time_feat_dim: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert pred_len % out_patch_len == 0, "pred_len must be divisible by out_patch_len"
        self.n_out_patches = pred_len // out_patch_len  # 21
        self.out_patch_len = out_patch_len              # 16
        self.time_feat_dim = time_feat_dim

        # Factorized temporal projection: [42 -> 21]
        self.time_proj = nn.Linear(n_in_patches, self.n_out_patches)

        # Optional known-future cyclical calendar fusion (kept local -> Backbone stays univariate!)
        if time_feat_dim > 0:
            self.future_time_emb = nn.Linear(time_feat_dim, d_model)
        else:
            self.future_time_emb = None

        # Intra-patch nonlinear decoder: [64 -> 64 -> 16]
        self.patch_decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, out_patch_len),
        )

    def forward(self, z: torch.Tensor, y_time: Optional[torch.Tensor] = None) -> torch.Tensor:
        # z: [B, 42, 64] -> U: [B, 21, 64]
        u = self.time_proj(z.transpose(1, 2)).transpose(1, 2)
        if self.future_time_emb is not None and y_time is not None:
            # y_time: [B, F, 336] -> mean over each 16-step future patch -> [B, 21, F]
            B, F_dim, H = y_time.shape
            yt_patch = y_time.reshape(B, F_dim, self.n_out_patches, self.out_patch_len).mean(dim=-1)
            u = u + self.future_time_emb(yt_patch.transpose(1, 2))
        y_patches = self.patch_decoder(u)  # [B, 21, 16]
        return y_patches.reshape(z.size(0), -1)  # [B, 336]


class DeCoPatchTST(nn.Module):
    """
    Decoupled Factorized PatchTST-Lite for Decentralized Federated Continual Learning:
      - `self.backbone` (theta): shared across P2P neighbors (~70.7K params)
      - `self.revin` + `self.head` (phi): strictly local/personalized (~6.5K params)
    """

    def __init__(
        self,
        seq_len: int = 336,
        pred_len: int = 336,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 128,
        time_feat_dim: int = 5,
        dropout: float = 0.1,
        non_negative: bool = False,
    ):
        super().__init__()
        self.non_negative = non_negative
        self.revin = RevIN(affine=True)
        self.backbone = SharedPatchBackbone(
            seq_len=seq_len,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.head = FactorizedPatchHead(
            n_in_patches=self.backbone.n_patches,
            pred_len=pred_len,
            out_patch_len=patch_len,
            d_model=d_model,
            time_feat_dim=time_feat_dim,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        x_time: Optional[torch.Tensor] = None,
        y_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_n, mean, std = self.revin.normalize(x)
        z = self.backbone(x_n)
        y_n = self.head(z, y_time=y_time)
        y = self.revin.denormalize(y_n, mean, std)
        if self.non_negative:
            y = F.relu(y)
        return y

    def shared_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return ONLY Shared Backbone weights (theta) for P2P Gossip."""
        return {k: v.detach().clone() for k, v in self.backbone.state_dict().items()}

    def local_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return ONLY Local Private Module weights (phi = RevIN + Factorized Head)."""
        out = {f"revin.{k}": v.detach().clone() for k, v in self.revin.state_dict().items()}
        out.update({f"head.{k}": v.detach().clone() for k, v in self.head.state_dict().items()})
        return out

    def load_shared_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.backbone.load_state_dict(state)

    def count_params(self) -> Dict[str, int]:
        shared = sum(p.numel() for p in self.backbone.parameters())
        local = sum(p.numel() for p in self.revin.parameters()) + sum(p.numel() for p in self.head.parameters())
        return {"shared": shared, "local": local, "total": shared + local}
