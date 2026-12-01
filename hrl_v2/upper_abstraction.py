"""Online IM-CNN + EMA-VQ Dynamic Prototype Abstraction with Bisimulation Split/Merge.

Replaces offline probe collection + frozen K=32 medoids with an end-to-end online
abstraction tightly coupled to the multi-channel tactical Influence Map CNN:
  1. IM-CNN encodes [C, 64, 64] tactical influence grids into:
       - L2-normalized latent z_t in S^{D-1} (scale-invariant across all scenarios)
       - spatial feature map F_t in R^{32 x 8 x 8} for per-cluster grid_sample fusion
  2. DynamicPrototypeCodebook maintains K_t in [K_min, K_max] active prototypes on S^{D-1}
     updated via EMA (no offline data needed; warm-initialized from first online rollout).
  3. Online losses:
       - VQ commitment loss + Straight-Through Estimator (STE)
       - Online reward & next-value prediction from (z_q, upper_action_summary)
       - Pairwise value-reward bisimulation metric loss aligning ||z_i - z_j||_2
  4. Periodic Split / Merge / Prune driven by per-prototype TD-error variance,
     macro-return variance, latent spread, and bisimulation equivalence.
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import HRLv2Config
from .influence_map import DifferentiableATIF, ENTITY_FEAT_DIM, LOCAL_IM_FEAT_DIM


@dataclass
class AbstractionOutput:
    z_cont: torch.Tensor                        # [B, D] continuous unit-norm latent
    z_quant: torch.Tensor                       # [B, D] STE quantized prototype embedding
    proto_id: torch.Tensor                      # [B] int64 slot index in [0, max_prototypes)
    spatial_feat: torch.Tensor                  # [B, 32, 8, 8] intermediate IM-CNN feature map
    commit_loss: torch.Tensor                   # scalar tensor
    dist_min: torch.Tensor                      # [B] distance to assigned prototype
    local_fields_5ch: Optional[torch.Tensor] = None  # [B, 5, H, W] for per-unit local IM sampling
    engage_8x8: Optional[torch.Tensor] = None        # [B, 1, 8, 8] explicit Engagement Zone prior
    entity_summary: Optional[torch.Tensor] = None    # [B, D] raw unit-set global summary


class PopArtNormalizer(nn.Module):
    """Running mean/std return normalizer (PopArt-style) for multi-scale SC2BA critics."""

    def __init__(self, beta: float = 1e-3, eps: float = 1e-4):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("sq_mean", torch.ones(1, dtype=torch.float32))
        self.register_buffer("debias", torch.zeros(1, dtype=torch.float32))

    def _stats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        d = self.debias.clamp_min(self.eps)
        mu = self.mean / d
        sq = self.sq_mean / d
        std = torch.sqrt((sq - mu * mu).clamp_min(1e-2))
        return mu, std

    @torch.no_grad()
    def update(self, targets: torch.Tensor) -> None:
        flat = targets.detach().float().reshape(-1)
        if flat.numel() == 0:
            return
        b_mean = flat.mean()
        b_sq = (flat * flat).mean()
        if float(self.debias.item()) < 1e-6:
            self.mean.fill_(float(b_mean.item()) * self.beta)
            self.sq_mean.fill_(float(b_sq.item()) * self.beta)
            self.debias.fill_(self.beta)
        else:
            self.mean.mul_(1.0 - self.beta).add_(b_mean, alpha=self.beta)
            self.sq_mean.mul_(1.0 - self.beta).add_(b_sq, alpha=self.beta)
            self.debias.mul_(1.0 - self.beta).add_(self.beta)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if float(self.debias.item()) < 1e-6:
            return x
        mu, std = self._stats()
        return (x - mu) / std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if float(self.debias.item()) < 1e-6:
            return x
        mu, std = self._stats()
        return x * std + mu


class RawEntitySetEncoder(nn.Module):
    """Permutation-invariant raw-unit set encoder (ally + enemy continuous attributes)."""

    def __init__(self, proto_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(ENTITY_FEAT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, proto_dim),
        )

    def forward(self, entity_feats: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        # entity_feats: [B, U, 11], entity_mask: [B, U]
        h = self.in_proj(entity_feats)
        key_pad = entity_mask <= 0.5
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            safe_pad = key_pad.clone()
            safe_pad[all_pad, 0] = False
        else:
            safe_pad = key_pad
        attn_out, _ = self.attn(h, h, h, key_padding_mask=safe_pad, need_weights=False)
        h = self.norm(h + attn_out) * entity_mask.unsqueeze(-1).float()
        # Separate ally (+1) & enemy (-1) mean pooling for directional precision
        side = entity_feats[..., 2]
        ally_m = (entity_mask > 0.5) & (side > 0)
        enemy_m = (entity_mask > 0.5) & (side < 0)
        ally_pool = (h * ally_m.unsqueeze(-1).float()).sum(dim=1) / ally_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        enemy_pool = (h * enemy_m.unsqueeze(-1).float()).sum(dim=1) / enemy_m.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.out_proj(torch.cat([ally_pool, enemy_pool], dim=-1))


class IMSpatialCrossAttention(nn.Module):
    """Cluster-Query -> IM Spatial Grid Token Cross-Attention with Engagement-Zone log-bias."""

    def __init__(self, cluster_stat_dim: int, spatial_dim: int = 32, num_heads: int = 4, use_engage_bias: bool = True):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.num_heads = num_heads
        self.head_dim = spatial_dim // num_heads
        self.use_engage_bias = bool(use_engage_bias)

        self.q_proj = nn.Sequential(
            nn.Linear(cluster_stat_dim, spatial_dim),
            nn.LayerNorm(spatial_dim),
            nn.SiLU(),
            nn.Linear(spatial_dim, spatial_dim),
        )
        self.k_proj = nn.Linear(spatial_dim + 2, spatial_dim)
        self.v_proj = nn.Linear(spatial_dim + 2, spatial_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim),
            nn.LayerNorm(spatial_dim),
        )
        self.engage_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # Fixed 2D normalized coordinates for 8x8 spatial tokens
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 8), torch.linspace(-1.0, 1.0, 8), indexing="ij"
        )
        grid_xy = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # [64, 2]
        self.register_buffer("token_xy", grid_xy)

    def forward(
        self,
        spatial_feat: torch.Tensor,         # [B, 32, 8, 8]
        cluster_feats: torch.Tensor,        # [B, M, D_c]
        cluster_mask: torch.Tensor,         # [B, M]
        engage_8x8: Optional[torch.Tensor] = None,  # [B, 1, 8, 8]
    ) -> torch.Tensor:
        bsz, c_dim, h, w = spatial_feat.shape
        n_tok = h * w
        m_len = cluster_feats.shape[1]

        tokens = spatial_feat.flatten(2).transpose(1, 2)  # [B, 64, 32]
        pos = self.token_xy.unsqueeze(0).expand(bsz, -1, -1)  # [B, 64, 2]
        tok_pos = torch.cat([tokens, pos], dim=-1)  # [B, 64, 34]

        q = self.q_proj(cluster_feats).view(bsz, m_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tok_pos).view(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tok_pos).view(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, H, M, 64]
        if self.use_engage_bias and engage_8x8 is not None:
            e_flat = engage_8x8.flatten(2)  # [B, 1, 64]
            e_bias = torch.log(e_flat.clamp_min(0.0) + 1e-2) * self.engage_scale.clamp(-2.0, 3.0)
            scores = scores + e_bias.unsqueeze(2)  # broadcast over heads & clusters

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, m_len, c_dim)
        out = self.out_proj(out)
        return out * cluster_mask.unsqueeze(-1).float()


class TacticalIMBackbone(nn.Module):
    """Lightweight 4-layer 2D CNN tailored for [C, 64, 64] tactical influence maps."""

    SPATIAL_DIM = 32

    def __init__(self, in_channels: int, proto_dim: int, im_size: int = 64):
        super().__init__()
        if im_size % 16 != 0:
            raise ValueError(f"im_size must be divisible by 16, got {im_size}.")
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 24, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, self.SPATIAL_DIM, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, self.SPATIAL_DIM),
            nn.SiLU(),
        )
        # 64 -> 32 -> 16 -> 8 (spatial_feat: [B, 32, 8, 8])
        self.down4 = nn.Sequential(
            nn.Conv2d(self.SPATIAL_DIM, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        flat_dim = 32 * (im_size // 16) * (im_size // 16)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, proto_dim),
        )

    def forward(self, im_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        spatial = self.stem(im_grid)
        deep = self.down4(spatial)
        z = F.normalize(self.proj(deep), p=2, dim=-1, eps=1e-6)
        return z, spatial


class DynamicPrototypeCodebook(nn.Module):
    """Online EMA-VQ prototype pool with TD-error / bisimulation Split, Merge & Prune."""

    def __init__(self, cfg: HRLv2Config):
        super().__init__()
        self.cfg = cfg
        m = cfg.max_prototypes
        d = cfg.proto_dim

        # Initialize random unit vectors for the first init_prototypes slots
        init_vecs = F.normalize(torch.randn(m, d), p=2, dim=-1)
        active = torch.zeros(m, dtype=torch.bool)
        active[: cfg.init_prototypes] = True

        self.register_buffer("prototypes", init_vecs)
        self.register_buffer("active_mask", active)
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("ema_count", torch.zeros(m, dtype=torch.float32))
        self.register_buffer("ema_sum", init_vecs.clone())
        self.register_buffer("ema_td_mean", torch.zeros(m, dtype=torch.float32))
        self.register_buffer("ema_td_var", torch.zeros(m, dtype=torch.float32))
        self.register_buffer("ema_ret_mean", torch.zeros(m, dtype=torch.float32))
        self.register_buffer("ema_ret_var", torch.zeros(m, dtype=torch.float32))
        self.register_buffer("ema_val_mean", torch.zeros(m, dtype=torch.float32))
        self.register_buffer("ema_spread", torch.zeros(m, dtype=torch.float32))
        self.register_buffer("proto_age", torch.zeros(m, dtype=torch.long))
        self.register_buffer("proto_cooldown", torch.zeros(m, dtype=torch.long))
        self.register_buffer("total_splits", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_merges", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_prunes", torch.tensor(0, dtype=torch.long))

        # Per-prototype recent (z, td_error) ring buffers on CPU for split axis estimation
        self._recent_samples: Dict[int, deque] = {
            k: deque(maxlen=cfg.proto_buffer_size) for k in range(m)
        }

    @property
    def num_active(self) -> int:
        return int(self.active_mask.sum().item())

    def active_indices(self) -> torch.Tensor:
        return torch.nonzero(self.active_mask, as_tuple=False).flatten()

    @torch.no_grad()
    def warm_initialize(self, z_batch: torch.Tensor) -> bool:
        """Online K-Means++ initialization on the first rollout batch (zero offline data)."""
        if bool(self.initialized.item()):
            return False
        z = F.normalize(z_batch.detach(), p=2, dim=-1)
        n = z.shape[0]
        k_init = min(self.cfg.init_prototypes, n)
        if k_init < self.cfg.min_prototypes:
            return False

        # Deterministic-friendly K-Means++ selection on unit hypersphere
        centers = [z[0]]
        for _ in range(1, k_init):
            stacked = torch.stack(centers, dim=0)
            dists = torch.cdist(z, stacked).min(dim=1).values
            probs = (dists * dists).clamp_min(1e-8)
            probs = probs / probs.sum()
            chosen = int(torch.multinomial(probs, 1).item())
            centers.append(z[chosen])
        centers_t = F.normalize(torch.stack(centers, dim=0), p=2, dim=-1)

        # 5 Lloyd steps on hypersphere
        for _ in range(5):
            assign = torch.cdist(z, centers_t).argmin(dim=1)
            for idx in range(k_init):
                members = z[assign == idx]
                if members.shape[0] > 0:
                    centers_t[idx] = F.normalize(members.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0)

        self.active_mask.zero_()
        self.active_mask[:k_init] = True
        self.prototypes[:k_init].copy_(centers_t)
        self.ema_sum[:k_init].copy_(centers_t)
        self.ema_count.zero_()
        self.ema_count[:k_init] = 1.0
        self.proto_age.zero_()
        self.proto_cooldown.zero_()
        self.initialized.fill_(True)
        for q in self._recent_samples.values():
            q.clear()
        return True

    def quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign each unit-norm z to nearest active prototype; return (z_q_ste, proto_id, commit_loss, dist_min)."""
        active_idx = self.active_indices()
        active_protos = self.prototypes[active_idx]  # [K_t, D]
        # Squared Euclidean distance on unit hypersphere
        dists = torch.cdist(z, active_protos, p=2.0)  # [B, K_t]
        min_dist, local_idx = dists.min(dim=1)
        proto_id = active_idx[local_idx]
        matched = self.prototypes[proto_id]  # [B, D]
        commit_loss = F.mse_loss(z, matched.detach())
        z_q = z + (matched - z).detach()  # Straight-Through Estimator
        return z_q, proto_id, commit_loss, min_dist

    @torch.no_grad()
    def observe_online_stats(
        self,
        z: torch.Tensor,
        proto_id: torch.Tensor,
        td_errors: torch.Tensor,
        macro_returns: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Update EMA prototypes and per-prototype value/TD/return heterogeneity statistics."""
        z_det = F.normalize(z.detach(), p=2, dim=-1)
        pid = proto_id.detach().long()
        td = td_errors.detach().float()
        ret = macro_returns.detach().float()
        val = values.detach().float()

        decay = self.cfg.ema_decay
        stat_alpha = 0.15  # responsive EMA for variance diagnostics

        # Age & cooldown progression once per PPO rollout update
        active_idx = self.active_indices()
        self.proto_age[active_idx] += 1
        self.proto_cooldown[active_idx] = torch.clamp(self.proto_cooldown[active_idx] - 1, min=0)
        # Global gentle count decay so unused codes become detectable
        self.ema_count[active_idx] *= decay

        z_cpu = z_det.cpu().numpy()
        td_cpu = td.cpu().numpy()
        pid_cpu = pid.cpu().numpy()

        for slot in active_idx.tolist():
            mask = pid == slot
            count = int(mask.sum().item())
            if count == 0:
                continue
            z_m = z_det[mask]
            td_m = td[mask]
            ret_m = ret[mask]
            val_m = val[mask]

            # EMA prototype update on unit hypersphere
            self.ema_count[slot] += float(count) * (1.0 - decay) + float(count) * 0.25
            batch_mean_z = z_m.mean(dim=0)
            self.ema_sum[slot].mul_(decay).add_(batch_mean_z, alpha=1.0 - decay)
            self.prototypes[slot].copy_(F.normalize(self.ema_sum[slot].unsqueeze(0), p=2, dim=-1).squeeze(0))

            # Heterogeneity diagnostics
            td_mean_b = float(td_m.mean().item())
            td_var_b = float(((td_m - self.ema_td_mean[slot]) ** 2).mean().item())
            ret_mean_b = float(ret_m.mean().item())
            ret_var_b = float(((ret_m - self.ema_ret_mean[slot]) ** 2).mean().item())
            val_mean_b = float(val_m.mean().item())
            spread_b = float(((z_m - self.prototypes[slot].unsqueeze(0)) ** 2).sum(dim=-1).mean().item())

            self.ema_td_mean[slot] = (1.0 - stat_alpha) * self.ema_td_mean[slot] + stat_alpha * td_mean_b
            self.ema_td_var[slot] = (1.0 - stat_alpha) * self.ema_td_var[slot] + stat_alpha * td_var_b
            self.ema_ret_mean[slot] = (1.0 - stat_alpha) * self.ema_ret_mean[slot] + stat_alpha * ret_mean_b
            self.ema_ret_var[slot] = (1.0 - stat_alpha) * self.ema_ret_var[slot] + stat_alpha * ret_var_b
            self.ema_val_mean[slot] = (1.0 - stat_alpha) * self.ema_val_mean[slot] + stat_alpha * val_mean_b
            self.ema_spread[slot] = (1.0 - stat_alpha) * self.ema_spread[slot] + stat_alpha * spread_b

            # Push recent samples to CPU buffer for principled TD-axis splitting
            buf = self._recent_samples[slot]
            idxs = np.flatnonzero(pid_cpu == slot)
            for idx in idxs[-self.cfg.proto_buffer_size :]:
                buf.append((z_cpu[idx], float(td_cpu[idx])))

    @torch.no_grad()
    def maybe_split_and_merge(self, update_idx: int) -> List[dict]:
        """Adapt prototype count K_t via TD/return-driven Split, Bisim Merge, and Dead Prune."""
        if not self.cfg.dynamic_codebook or not bool(self.initialized.item()):
            return []
        events: List[dict] = []

        # 1. Prune dead codes (low usage & aged, keeping >= min_prototypes)
        if self.cfg.enable_prune:
            for slot in self.active_indices().tolist():
                if self.num_active <= self.cfg.min_prototypes:
                    break
                if (
                    int(self.proto_age[slot].item()) >= self.cfg.dead_proto_age
                    and int(self.proto_cooldown[slot].item()) == 0
                    and float(self.ema_count[slot].item()) < self.cfg.dead_proto_count
                ):
                    self.active_mask[slot] = False
                    self._recent_samples[slot].clear()
                    self.total_prunes += 1
                    events.append({
                        "update": update_idx,
                        "event": "prune",
                        "slot": slot,
                        "count": round(float(self.ema_count[slot].item()), 3),
                        "k_after": self.num_active,
                    })

        # 2. Split highest value/return heterogeneity prototype (at most 1 per cycle for stability)
        if self.cfg.enable_split and self.num_active < self.cfg.max_prototypes:
            candidates = []
            active_idx = self.active_indices().tolist()
            td_std_all = torch.sqrt(self.ema_td_var[active_idx].clamp_min(1e-8))
            ret_std_all = torch.sqrt(self.ema_ret_var[active_idx].clamp_min(1e-8))
            td_scale = float(td_std_all.mean().item()) + 1e-4
            ret_scale = float(ret_std_all.mean().item()) + 1e-4

            for slot in active_idx:
                if (
                    float(self.ema_count[slot].item()) < self.cfg.min_proto_count
                    or int(self.proto_cooldown[slot].item()) > 0
                    or len(self._recent_samples[slot]) < 8
                ):
                    continue
                td_norm = float(torch.sqrt(self.ema_td_var[slot].clamp_min(1e-8)).item()) / td_scale
                ret_norm = float(torch.sqrt(self.ema_ret_var[slot].clamp_min(1e-8)).item()) / ret_scale
                spread = float(torch.sqrt(self.ema_spread[slot].clamp_min(1e-8)).item())
                score = 0.5 * (td_norm + ret_norm) * spread
                candidates.append((score, slot, td_norm, ret_norm, spread))

            if candidates:
                candidates.sort(reverse=True)
                best_score, src_slot, td_norm, ret_norm, spread = candidates[0]
                if best_score >= self.cfg.split_score_threshold:
                    free_slots = torch.nonzero(~self.active_mask, as_tuple=False).flatten()
                    if free_slots.numel() > 0:
                        dst_slot = int(free_slots[0].item())
                        child_a, child_b = self._compute_split_children(src_slot)
                        self.prototypes[src_slot].copy_(child_a)
                        self.ema_sum[src_slot].copy_(child_a)
                        self.prototypes[dst_slot].copy_(child_b)
                        self.ema_sum[dst_slot].copy_(child_b)
                        self.active_mask[dst_slot] = True

                        half_count = max(self.cfg.min_proto_count * 0.5, float(self.ema_count[src_slot].item()) * 0.5)
                        for s in (src_slot, dst_slot):
                            self.ema_count[s] = half_count
                            self.ema_td_var[s] *= 0.5
                            self.ema_ret_var[s] *= 0.5
                            self.ema_spread[s] *= 0.5
                            self.proto_age[s] = 0
                            self.proto_cooldown[s] = self.cfg.split_cooldown
                        self.ema_td_mean[dst_slot] = self.ema_td_mean[src_slot]
                        self.ema_ret_mean[dst_slot] = self.ema_ret_mean[src_slot]
                        self.ema_val_mean[dst_slot] = self.ema_val_mean[src_slot]
                        self._recent_samples[src_slot].clear()
                        self._recent_samples[dst_slot].clear()
                        self.total_splits += 1
                        events.append({
                            "update": update_idx,
                            "event": "split",
                            "parent_slot": src_slot,
                            "child_slot": dst_slot,
                            "score": round(best_score, 4),
                            "td_norm": round(td_norm, 3),
                            "ret_norm": round(ret_norm, 3),
                            "spread": round(spread, 4),
                            "k_after": self.num_active,
                        })

        # 3. Bisimulation Merge (closest pair in latent space that is also value/return-equivalent)
        if self.cfg.enable_merge and self.num_active > self.cfg.min_prototypes:
            eligible = [
                slot for slot in self.active_indices().tolist()
                if int(self.proto_cooldown[slot].item()) == 0 and int(self.proto_age[slot].item()) >= 2
            ]
            if len(eligible) >= 2:
                e_t = torch.tensor(eligible, device=self.prototypes.device, dtype=torch.long)
                vecs = self.prototypes[e_t]
                pdist = torch.cdist(vecs, vecs, p=2.0)
                pdist.fill_diagonal_(1e9)
                best_pair = None
                best_dist = self.cfg.merge_dist_threshold
                for i in range(len(eligible)):
                    for j in range(i + 1, len(eligible)):
                        d_ij = float(pdist[i, j].item())
                        if d_ij < best_dist:
                            si, sj = eligible[i], eligible[j]
                            val_gap = abs(float(self.ema_val_mean[si].item() - self.ema_val_mean[sj].item()))
                            ret_gap = abs(float(self.ema_ret_mean[si].item() - self.ema_ret_mean[sj].item()))
                            if (val_gap + ret_gap) <= self.cfg.merge_value_threshold:
                                best_dist = d_ij
                                best_pair = (si, sj, d_ij, val_gap + ret_gap)
                if best_pair is not None:
                    si, sj, d_ij, bisim_gap = best_pair
                    wi = max(float(self.ema_count[si].item()), 1e-3)
                    wj = max(float(self.ema_count[sj].item()), 1e-3)
                    w_tot = wi + wj
                    merged_vec = F.normalize(
                        (wi * self.prototypes[si] + wj * self.prototypes[sj]).unsqueeze(0), p=2, dim=-1
                    ).squeeze(0)
                    self.prototypes[si].copy_(merged_vec)
                    self.ema_sum[si].copy_(merged_vec)
                    self.ema_count[si] = w_tot
                    self.ema_val_mean[si] = (wi * self.ema_val_mean[si] + wj * self.ema_val_mean[sj]) / w_tot
                    self.ema_ret_mean[si] = (wi * self.ema_ret_mean[si] + wj * self.ema_ret_mean[sj]) / w_tot
                    self.proto_cooldown[si] = self.cfg.split_cooldown
                    self.active_mask[sj] = False
                    self._recent_samples[sj].clear()
                    self.total_merges += 1
                    events.append({
                        "update": update_idx,
                        "event": "merge",
                        "keep_slot": si,
                        "drop_slot": sj,
                        "latent_dist": round(d_ij, 4),
                        "bisim_gap": round(bisim_gap, 4),
                        "k_after": self.num_active,
                    })

        return events

    def _compute_split_children(self, slot: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split a prototype along its TD-error separation axis (fallback: principal axis)."""
        device = self.prototypes.device
        parent = self.prototypes[slot]
        samples = list(self._recent_samples[slot])
        zs = np.stack([item[0] for item in samples], axis=0)
        tds = np.asarray([item[1] for item in samples], dtype=np.float32)

        med = float(np.median(tds))
        hi = zs[tds >= med]
        lo = zs[tds < med]
        if len(hi) >= 2 and len(lo) >= 2:
            axis = hi.mean(axis=0) - lo.mean(axis=0)
        else:
            centered = zs - zs.mean(axis=0, keepdims=True)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            axis = vh[0]
        norm = float(np.linalg.norm(axis))
        if norm < 1e-5:
            axis = np.random.default_rng(slot + 17).standard_normal(zs.shape[1]).astype(np.float32)
            norm = float(np.linalg.norm(axis))
        direction = torch.from_numpy((axis / max(norm, 1e-6)).astype(np.float32)).to(device)
        step = max(0.08, min(0.25, 0.5 * float(torch.sqrt(self.ema_spread[slot].clamp_min(1e-6)).item())))
        child_a = F.normalize((parent + step * direction).unsqueeze(0), p=2, dim=-1).squeeze(0)
        child_b = F.normalize((parent - step * direction).unsqueeze(0), p=2, dim=-1).squeeze(0)
        return child_a, child_b

    def diagnostics(self) -> dict:
        active_idx = self.active_indices()
        counts = self.ema_count[active_idx].detach().cpu().numpy()
        probs = counts / max(float(counts.sum()), 1e-8)
        usage_entropy = float(-(probs * np.log(probs + 1e-12)).sum()) if len(probs) else 0.0
        return {
            "active_prototypes": int(active_idx.numel()),
            "initialized": bool(self.initialized.item()),
            "usage_entropy": round(usage_entropy, 4),
            "mean_td_std": round(float(torch.sqrt(self.ema_td_var[active_idx].clamp_min(0.0)).mean().item()), 4),
            "mean_ret_std": round(float(torch.sqrt(self.ema_ret_var[active_idx].clamp_min(0.0)).mean().item()), 4),
            "mean_spread": round(float(self.ema_spread[active_idx].mean().item()), 4),
            "total_splits": int(self.total_splits.item()),
            "total_merges": int(self.total_merges.item()),
            "total_prunes": int(self.total_prunes.item()),
        }


class OnlineIMAbstractor(nn.Module):
    """Upper-level online IM-CNN (legacy or differentiable ATIF) + Unit-Set Fusion + Dynamic VQ."""

    def __init__(self, cfg: HRLv2Config, max_clusters_override: Optional[int] = None):
        super().__init__()
        self.cfg = cfg
        self.im_mode = cfg.im_mode
        self.max_clusters = int(max_clusters_override if max_clusters_override is not None else cfg.max_clusters)

        if self.im_mode in ("analytical", "learnable"):
            self.atif: Optional[DifferentiableATIF] = DifferentiableATIF(
                grid_size=cfg.im_size,
                im_kernel=cfg.im_kernel,
                im_sigma=cfg.im_sigma,
                im_weight_mode=cfg.im_weight_mode if self.im_mode == "learnable" else (
                    "equal" if cfg.im_weight_mode == "equal" else "analytical"
                ),
                use_engage_zone=cfg.use_engage_zone,
            )
            cnn_in_ch = self.atif.out_channels
        else:
            self.atif = None
            cnn_in_ch = cfg.im_channels

        if self.im_mode != "none":
            self.backbone: Optional[TacticalIMBackbone] = TacticalIMBackbone(cnn_in_ch, cfg.proto_dim, cfg.im_size)
        else:
            self.backbone = None

        # Raw entity set encoder (used in im_mode='none' and dual-stream use_unit_fusion=True)
        if self.im_mode == "none" or cfg.use_unit_fusion:
            self.entity_encoder: Optional[RawEntitySetEncoder] = RawEntitySetEncoder(cfg.proto_dim)
            if self.im_mode != "none":
                self.dual_fuse = nn.Sequential(
                    nn.Linear(cfg.proto_dim * 2, cfg.proto_dim),
                    nn.LayerNorm(cfg.proto_dim),
                    nn.SiLU(),
                    nn.Linear(cfg.proto_dim, cfg.proto_dim),
                )
            else:
                self.dual_fuse = None
        else:
            self.entity_encoder = None
            self.dual_fuse = None

        self.codebook = DynamicPrototypeCodebook(cfg)
        # Predict macro return and next macro value from (z_q, upper_action_summary)
        aux_in = cfg.proto_dim + self.max_clusters + cfg.guidance_dim
        self.dynamics_head = nn.Sequential(
            nn.Linear(aux_in, 64),
            nn.SiLU(),
            nn.Linear(64, 2),  # [pred_macro_return, pred_next_value]
        )

    def encode_latent(
        self,
        im_grid: Optional[torch.Tensor],
        entity_feats: Optional[torch.Tensor] = None,
        entity_mask: Optional[torch.Tensor] = None,
        engage_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Encode global unit-norm latent z_cont + spatial_feat + optional ATIF fields."""
        local_fields_5ch = None
        engage_8x8 = None
        entity_summary = None

        if self.entity_encoder is not None and entity_feats is not None and entity_mask is not None:
            entity_summary = self.entity_encoder(entity_feats, entity_mask)

        if self.im_mode == "none":
            assert entity_summary is not None, "im_mode='none' requires entity_feats & entity_mask"
            z_cont = F.normalize(entity_summary, p=2, dim=-1, eps=1e-6)
            spatial_feat = entity_summary.new_zeros((entity_summary.shape[0], TacticalIMBackbone.SPATIAL_DIM, 8, 8))
            return z_cont, spatial_feat, None, None, entity_summary

        use_gate = bool(self.cfg.im_engage_gate and entity_summary is not None)
        g_vec: Optional[torch.Tensor] = None
        if use_gate:
            bsz = entity_summary.shape[0]
            if engage_gate is None:
                g_vec = entity_summary.new_ones((bsz, 1))
            else:
                g_vec = engage_gate.to(device=entity_summary.device, dtype=entity_summary.dtype).reshape(bsz, 1).clamp(0.0, 1.0)
            # Inference fast-path: skip ATIF & IM-CNN completely before engagement (g == 0)
            if not torch.is_grad_enabled() and float(g_vec.max().item()) <= 1e-6:
                z_cont = F.normalize(entity_summary, p=2, dim=-1, eps=1e-6)
                spatial_feat = entity_summary.new_zeros((bsz, TacticalIMBackbone.SPATIAL_DIM, 8, 8))
                if self.atif is not None:
                    h_sz = self.atif.grid_size
                    local_fields_5ch = entity_summary.new_zeros((bsz, LOCAL_IM_FEAT_DIM, h_sz, h_sz))
                    engage_8x8 = entity_summary.new_zeros((bsz, 1, 8, 8))
                return z_cont, spatial_feat, local_fields_5ch, engage_8x8, entity_summary

        if self.atif is not None:
            assert entity_feats is not None and entity_mask is not None
            im_tensor, local_fields_5ch, engage_8x8 = self.atif(entity_feats, entity_mask)
        else:
            assert im_grid is not None
            im_tensor = im_grid

        assert self.backbone is not None
        z_im, spatial_feat = self.backbone(im_tensor)

        if use_gate and g_vec is not None:
            g4 = g_vec.view(-1, 1, 1, 1)
            spatial_feat = spatial_feat * g4
            if local_fields_5ch is not None:
                local_fields_5ch = local_fields_5ch * g4
            if engage_8x8 is not None:
                engage_8x8 = engage_8x8 * g4
            ent_anchor = F.normalize(entity_summary, p=2, dim=-1, eps=1e-6)
            if self.dual_fuse is not None:
                delta_im = self.dual_fuse(torch.cat([z_im, entity_summary], dim=-1))
            else:
                delta_im = z_im
            z_cont = F.normalize(ent_anchor + g_vec * 0.5 * delta_im, p=2, dim=-1, eps=1e-6)
        elif self.dual_fuse is not None and entity_summary is not None:
            z_cont = F.normalize(z_im + 0.5 * self.dual_fuse(torch.cat([z_im, entity_summary], dim=-1)), p=2, dim=-1, eps=1e-6)
        else:
            z_cont = z_im
        return z_cont, spatial_feat, local_fields_5ch, engage_8x8, entity_summary

    def forward(
        self,
        im_grid: Optional[torch.Tensor],
        entity_feats: Optional[torch.Tensor] = None,
        entity_mask: Optional[torch.Tensor] = None,
        engage_gate: Optional[torch.Tensor] = None,
    ) -> AbstractionOutput:
        z_cont, spatial_feat, local_fields_5ch, engage_8x8, entity_summary = self.encode_latent(
            im_grid, entity_feats, entity_mask, engage_gate=engage_gate
        )
        z_quant, proto_id, commit_loss, dist_min = self.codebook.quantize(z_cont)
        return AbstractionOutput(
            z_cont=z_cont,
            z_quant=z_quant,
            proto_id=proto_id,
            spatial_feat=spatial_feat,
            commit_loss=commit_loss,
            dist_min=dist_min,
            local_fields_5ch=local_fields_5ch,
            engage_8x8=engage_8x8,
            entity_summary=entity_summary,
        )

    def sample_cluster_spatial_feats(
        self,
        spatial_feat: torch.Tensor,
        cluster_norm_coords: torch.Tensor,
        cluster_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Bilinearly sample IM-CNN spatial features at each internal cluster centroid.

        spatial_feat:        [B, 32, H', W']
        cluster_norm_coords: [B, M_max, 2] in [-1, 1]^2
        cluster_mask:        [B, M_max] float/bool
        returns:             [B, M_max, 32]
        """
        grid = cluster_norm_coords.unsqueeze(2)  # [B, M_max, 1, 2]
        sampled = F.grid_sample(
            spatial_feat, grid, mode="bilinear", padding_mode="border", align_corners=False
        )  # [B, 32, M_max, 1]
        out = sampled.squeeze(-1).transpose(1, 2)  # [B, M_max, 32]
        return out * cluster_mask.unsqueeze(-1).float()

    def auxiliary_losses(
        self,
        z_cont: torch.Tensor,
        z_quant: torch.Tensor,
        gran_onehot: torch.Tensor,
        pooled_guidance: torch.Tensor,
        macro_returns: torch.Tensor,
        next_values: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute online reward/next-value prediction loss and pairwise bisimulation loss."""
        aux_in = torch.cat([z_quant, gran_onehot, pooled_guidance], dim=-1)
        preds = self.dynamics_head(aux_in)
        pred_ret, pred_next_v = preds[:, 0], preds[:, 1]
        reward_pred_loss = (
            F.smooth_l1_loss(pred_ret, macro_returns.detach())
            + F.smooth_l1_loss(pred_next_v, next_values.detach())
        )

        # Pairwise bisimulation metric alignment on unit hypersphere (scale-normalized to [0, 2))
        bsz = z_cont.shape[0]
        if bsz >= 4:
            perm = torch.randperm(bsz, device=z_cont.device)
            z_dist = torch.norm(z_cont - z_cont[perm], p=2, dim=-1)
            r_diff = (macro_returns.detach() - macro_returns.detach()[perm]).abs()
            v_diff = (next_values.detach() - next_values.detach()[perm]).abs()
            gamma_tau = self.cfg.gamma ** self.cfg.macro_interval
            raw_bisim = r_diff + gamma_tau * v_diff
            scale = raw_bisim.std(unbiased=False).clamp_min(0.25)
            target_dist = 1.8 * torch.tanh(raw_bisim / (2.0 * scale))
            bisim_loss = F.mse_loss(z_dist, target_dist)
        else:
            bisim_loss = z_cont.new_zeros(())

        return reward_pred_loss, bisim_loss
