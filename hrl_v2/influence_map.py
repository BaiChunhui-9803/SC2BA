"""Multi-channel tactical Influence Map builder with world-to-grid mapping.

Supports 4 tactical channels (and 1-channel signed ablation matching legacy im-grid):
  Ch 0: Signed unit presence field (7x7 decay kernel [16, 9, 4, 1], normalized by influence_scale)
  Ch 1: Effective HP+shield weighted signed field (distinguishes healthy vs wounded squads)
  Ch 2: Directional weapon-range fire coverage field (friendly reach minus enemy reach)
  Ch 3: Heterogeneous tactical role & support field (medivac / melee frontline / heavy / ranged)

Also returns the exact world->normalized-grid transform so IM-CNN spatial feature maps
can be bilinearly sampled at each internal tactical cluster centroid.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bch.observation import Observation, Unit

ENTITY_FEAT_DIM = 11
LOCAL_IM_FEAT_DIM = 5  # [I+, I-, E=sqrt(I+*I-), dB/dx, dB/dy]


def _cosine_distance_gate(dist: float, r_on: float, r_off: float) -> float:
    if dist <= r_on:
        return 1.0
    if dist >= r_off or r_off <= r_on:
        return 0.0
    frac = (dist - r_on) / (r_off - r_on)
    return float(0.5 * (1.0 + np.cos(np.pi * frac)))


def compute_engagement_gate(
    obs: Observation,
    *,
    r_on: float = 6.5,
    r_off: float = 10.0,
    mode: str = "global",
    on_margin: float = 1.0,
    off_margin: float = 4.0,
    melee_floor: float = 2.5,
) -> float:
    """Smooth engagement-proximity gate g in [0, 1] for engagement-gated IM activation.

    Modes:
      - ``global``: fixed thresholds (r_on=6.5, r_off=10.0) aligned with SC2BA global
        unit_shoot_range=6.0 (+0.5) and unit_sight_range=9.0 (+1.0).
      - ``unit_adaptive``: adapts per unit pair (i, j) to actual weapon range
        R_eff(i, j) = max(r_atk_i, r_atk_j, melee_floor), with
        r_on(i,j) = R_eff + on_margin, r_off(i,j) = R_eff + off_margin, and returns the
        vanguard activation g_global = max_{i,j} g_{ij}.
    """
    if not obs.friendly or not obs.enemy:
        return 0.0
    if mode == "unit_adaptive":
        g_max = 0.0
        for fu in obs.friendly:
            fx, fy = fu.x, fu.y
            r_f = 4.0 if fu.is_medivac else float(fu.attack_range)
            for eu in obs.enemy:
                d = float(np.hypot(fx - eu.x, fy - eu.y))
                r_e = 4.0 if eu.is_medivac else float(eu.attack_range)
                r_eff = max(r_f, r_e, melee_floor)
                g_ij = _cosine_distance_gate(d, r_eff + on_margin, r_eff + off_margin)
                if g_ij > g_max:
                    g_max = g_ij
                    if g_max >= 1.0:
                        return 1.0
        return float(g_max)

    d_min = float("inf")
    for fu in obs.friendly:
        fx, fy = fu.x, fu.y
        for eu in obs.enemy:
            d = float(np.hypot(fx - eu.x, fy - eu.y))
            if d < d_min:
                d_min = d
    return _cosine_distance_gate(d_min, r_on, r_off)


def compute_unit_engagement_gates(
    obs: Observation,
    agent_tags: Sequence[Optional[int]],
    *,
    mode: str = "unit_adaptive",
    r_on: float = 6.5,
    r_off: float = 10.0,
    on_margin: float = 1.0,
    off_margin: float = 4.0,
    melee_floor: float = 2.5,
) -> Tuple[float, np.ndarray]:
    """Compute (g_global, g_units [N_agents]) for both upper IM-CNN and per-unit local IM.

    In ``unit_adaptive`` mode, each alive friendly unit i receives its own gate
    g_i = max_j g(d_{ij}; R_eff(i,j)+on_margin, R_eff(i,j)+off_margin), where
    R_eff(i,j) = max(r_atk_i, r_atk_j, melee_floor). Backline/marching units stay noise-free
    (g_i ~ 0) while engaged frontline units get full local IM (g_i = 1), and the upper IM-CNN
    receives the vanguard gate g_global = max_i g_i.
    """
    n_agents = len(agent_tags)
    g_units = np.zeros((n_agents,), dtype=np.float32)
    if not obs.friendly or not obs.enemy:
        return 0.0, g_units

    if mode != "unit_adaptive":
        g_glob = compute_engagement_gate(obs, r_on=r_on, r_off=r_off, mode="global")
        friendly_tags = {u.tag for u in obs.friendly}
        for idx, tag in enumerate(agent_tags):
            if tag is not None and tag in friendly_tags:
                g_units[idx] = g_glob
        return float(g_glob), g_units

    friendly_by_tag = {u.tag: u for u in obs.friendly}
    g_global = 0.0
    for idx, tag in enumerate(agent_tags):
        if tag is None or tag not in friendly_by_tag:
            continue
        fu = friendly_by_tag[tag]
        fx, fy = fu.x, fu.y
        r_f = 4.0 if fu.is_medivac else float(fu.attack_range)
        g_i = 0.0
        for eu in obs.enemy:
            d = float(np.hypot(fx - eu.x, fy - eu.y))
            r_e = 4.0 if eu.is_medivac else float(eu.attack_range)
            r_eff = max(r_f, r_e, melee_floor)
            g_ij = _cosine_distance_gate(d, r_eff + on_margin, r_eff + off_margin)
            if g_ij > g_i:
                g_i = g_ij
                if g_i >= 1.0:
                    break
        g_units[idx] = float(g_i)
        if g_i > g_global:
            g_global = g_i
    return float(g_global), g_units


# 7x7 square-ring influence kernel matching legacy HRL-IM/CBS [16, 9, 4, 1]
def _make_ring_kernel() -> np.ndarray:
    k = np.zeros((7, 7), dtype=np.float32)
    c = 3
    for y in range(7):
        for x in range(7):
            r = max(abs(x - c), abs(y - c))
            if r == 0:
                k[y, x] = 16.0
            elif r == 1:
                k[y, x] = 9.0
            elif r == 2:
                k[y, x] = 4.0
            elif r == 3:
                k[y, x] = 1.0
    return k


_RING_KERNEL = _make_ring_kernel()
_DISK_CACHE = {}


def _disk_offsets(radius_int: int) -> Tuple[np.ndarray, np.ndarray]:
    r = max(1, int(radius_int))
    if r not in _DISK_CACHE:
        coords = np.arange(-r, r + 1)
        dy, dx = np.meshgrid(coords, coords, indexing="ij")
        mask = (dx * dx + dy * dy) <= (r * r)
        _DISK_CACHE[r] = (dy[mask], dx[mask])
    return _DISK_CACHE[r]


def _unit_role_weight(unit: Unit) -> float:
    """Pure attribute-derived role weight (no scenario-specific hardcoding)."""
    if unit.is_medivac:
        return 1.5
    if unit.attack_range < 2.0:
        return 0.9  # melee frontline (Zealot / Zergling / Baneling)
    if unit.effective_health_max >= 120.0:
        return 0.6  # heavy / high-HP ranged (Marauder / Stalker / Colossus)
    return 0.3      # light ranged (Marine / Hydralisk)


@dataclass(frozen=True)
class InfluenceGrid:
    tensor: np.ndarray        # [C, H, W] float32
    center_x: float           # world x mapped to grid center
    center_y: float           # world y mapped to grid center
    cells_per_world: float    # scale factor (1.0 normally; <1.0 if engagement exceeds grid)
    grid_size: int

    def world_to_norm(self, x: float, y: float) -> Tuple[float, float]:
        """Map world (x, y) to PyTorch grid_sample normalized coords in [-1, 1] x [-1, 1].

        grid_sample expects (gx, gy) where gx=-1 is left column (col=0) and gy=-1 is top row (row=0).
        Note: row increases as world y decreases (top = higher y).
        """
        half = self.grid_size / 2.0
        col = half + (x - self.center_x) * self.cells_per_world
        row = half - (y - self.center_y) * self.cells_per_world
        gx = float(np.clip((col + 0.5) / half - 1.0, -1.0, 1.0))
        gy = float(np.clip((row + 0.5) / half - 1.0, -1.0, 1.0))
        return gx, gy


def _stamp_kernel(canvas: np.ndarray, row: int, col: int, kernel: np.ndarray, weight: float) -> None:
    h, w = canvas.shape
    kh, kw = kernel.shape
    ry, rx = kh // 2, kw // 2
    y0, y1 = row - ry, row + ry + 1
    x0, x1 = col - rx, col + rx + 1
    ky0, kx0 = max(0, -y0), max(0, -x0)
    cy0, cx0 = max(0, y0), max(0, x0)
    cy1, cx1 = min(h, y1), min(w, x1)
    if cy0 < cy1 and cx0 < cx1:
        canvas[cy0:cy1, cx0:cx1] += weight * kernel[ky0:ky0 + (cy1 - cy0), kx0:kx0 + (cx1 - cx0)]


def build_tactical_influence_map(
    obs: Observation,
    *,
    grid_size: int = 64,
    channels: int = 4,
) -> InfluenceGrid:
    """Build a centered multi-channel tactical influence grid from an Observation."""
    if channels not in (1, 4):
        raise ValueError(f"im_channels must be 1 or 4, got {channels}.")
    grid = np.zeros((channels, grid_size, grid_size), dtype=np.float32)
    all_units = obs.friendly + obs.enemy
    if not all_units:
        return InfluenceGrid(grid, 0.0, 0.0, 1.0, grid_size)

    xs = np.array([u.x for u in all_units], dtype=np.float32)
    ys = np.array([u.y for u in all_units], dtype=np.float32)
    center_x = float(0.5 * (xs.min() + xs.max()))
    center_y = float(0.5 * (ys.min() + ys.max()))
    span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
    # Keep 1 cell = 1 world unit whenever engagement fits with margin; shrink smoothly if huge.
    usable = float(grid_size - 14)
    cells_per_world = 1.0 if span <= usable else usable / max(span, 1e-6)
    half = grid_size / 2.0
    scale = max(float(obs.influence_scale), 16.0)
    fire_norm = max(1.0, 0.5 * len(all_units))

    for sign, side in ((1.0, obs.friendly), (-1.0, obs.enemy)):
        for unit in side:
            col = int(np.clip(round(half + (unit.x - center_x) * cells_per_world), 0, grid_size - 1))
            row = int(np.clip(round(half - (unit.y - center_y) * cells_per_world), 0, grid_size - 1))

            # Ch 0: Signed position presence
            _stamp_kernel(grid[0], row, col, _RING_KERNEL, sign / scale)

            if channels == 4:
                # Ch 1: Effective HP+shield weighted presence
                hp_ratio = unit.effective_health / max(unit.effective_health_max, 1.0)
                _stamp_kernel(grid[1], row, col, _RING_KERNEL, (sign * hp_ratio) / scale)

                # Ch 2: Weapon-range fire coverage
                if not unit.is_medivac and unit.attack_range > 0.0:
                    rad = max(1, int(round(max(unit.attack_range, 1.0) * cells_per_world)))
                    dy, dx = _disk_offsets(rad)
                    rr = row + dy
                    cc = col + dx
                    valid = (rr >= 0) & (rr < grid_size) & (cc >= 0) & (cc < grid_size)
                    grid[2, rr[valid], cc[valid]] += sign / fire_norm

                # Ch 3: Tactical role / support field
                role_w = _unit_role_weight(unit)
                _stamp_kernel(grid[3], row, col, _RING_KERNEL, (sign * role_w) / scale)

    # Soft clip extreme fire-overlap values for CNN numerical stability
    if channels == 4:
        grid[2] = np.tanh(grid[2])
    return InfluenceGrid(grid, center_x, center_y, cells_per_world, grid_size)


@dataclass(frozen=True)
class EntityPack:
    """Compact raw-unit representation + invertible world->grid mapping for ATIF & Unit-Set fusion.

    entity_feats: [U_max, ENTITY_FEAT_DIM]
        0: norm_x in [-1, 1] (grid_sample x-coord)
        1: norm_y in [-1, 1] (grid_sample y-coord)
        2: side_sign (+1.0 ally, -1.0 enemy)
        3: hp_ratio in [0, 1]
        4: shield_ratio in [0, 1]
        5: hp_max_norm = effective_health_max / 250.0 (clipped to [0, 2])
        6: atk_range_norm = attack_range / 8.0 (clipped to [0, 2])
        7: cd_ready = 1.0 - clip(cooldown / 35.0, 0, 1)
        8: is_melee (1.0 if attack_range < 2.0 and not medivac)
        9: is_medivac (1.0 if medivac else 0.0)
       10: energy_norm = clip(energy / 200.0, 0, 1)
    entity_mask:      [U_max] float32 (1=alive unit, 0=pad)
    agent_norm_coords:[N_agents, 2] float32 in [-1, 1]^2 for per-unit local IM grid_sample
    """

    entity_feats: np.ndarray
    entity_mask: np.ndarray
    agent_norm_coords: np.ndarray
    grid_meta: InfluenceGrid


def extract_entity_pack(
    obs: Observation,
    agent_tags: Sequence[Optional[int]],
    *,
    max_entities: int,
    grid_size: int = 64,
    grid_meta: Optional[InfluenceGrid] = None,
) -> EntityPack:
    """Extract raw continuous unit attributes + normalized grid coordinates for ATIF & dual-stream fusion."""
    n_agents = len(agent_tags)
    all_units = obs.friendly + obs.enemy
    if grid_meta is None:
        if all_units:
            xs = np.array([u.x for u in all_units], dtype=np.float32)
            ys = np.array([u.y for u in all_units], dtype=np.float32)
            center_x = float(0.5 * (xs.min() + xs.max()))
            center_y = float(0.5 * (ys.min() + ys.max()))
            span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
            usable = float(grid_size - 14)
            cells_per_world = 1.0 if span <= usable else usable / max(span, 1e-6)
        else:
            center_x, center_y, cells_per_world = 0.0, 0.0, 1.0
        grid_meta = InfluenceGrid(
            np.zeros((1, 1, 1), dtype=np.float32), center_x, center_y, cells_per_world, grid_size
        )

    u_cap = max(int(max_entities), len(all_units), 1)
    feats = np.zeros((u_cap, ENTITY_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((u_cap,), dtype=np.float32)

    idx = 0
    for side_sign, side_units in ((1.0, obs.friendly), (-1.0, obs.enemy)):
        for u in side_units:
            if idx >= u_cap:
                break
            gx, gy = grid_meta.world_to_norm(u.x, u.y)
            hp_ratio = float(np.clip(u.effective_health / max(u.effective_health_max, 1.0), 0.0, 1.0))
            sh_ratio = float(np.clip(u.shield / u.shield_max, 0.0, 1.0)) if u.shield_max > 0 else 0.0
            hp_max_norm = float(np.clip(u.effective_health_max / 250.0, 0.0, 2.0))
            rng_norm = 0.0 if u.is_medivac else float(np.clip(u.attack_range / 8.0, 0.0, 2.0))
            cd_ready = float(1.0 - np.clip(u.cooldown / 35.0, 0.0, 1.0))
            is_melee = 1.0 if (not u.is_medivac and u.attack_range < 2.0) else 0.0
            is_med = 1.0 if u.is_medivac else 0.0
            en_norm = float(np.clip(u.energy / 200.0, 0.0, 1.0))
            feats[idx] = (
                gx, gy, side_sign, hp_ratio, sh_ratio, hp_max_norm,
                rng_norm, cd_ready, is_melee, is_med, en_norm,
            )
            mask[idx] = 1.0
            idx += 1

    friendly_by_tag = {u.tag: u for u in obs.friendly}
    agent_coords = np.zeros((n_agents, 2), dtype=np.float32)
    for i, tag in enumerate(agent_tags):
        if tag is not None and tag in friendly_by_tag:
            u = friendly_by_tag[tag]
            gx, gy = grid_meta.world_to_norm(u.x, u.y)
            agent_coords[i, 0] = gx
            agent_coords[i, 1] = gy

    return EntityPack(
        entity_feats=feats,
        entity_mask=mask,
        agent_norm_coords=agent_coords,
        grid_meta=grid_meta,
    )


class DifferentiableATIF(nn.Module):
    """End-to-end differentiable Adaptive Tactical Influence Field (ATIF) with Engagement Zone E(p).

    Uses fast separable 1D outer-product Gaussian splatting (O(B*U*(H+W))) so all unit-attribute
    weights w(a_u; phi) and adaptive radii sigma(a_u; phi) are learned directly from RL/bisimulation
    gradients while also supporting exact analytical/sensitivity ablations:
      - im_kernel:      "ring" | "gaussian" | "range_adaptive"
      - im_weight_mode: "equal" | "analytical" | "learnable"
      - use_engage_zone: True -> 4ch [I+, I-, E=sqrt(I+*I-), B=(I+-I-)/(I++I-+eps)]
                         False -> 1ch [I+ - I-]
    """

    def __init__(
        self,
        *,
        grid_size: int = 64,
        im_kernel: str = "range_adaptive",
        im_sigma: float = 3.0,
        im_weight_mode: str = "learnable",
        use_engage_zone: bool = True,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.im_kernel = im_kernel
        self.im_sigma = float(im_sigma)
        self.im_weight_mode = im_weight_mode
        self.use_engage_zone = bool(use_engage_zone)
        self.out_channels = 4 if use_engage_zone else 1

        # 1D grid coordinates in normalized [-1, 1] space matching world_to_norm()
        coords = (torch.arange(grid_size, dtype=torch.float32) + 0.5) / (grid_size / 2.0) - 1.0
        self.register_buffer("grid_1d", coords)  # [H]

        # Learnable attribute modulation MLPs over 8D unit attributes a_u = entity_feats[..., 3:11]
        if im_weight_mode == "learnable":
            self.weight_mlp = nn.Sequential(
                nn.Linear(8, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )
            # Initialize near unit positive weight (softplus(0.55) ~ 1.0)
            nn.init.zeros_(self.weight_mlp[-1].weight)
            nn.init.constant_(self.weight_mlp[-1].bias, 0.55)

            self.sigma_mlp = nn.Sequential(
                nn.Linear(8, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )
            nn.init.zeros_(self.sigma_mlp[-1].weight)
            nn.init.zeros_(self.sigma_mlp[-1].bias)
        else:
            self.weight_mlp = None
            self.sigma_mlp = None

    def _compute_weights_and_sigma(
        self, entity_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return per-unit strength w [B, U] and pixel-space bandwidth sigma_px [B, U]."""
        attrs = entity_feats[..., 3:11]  # [hp, sh, hp_max_n, rng_n, cd_rdy, melee, medivac, energy]
        hp = attrs[..., 0]
        hp_max_n = attrs[..., 2]
        rng_n = attrs[..., 3]
        cd_rdy = attrs[..., 4]
        is_med = attrs[..., 6]

        # Strength w(a_u)
        if self.im_weight_mode == "equal":
            w = torch.ones_like(hp)
        elif self.im_weight_mode == "analytical":
            w = (0.35 + 0.65 * hp) * (0.55 + 0.45 * cd_rdy) * (0.45 + 0.55 * hp_max_n.clamp(0.1, 2.0)) * (1.0 + 0.5 * is_med)
        else:
            assert self.weight_mlp is not None
            raw_w = self.weight_mlp(attrs).squeeze(-1)
            w = F.softplus(raw_w) + 0.05

        # Spatial radius sigma(a_u) in grid cells
        if self.im_kernel == "ring":
            sigma_px = torch.full_like(hp, 1.85)
        elif self.im_kernel == "gaussian":
            sigma_px = torch.full_like(hp, max(0.8, self.im_sigma))
        else:
            # range_adaptive: wider coverage for long-range units, tighter for melee
            base_r = 1.0 + max(0.8, self.im_sigma) * (0.35 + 0.85 * rng_n + 0.45 * is_med)
            if self.sigma_mlp is not None:
                mod = 0.5 + torch.sigmoid(self.sigma_mlp(attrs).squeeze(-1))  # in (0.5, 1.5)
                sigma_px = (base_r * mod).clamp(1.0, self.grid_size * 0.25)
            else:
                sigma_px = base_r.clamp(1.0, self.grid_size * 0.25)
        return w, sigma_px

    def forward(
        self,
        entity_feats: torch.Tensor,  # [B, U, 11]
        entity_mask: torch.Tensor,   # [B, U]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (im_tensor [B, C, H, W], full_fields_5ch [B, 5, H, W], engage_8x8 [B, 1, 8, 8])."""
        bsz, u_len, _ = entity_feats.shape
        g_size = self.grid_size
        mask = entity_mask.float()
        side = entity_feats[..., 2]  # +1 ally, -1 enemy
        ally_m = mask * (side > 0).float()
        enemy_m = mask * (side < 0).float()

        w, sigma_px = self._compute_weights_and_sigma(entity_feats)
        # Convert pixel-space sigma into normalized [-1, 1] coordinate units (2.0 / grid_size per cell)
        sigma_norm = (sigma_px * (2.0 / float(g_size))).clamp_min(2.0 / float(g_size))  # [B, U]
        inv_2s2 = 0.5 / (sigma_norm * sigma_norm)  # [B, U]

        ux = entity_feats[..., 0].unsqueeze(-1)  # [B, U, 1]
        uy = entity_feats[..., 1].unsqueeze(-1)  # [B, U, 1]
        g1 = self.grid_1d.view(1, 1, g_size)     # [1, 1, H]

        if self.im_kernel == "ring":
            # Sharp L1/Laplace-like ring decay matching legacy [16, 9, 4, 1] locality
            kx = torch.exp(-(g1 - ux).abs() / sigma_norm.unsqueeze(-1))
            ky = torch.exp(-(g1 - uy).abs() / sigma_norm.unsqueeze(-1))
        else:
            dx2 = (g1 - ux) ** 2
            dy2 = (g1 - uy) ** 2
            kx = torch.exp(-dx2 * inv_2s2.unsqueeze(-1))  # [B, U, W]
            ky = torch.exp(-dy2 * inv_2s2.unsqueeze(-1))  # [B, U, H]

        # Separable outer-product splat via BLAS bmm ([B, H, U] @ [B, U, W] -> [B, H, W]): zero 4D materialization
        w_ally = w * ally_m
        w_enemy = w * enemy_m
        # Scale by log-damped unit count so 3m and 25m share comparable dynamic ranges
        norm_scale = torch.clamp((mask.sum(dim=-1) * 0.5).sqrt(), min=1.0).view(bsz, 1, 1)
        ky_ally = (ky * w_ally.unsqueeze(-1)).transpose(1, 2)    # [B, H, U]
        ky_enemy = (ky * w_enemy.unsqueeze(-1)).transpose(1, 2)  # [B, H, U]
        i_pos = torch.bmm(ky_ally, kx) / norm_scale
        i_neg = torch.bmm(ky_enemy, kx) / norm_scale

        # Soft compression for numerical stability across large armies
        i_pos_s = torch.log1p(i_pos.clamp_min(0.0))
        i_neg_s = torch.log1p(i_neg.clamp_min(0.0))
        engage = torch.sqrt((i_pos_s * i_neg_s).clamp_min(0.0) + 1e-6) - 1e-3
        engage = engage.clamp_min(0.0)
        balance = (i_pos_s - i_neg_s) / (i_pos_s + i_neg_s + 0.25)

        # Spatial gradient of normalized control balance B(p) -> points toward safer/dominant regions
        grad_x = torch.zeros_like(balance)
        grad_y = torch.zeros_like(balance)
        grad_x[:, :, 1:-1] = 0.5 * (balance[:, :, 2:] - balance[:, :, :-2])
        grad_y[:, 1:-1, :] = 0.5 * (balance[:, 2:, :] - balance[:, :-2, :])

        # 5D continuous local field for per-unit micro sampling: [I+, I-, E, dB/dx, dB/dy]
        local_fields_5ch = torch.stack([i_pos_s, i_neg_s, engage, grad_x * 4.0, grad_y * 4.0], dim=1)
        engage_8x8 = F.adaptive_avg_pool2d(engage.unsqueeze(1), (8, 8))

        if self.use_engage_zone:
            im_tensor = torch.stack([i_pos_s, i_neg_s, engage, balance], dim=1)  # [B, 4, H, W]
        else:
            im_tensor = (i_pos_s - i_neg_s).unsqueeze(1)  # [B, 1, H, W]
        return im_tensor, local_fields_5ch, engage_8x8

    @staticmethod
    def sample_unit_local_fields(
        local_fields_5ch: torch.Tensor,   # [B, 5, H, W]
        agent_norm_coords: torch.Tensor,  # [B, N, 2]
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bilinearly sample 5D [I+, I-, E, dB/dx, dB/dy] at each alive unit's exact world position."""
        grid = agent_norm_coords.unsqueeze(2)  # [B, N, 1, 2]
        sampled = F.grid_sample(
            local_fields_5ch, grid, mode="bilinear", padding_mode="border", align_corners=False
        )  # [B, 5, N, 1]
        out = sampled.squeeze(-1).transpose(1, 2)  # [B, N, 5]
        if alive_mask is not None:
            out = out * alive_mask.unsqueeze(-1).float()
        return out
