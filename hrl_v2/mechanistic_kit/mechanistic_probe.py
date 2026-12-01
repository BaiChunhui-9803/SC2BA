"""Zero-retrain mechanistic offline probe for DyIM-CHRL (Experiments 1 & 3 + Cross-Platform Replay Pack).

Runs strictly frozen deterministic inference (`policy.eval()`, SHA-256 fingerprint verified)
and extracts:
  1. Per-macro-step prototype IDs, continuous embeddings z_cont, dist_min, V_upper,
     actual gamma-discounted macro return R_macro & remaining episode return R_ep_rem,
     plus 16 domain-grounded tactical battlefield descriptors.
  2. Counterfactual IMSpatialCrossAttention maps WITH vs WITHOUT engagement log-bias
     on the exact same spatial tokens (entropy, top-25% engagement mass, Pearson r).
  3. Heterogeneous Role+Spatial+HP TacticalClusterer vs exact same-k Pure-XY K-Means
     (role purity, NMI, and Hungarian slot continuity vs raw label continuity).
  4. Learned Z=6 cluster skill behavioral profiles (attack/heal/move/stop rates,
     actual displacement advance_cos toward enemy, grad_B_cos along ATIF balance gradient,
     and focus-fire lowest-HP rate by unit role).
  5. Closest-to-center multi-opponent battlefield + 4-channel ATIF (I+, I-, E, B) exemplars
     for top prototypes, plus 64 full-tensor replay frames for Windows RTX 4070 CUDA parity verification.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import normalized_mutual_info_score

_CUR = Path(__file__).resolve().parent
REPO_ROOT = next((p for p in [_CUR, *_CUR.parents] if (p / "hrl_v2").is_dir() and (p / "bch").is_dir()), _CUR.parent)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bch.observation import Observation, Unit
from hrl_v2.config import DEFAULT_LEGACY_MAP_ROOT, DEFAULT_SC2BA_PLAN, HRLv2Config
from hrl_v2.env_adapter import create_env
from hrl_v2.eval_protocol import policy_state_fingerprint
from hrl_v2.influence_map import (
    build_tactical_influence_map,
    extract_entity_pack,
)
try:
    from hrl_v2.influence_map import compute_unit_engagement_gates
except ImportError:
    compute_unit_engagement_gates = None
from hrl_v2.lower_policy import DyIMCHRLPolicy
from hrl_v2.tactical_cluster import TacticalClusterer
import inspect


def classify_unit_role(u: Unit) -> str:
    if u.is_medivac:
        return "medivac"
    if u.attack_range < 2.0:
        return "melee"
    if u.effective_health_max >= 200.0:
        return "heavy_ranged"  # Colossus
    if u.effective_health_max >= 120.0:
        return "heavy_ranged"  # Marauder / Stalker
    return "light_ranged"      # Marine


def compute_role_purity_and_nmi(units: List[Unit], labels: List[int]) -> Tuple[float, float]:
    roles = [classify_unit_role(u) for u in units]
    if len(set(roles)) < 2 or len(set(labels)) < 2:
        return float("nan"), float("nan")
    by_c: Dict[int, Counter] = defaultdict(Counter)
    for r, c in zip(roles, labels):
        by_c[c][r] += 1
    purity = float(sum(max(cnt.values()) for cnt in by_c.values())) / max(len(units), 1)
    nmi = float(normalized_mutual_info_score(roles, labels))
    return purity, nmi


def extract_cross_attention_maps(
    policy: DyIMCHRLPolicy,
    spatial_feat: torch.Tensor,     # [1, C_s, 8, 8]
    cluster_feats: torch.Tensor,    # [1, M_max, D_c]
    cluster_mask: torch.Tensor,     # [1, M_max]
    engage_8x8: Optional[torch.Tensor],  # [1, 1, 8, 8]
) -> Optional[dict]:
    """Compute exact IMSpatialCrossAttention weights WITH and WITHOUT engagement log-bias."""
    ca = policy.im_cross_attn
    if ca is None or engage_8x8 is None:
        return None
    bsz, c_s, h_g, w_g = spatial_feat.shape
    n_tok = h_g * w_g
    m_max = cluster_feats.shape[1]

    tokens = spatial_feat.flatten(2).transpose(1, 2)  # [B, 64, C_s]
    pos = ca.token_xy.unsqueeze(0).expand(bsz, -1, -1)  # [B, 64, 2]
    tok_pos = torch.cat([tokens, pos], dim=-1)  # [B, 64, C_s + 2]
    q = ca.q_proj(cluster_feats).view(bsz, m_max, ca.num_heads, ca.head_dim).transpose(1, 2)
    k = ca.k_proj(tok_pos).view(bsz, n_tok, ca.num_heads, ca.head_dim).transpose(1, 2)
    scores_no = torch.matmul(q, k.transpose(-2, -1)) / (ca.head_dim ** 0.5)  # [B, H, M, 64]

    e_flat = engage_8x8.flatten(2)  # [B, 1, 64]
    e_bias = torch.log(e_flat.clamp_min(0.0) + 1e-2) * ca.engage_scale.clamp(-2.0, 3.0)
    scores_with = scores_no + e_bias.unsqueeze(2)

    attn_no = F.softmax(scores_no, dim=-1)[0]      # [H, M, 64]
    attn_with = F.softmax(scores_with, dim=-1)[0]  # [H, M, 64]

    valid = (cluster_mask[0] > 0.5)
    if not valid.any():
        return None
    # Mean across heads and active clusters -> [64]
    map_with = attn_with[:, valid, :].mean(dim=(0, 1)).cpu().numpy()  # [64]
    map_no = attn_no[:, valid, :].mean(dim=(0, 1)).cpu().numpy()      # [64]
    # Per-cluster attention maps [M_max, 64] averaged over heads
    per_c_with = attn_with.mean(dim=0).cpu().numpy()  # [M_max, 64]
    per_c_no = attn_no.mean(dim=0).cpu().numpy()      # [M_max, 64]
    eng_flat = engage_8x8[0, 0].reshape(-1).cpu().numpy()  # [64]

    def entropy_fn(p: np.ndarray) -> float:
        p = np.clip(p, 1e-12, 1.0)
        return float(-np.sum(p * np.log(p)))

    # Top-25% (16/64) highest-engagement cells
    top_idx = np.argsort(eng_flat)[-16:]
    mass_with = float(np.sum(map_with[top_idx]))
    mass_no = float(np.sum(map_no[top_idx]))

    def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    return {
        "ent_with": entropy_fn(map_with),
        "ent_no": entropy_fn(map_no),
        "top25_mass_with": mass_with,
        "top25_mass_no": mass_no,
        "corr_with": safe_corr(map_with, eng_flat),
        "corr_no": safe_corr(map_no, eng_flat),
        "engage_scale": float(ca.engage_scale.item()),
        "map_with_8x8": map_with.reshape(8, 8),
        "map_no_8x8": map_no.reshape(8, 8),
        "per_c_with": per_c_with,
        "per_c_no": per_c_no,
    }


def extract_battlefield_features(
    obs: Observation,
    im_4ch: Optional[np.ndarray],
    engage_8x8: Optional[np.ndarray],
    agent_norm_coords: Optional[np.ndarray],
    agent_tags: Tuple[Optional[int], ...],
) -> dict:
    n_ally = len(obs.friendly)
    n_enemy = len(obs.enemy)
    ally_hp = sum(u.effective_health for u in obs.friendly)
    ally_hp_max = max(sum(u.effective_health_max for u in obs.friendly), 1.0)
    enemy_hp = sum(u.effective_health for u in obs.enemy)
    enemy_hp_max = max(sum(u.effective_health_max for u in obs.enemy), 1.0)
    ally_hp_ratio = float(ally_hp / ally_hp_max)
    enemy_hp_ratio = float(enemy_hp / enemy_hp_max)
    hp_margin = float(ally_hp - enemy_hp)

    if n_ally > 0 and n_enemy > 0:
        ax = np.array([u.x for u in obs.friendly], dtype=np.float32)
        ay = np.array([u.y for u in obs.friendly], dtype=np.float32)
        ex = np.array([u.x for u in obs.enemy], dtype=np.float32)
        ey = np.array([u.y for u in obs.enemy], dtype=np.float32)
        dmat = np.hypot(ax[:, None] - ex[None, :], ay[:, None] - ey[None, :])
        d_min = float(dmat.min())
        d_centroid = float(np.hypot(ax.mean() - ex.mean(), ay.mean() - ey.mean()))
        ally_spread = float(np.sqrt(np.var(ax) + np.var(ay)))
        in_rng = 0
        for idx, u in enumerate(obs.friendly):
            if not u.is_medivac and float(dmat[idx].min()) <= max(u.attack_range, 1.0) + 0.5:
                in_rng += 1
        in_range_frac = float(in_rng / n_ally)
    else:
        d_min = 0.0
        d_centroid = 0.0
        ally_spread = 0.0
        in_range_frac = 0.0

    roles = Counter(classify_unit_role(u) for u in obs.friendly)
    engage_mean = float(np.mean(engage_8x8)) if engage_8x8 is not None else 0.0
    engage_max = float(np.max(engage_8x8)) if engage_8x8 is not None else 0.0
    balance_mean = 0.0
    threat_mean = 0.0
    if im_4ch is not None and im_4ch.shape[0] >= 4:
        balance_mean = float(np.mean(im_4ch[3]))
        threat_mean = float(np.mean(im_4ch[1]))

    return {
        "n_ally": n_ally,
        "n_enemy": n_enemy,
        "ally_hp_ratio": round(ally_hp_ratio, 4),
        "enemy_hp_ratio": round(enemy_hp_ratio, 4),
        "hp_margin": round(hp_margin, 2),
        "hp_ratio_diff": round(ally_hp_ratio - enemy_hp_ratio, 4),
        "d_min": round(d_min, 3),
        "d_centroid": round(d_centroid, 3),
        "ally_spread": round(ally_spread, 3),
        "in_range_frac": round(in_range_frac, 4),
        "engage_mean": round(engage_mean, 4),
        "engage_max": round(engage_max, 4),
        "balance_mean": round(balance_mean, 4),
        "threat_mean": round(threat_mean, 4),
        "medivac_alive": int(roles["medivac"]),
        "melee_alive": int(roles["melee"]),
        "heavy_ranged_alive": int(roles["heavy_ranged"]),
        "light_ranged_alive": int(roles["light_ranged"]),
    }


def serialize_units(
    obs: Observation,
    agent_tags: Tuple[Optional[int], ...],
    unit_to_cluster: np.ndarray,
    skill_ids: Optional[np.ndarray],
    actions: List[int],
    grid_meta,
) -> dict:
    tag_to_slot = {tag: i for i, tag in enumerate(agent_tags) if tag is not None}
    allies = []
    for u in obs.friendly:
        gx, gy = grid_meta.world_to_norm(u.x, u.y)
        slot = tag_to_slot.get(u.tag, -1)
        c_slot = int(unit_to_cluster[slot]) if slot >= 0 else -1
        sk_id = int(skill_ids[c_slot]) if (skill_ids is not None and c_slot >= 0 and c_slot < len(skill_ids)) else -1
        act = int(actions[slot]) if (slot >= 0 and slot < len(actions)) else -1
        allies.append({
            "tag": int(u.tag),
            "x": round(float(u.x), 3),
            "y": round(float(u.y), 3),
            "gx": round(float(gx), 4),
            "gy": round(float(gy), 4),
            "hp_ratio": round(float(u.effective_health / max(u.effective_health_max, 1.0)), 4),
            "role": classify_unit_role(u),
            "attack_range": round(float(u.attack_range), 2),
            "is_medivac": bool(u.is_medivac),
            "cluster": c_slot,
            "skill": sk_id,
            "action": act,
        })
    enemies = []
    for u in obs.enemy:
        gx, gy = grid_meta.world_to_norm(u.x, u.y)
        enemies.append({
            "tag": int(u.tag),
            "x": round(float(u.x), 3),
            "y": round(float(u.y), 3),
            "gx": round(float(gx), 4),
            "gy": round(float(gy), 4),
            "hp_ratio": round(float(u.effective_health / max(u.effective_health_max, 1.0)), 4),
            "role": classify_unit_role(u),
            "attack_range": round(float(u.attack_range), 2),
            "is_medivac": bool(u.is_medivac),
        })
    return {
        "center_x": round(float(grid_meta.center_x), 3),
        "center_y": round(float(grid_meta.center_y), 3),
        "cells_per_world": round(float(grid_meta.cells_per_world), 4),
        "allies": allies,
        "enemies": enemies,
    }


@torch.inference_mode()
def run_probe_arm(arm_id: str, ckpt_path: Path, out_dir: Path, repeats: int, save_replay: bool,
                  device_name: str = "cpu", expect_base_build: Optional[int] = None) -> dict:
    t_start = perf_counter()
    device = torch.device(device_name)
    payload = torch.load(ckpt_path, weights_only=False, map_location=device)
    raw_cfg = dict(payload["config"])
    if not Path(str(raw_cfg.get("plan_path", ""))).exists():
        raw_cfg["plan_path"] = str(DEFAULT_SC2BA_PLAN)
    if not Path(str(raw_cfg.get("legacy_map_root", ""))).exists():
        raw_cfg["legacy_map_root"] = str(DEFAULT_LEGACY_MAP_ROOT)
    cfg = HRLv2Config.from_dict(raw_cfg)
    if expect_base_build is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

    policy = DyIMCHRLPolicy(
        cfg,
        obs_dim=int(payload["obs_dim"]),
        state_dim=int(payload["state_dim"]),
        n_actions=int(payload["n_actions"]),
        n_agents=int(payload["n_agents"]),
    ).to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    fp_before = policy_state_fingerprint(policy)

    # Pure-XY comparison clusterer (w_role=0, w_hp=0)
    xy_cfg_dict = cfg.to_dict()
    xy_cfg_dict["cluster_role_weight"] = 0.0
    xy_cfg_dict["cluster_hp_weight"] = 0.0
    xy_cfg = HRLv2Config.from_dict(xy_cfg_dict)

    env, _ = create_env(cfg)
    max_entities = env.n_agents + env.n_enemies
    needs_entity = (cfg.im_mode != "legacy") or cfg.use_unit_fusion

    macro_records: List[dict] = []
    z_cont_list: List[np.ndarray] = []
    episode_summaries: List[dict] = []

    # Per-prototype exemplar pool: proto_id -> list of (dist_min, opponent, snap_dict, im_4ch, engage_8x8, attn_w, attn_n)
    proto_exemplars: Dict[int, List[Tuple[float, str, dict, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]]] = defaultdict(list)

    # Rich mid-combat frames for clustering/attention visualization
    clustering_exemplars: List[dict] = []

    # Skill behavioral statistics: (skill_id, role) -> accumulators
    skill_beh = defaultdict(lambda: {
        "n_steps": 0, "attack": 0, "move": 0, "stop": 0,
        "advance_cos_sum": 0.0, "advance_cos_n": 0,
        "grad_b_cos_sum": 0.0, "grad_b_cos_n": 0,
        "focus_low_hp_hits": 0, "focus_low_hp_n": 0,
    })

    # Cross-platform replay pack (up to 64 real macro-frames)
    replay_frames = []
    engine_meta = {}

    try:
        ep_id = 0
        eval_layouts = tuple(env.val_layouts) + tuple(env.test_layouts)
        layouts = eval_layouts if eval_layouts else (None,)
        opponents = env.opponents if env.opponents else ("bot",)
        for layout in layouts:
            for opponent in opponents:
                for rep in range(repeats):
                    clusterer = TacticalClusterer(cfg, max_clusters_override=policy.max_clusters)
                    clusterer.reset()
                    xy_clusterer = TacticalClusterer(xy_cfg, max_clusters_override=policy.max_clusters)
                    xy_clusterer.reset()

                    bundle = env.reset_round(layout, opponent)
                    if expect_base_build is not None:
                        ping = env._env._controller.ping()
                        engine_meta = {"game_version": ping.game_version, "base_build": int(ping.base_build),
                                       "data_build": int(ping.data_build), "data_version": ping.data_version}
                        if engine_meta["base_build"] != expect_base_build:
                            raise RuntimeError(f"Expected SC2 build {expect_base_build}, got {engine_meta}")
                    first_obs = bundle.observation
                    rnn_hidden = policy.init_lower_hidden(1, env.n_agents, device)

                    cached_spatial = None
                    cached_engage = None
                    cached_local_fields = None
                    cached_grid_meta = None
                    cached_guidance = None
                    cached_gate_t = None
                    cached_skill_ids = None
                    cached_unit_to_cluster = None
                    requested_clusters = 1

                    prev_ours_map: Optional[Dict[int, int]] = None
                    prev_xy_raw_map: Optional[Dict[int, int]] = None

                    ep_step_rewards: List[float] = []
                    ep_macro_indices: List[int] = []  # index into macro_records
                    ep_macro_steps: List[int] = []

                    step_idx = 0
                    while not bundle.done:
                        is_macro = (step_idx % cfg.macro_interval == 0) or (cached_spatial is None)
                        im_4ch_np = None
                        eng_8x8_np = None
                        attn_info = None
                        ef_t = None
                        em_t = None
                        im_t = None
                        epack = None

                        if is_macro:
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            t0 = perf_counter()
                            if cfg.im_mode == "legacy":
                                im_grid = build_tactical_influence_map(
                                    bundle.observation, grid_size=cfg.im_size, channels=cfg.im_channels
                                )
                                im_t = torch.from_numpy(im_grid.tensor).unsqueeze(0).to(device)
                                epack = (
                                    extract_entity_pack(
                                        bundle.observation, bundle.agent_tags,
                                        max_entities=max_entities, grid_size=cfg.im_size, grid_meta=im_grid,
                                    ) if needs_entity else None
                                )
                                im_4ch_np = im_grid.tensor.copy()
                            else:
                                epack = extract_entity_pack(
                                    bundle.observation, bundle.agent_tags,
                                    max_entities=max_entities, grid_size=cfg.im_size,
                                )
                                im_grid = epack.grid_meta
                                im_t = None

                            ef_t = torch.from_numpy(epack.entity_feats).unsqueeze(0).to(device) if epack is not None else None
                            em_t = torch.from_numpy(epack.entity_mask).unsqueeze(0).to(device) if epack is not None else None
                            has_gate_param = "engage_gate" in inspect.signature(policy.encode_upper).parameters
                            if getattr(cfg, "im_engage_gate", False) and compute_unit_engagement_gates is not None and has_gate_param:
                                g_val, _ = compute_unit_engagement_gates(
                                    bundle.observation, bundle.agent_tags,
                                    mode=cfg.im_gate_mode, r_on=cfg.im_gate_r_on, r_off=cfg.im_gate_r_off,
                                    on_margin=cfg.im_gate_on_margin, off_margin=cfg.im_gate_off_margin,
                                    melee_floor=cfg.im_gate_melee_floor,
                                )
                                cached_gate_t = torch.tensor([g_val], dtype=torch.float32, device=device)
                            else:
                                cached_gate_t = None

                            # Also capture exact 4-channel ATIF tensor if learnable/analytical
                            if policy.abstractor.atif is not None and ef_t is not None and em_t is not None:
                                im_atif_t, _, eng_atif_t = policy.abstractor.atif(ef_t, em_t)
                                im_4ch_np = im_atif_t[0].cpu().numpy()
                                eng_8x8_np = eng_atif_t[0, 0].cpu().numpy()

                            enc_kw = dict(entity_feats=ef_t, entity_mask=em_t)
                            if has_gate_param:
                                enc_kw["engage_gate"] = cached_gate_t
                            abs_out = policy.encode_upper(im_t, **enc_kw)
                            gstate_t = torch.from_numpy(bundle.global_state).unsqueeze(0).to(device)
                            v_upper = float(policy.value_upper(abs_out.z_quant, gstate_t).item())

                            alive_count = torch.tensor([len(bundle.observation.friendly)], dtype=torch.long, device=device)
                            gran_idx, _, _ = policy.sample_granularity(abs_out.z_quant, alive_count, deterministic=True)
                            requested_clusters = int(gran_idx.item()) + 1
                            assign = clusterer.assign(
                                bundle.observation, bundle.agent_tags, im_grid,
                                requested_clusters=requested_clusters, recluster=True,
                            )
                            c_feats_t = torch.from_numpy(assign.cluster_feats).unsqueeze(0).to(device)
                            c_coords_t = torch.from_numpy(assign.cluster_norm_coords).unsqueeze(0).to(device)
                            c_mask_t = torch.from_numpy(assign.cluster_mask).unsqueeze(0).to(device)

                            # Extract spatial cross-attention counterfactual WITH vs WITHOUT engage log-bias
                            attn_info = extract_cross_attention_maps(
                                policy, abs_out.spatial_feat, c_feats_t, c_mask_t, abs_out.engage_8x8
                            )

                            fuse_kw = dict(engage_8x8=abs_out.engage_8x8)
                            if "engage_gate" in inspect.signature(policy.fuse_cluster_features).parameters:
                                fuse_kw["engage_gate"] = cached_gate_t
                            fused_cf = policy.fuse_cluster_features(
                                abs_out.spatial_feat, c_feats_t, c_coords_t, c_mask_t, **fuse_kw
                            )
                            g_out = policy.guidance_head.sample(abs_out.z_quant, fused_cf, c_mask_t, deterministic=True)
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            enc_ms = (perf_counter() - t0) * 1000.0

                            cached_spatial = abs_out.spatial_feat
                            cached_engage = abs_out.engage_8x8
                            cached_local_fields = abs_out.local_fields_5ch
                            cached_grid_meta = im_grid
                            cached_guidance = g_out.cluster_guidance
                            cached_skill_ids = (
                                g_out.aux_info["skill_ids"][0].cpu().numpy()
                                if "skill_ids" in g_out.aux_info else None
                            )
                            cached_unit_to_cluster = assign.unit_to_cluster.copy()

                            # Compute dist_min to assigned prototype
                            pid = int(abs_out.proto_id.item())
                            zc_np = abs_out.z_cont[0].cpu().numpy().astype(np.float32)
                            zq_np = abs_out.z_quant[0].cpu().numpy().astype(np.float32)
                            dist_min = float(np.linalg.norm(zc_np - zq_np))

                            # Pure-XY clustering comparison & slot continuity
                            alive_units = list(bundle.observation.friendly)
                            tag_to_slot = {t: idx for idx, t in enumerate(bundle.agent_tags) if t is not None}
                            ours_labels = [
                                int(assign.unit_to_cluster[tag_to_slot[u.tag]])
                                for u in alive_units if u.tag in tag_to_slot
                            ]
                            ours_units = [u for u in alive_units if u.tag in tag_to_slot]
                            role_pur_ours = role_nmi_ours = float("nan")
                            role_pur_xy = role_nmi_xy = float("nan")
                            slot_stab_ours = slot_stab_xy_raw = float("nan")
                            xy_labels_for_snap = None

                            if len(ours_units) >= 2 and assign.num_clusters >= 2:
                                role_pur_ours, role_nmi_ours = compute_role_purity_and_nmi(ours_units, ours_labels)
                                # Run exact same-k pure-XY Lloyd
                                all_u = bundle.observation.friendly + bundle.observation.enemy
                                bcx = float(np.mean([u.x for u in all_u]))
                                bcy = float(np.mean([u.y for u in all_u]))
                                wxy = np.array([[u.x, u.y] for u in ours_units], dtype=np.float32)
                                span = max(float(wxy[:, 0].max() - wxy[:, 0].min()), float(wxy[:, 1].max() - wxy[:, 1].min()), 4.0)
                                xy_feats = xy_clusterer._unit_cluster_features(ours_units, bcx, bcy, span)
                                xy_raw_lbl = xy_clusterer._run_lloyd(xy_feats, assign.num_clusters, None, wxy)
                                xy_labels_for_snap = [int(v) for v in xy_raw_lbl]
                                role_pur_xy, role_nmi_xy = compute_role_purity_and_nmi(ours_units, xy_labels_for_snap)

                                cur_xy_raw_map = {u.tag: int(l) for u, l in zip(ours_units, xy_labels_for_snap)}
                                if prev_xy_raw_map is not None:
                                    common = [u.tag for u in ours_units if u.tag in prev_xy_raw_map]
                                    if common:
                                        slot_stab_xy_raw = float(np.mean([1.0 if cur_xy_raw_map[t] == prev_xy_raw_map[t] else 0.0 for t in common]))
                                prev_xy_raw_map = cur_xy_raw_map
                            else:
                                prev_xy_raw_map = None

                            cur_ours_map = {u.tag: int(l) for u, l in zip(ours_units, ours_labels)}
                            if prev_ours_map is not None and len(ours_units) >= 2:
                                common = [u.tag for u in ours_units if u.tag in prev_ours_map]
                                if common:
                                    slot_stab_ours = float(np.mean([1.0 if cur_ours_map[t] == prev_ours_map[t] else 0.0 for t in common]))
                            prev_ours_map = cur_ours_map

                            bf = extract_battlefield_features(
                                bundle.observation, im_4ch_np, eng_8x8_np,
                                epack.agent_norm_coords if epack is not None else None,
                                bundle.agent_tags,
                            )
                            active_skills = []
                            if cached_skill_ids is not None:
                                for sl in range(policy.max_clusters):
                                    if assign.cluster_mask[sl] > 0.5:
                                        active_skills.append(int(cached_skill_ids[sl]))

                            rec = {
                                "ep_id": ep_id,
                                "layout": layout.id if layout is not None else "default",
                                "opponent": opponent,
                                "outcome": "",  # filled at ep end
                                "step_idx": step_idx,
                                "ep_len": 0,
                                "ep_progress": 0.0,
                                "proto_id": pid,
                                "dist_min": round(dist_min, 5),
                                "V_upper": round(v_upper, 4),
                                "R_macro": 0.0,
                                "R_ep_rem": 0.0,
                                "M_req": int(requested_clusters),
                                "M_actual": int(assign.num_clusters),
                                "active_skills": active_skills,
                                "encode_ms": round(enc_ms, 3),
                                "role_pur_ours": None if math.isnan(role_pur_ours) else round(role_pur_ours, 4),
                                "role_pur_xy": None if math.isnan(role_pur_xy) else round(role_pur_xy, 4),
                                "role_nmi_ours": None if math.isnan(role_nmi_ours) else round(role_nmi_ours, 4),
                                "role_nmi_xy": None if math.isnan(role_nmi_xy) else round(role_nmi_xy, 4),
                                "slot_stab_ours": None if math.isnan(slot_stab_ours) else round(slot_stab_ours, 4),
                                "slot_stab_xy_raw": None if math.isnan(slot_stab_xy_raw) else round(slot_stab_xy_raw, 4),
                                **bf,
                            }
                            if attn_info is not None:
                                rec.update({
                                    "attn_ent_with": round(attn_info["ent_with"], 5),
                                    "attn_ent_no": round(attn_info["ent_no"], 5),
                                    "attn_top25_with": round(attn_info["top25_mass_with"], 5),
                                    "attn_top25_no": round(attn_info["top25_mass_no"], 5),
                                    "attn_corr_with": round(attn_info["corr_with"], 5),
                                    "attn_corr_no": round(attn_info["corr_no"], 5),
                                    "engage_scale": round(attn_info["engage_scale"], 5),
                                })

                            ep_macro_indices.append(len(macro_records))
                            ep_macro_steps.append(step_idx)
                            macro_records.append(rec)
                            z_cont_list.append(zc_np)
                        else:
                            if cfg.im_mode == "legacy":
                                im_grid = build_tactical_influence_map(
                                    bundle.observation, grid_size=cfg.im_size, channels=cfg.im_channels
                                )
                            else:
                                im_grid = cached_grid_meta
                            epack = (
                                extract_entity_pack(
                                    bundle.observation, bundle.agent_tags,
                                    max_entities=max_entities, grid_size=cfg.im_size, grid_meta=im_grid,
                                ) if policy.use_local_im else None
                            )
                            assign = clusterer.assign(
                                bundle.observation, bundle.agent_tags, im_grid,
                                requested_clusters=requested_clusters, recluster=False,
                            )
                            c_feats_t = torch.from_numpy(assign.cluster_feats).unsqueeze(0).to(device)
                            c_coords_t = torch.from_numpy(assign.cluster_norm_coords).unsqueeze(0).to(device)
                            c_mask_t = torch.from_numpy(assign.cluster_mask).unsqueeze(0).to(device)
                            fuse_kw2 = dict(engage_8x8=cached_engage)
                            if "engage_gate" in inspect.signature(policy.fuse_cluster_features).parameters:
                                fuse_kw2["engage_gate"] = cached_gate_t
                            fused_cf = policy.fuse_cluster_features(
                                cached_spatial, c_feats_t, c_coords_t, c_mask_t, **fuse_kw2
                            )
                            cached_unit_to_cluster = assign.unit_to_cluster.copy()

                        u_im_local_t = None
                        if policy.use_local_im and epack is not None and cached_local_fields is not None:
                            u_coords_t = torch.from_numpy(epack.agent_norm_coords).unsqueeze(0).to(device)
                            u_alive_t = torch.from_numpy((assign.unit_to_cluster >= 0).astype(np.float32)).unsqueeze(0).to(device)
                            u_im_local_t = policy.sample_unit_local_im(cached_local_fields, u_coords_t, u_alive_t)

                        u_obs_t = torch.from_numpy(bundle.unit_obs).unsqueeze(0).to(device)
                        u_extra_t = torch.from_numpy(bundle.unit_extra).unsqueeze(0).to(device)
                        u_rel_t = torch.from_numpy(assign.unit_rel_cluster).unsqueeze(0).to(device)
                        u_tc_t = torch.from_numpy(assign.unit_to_cluster).unsqueeze(0).to(device)
                        avail_t = torch.from_numpy(bundle.avail_actions).unsqueeze(0).to(device)
                        gstate_t = torch.from_numpy(bundle.global_state).unsqueeze(0).to(device)

                        rnn_in_np = rnn_hidden[0].cpu().numpy().copy() if (is_macro and save_replay and len(replay_frames) < 64 and step_idx >= 8 and step_idx % 8 == 0) else None

                        u_cf, u_gd = policy.gather_unit_cluster_tensors(fused_cf, cached_guidance, u_tc_t)
                        logits_t, rnn_hidden_next = policy.lower_actor(
                            u_obs_t, u_extra_t, u_rel_t, u_cf, u_gd, rnn_hidden, avail_t,
                            unit_im_local=u_im_local_t,
                        )
                        actions_t = logits_t.argmax(dim=-1)
                        actions_list = actions_t[0].cpu().tolist()
                        rnn_hidden = rnn_hidden_next

                        # Save cross-platform replay frame
                        if rnn_in_np is not None and ef_t is not None and em_t is not None:
                            replay_frames.append({
                                "ep_id": ep_id,
                                "step_idx": step_idx,
                                "opponent": opponent,
                                "entity_feats": epack.entity_feats.astype(np.float32),
                                "entity_mask": epack.entity_mask.astype(np.float32),
                                "agent_norm_coords": epack.agent_norm_coords.astype(np.float32),
                                "cluster_feats": assign.cluster_feats.astype(np.float32),
                                "cluster_norm_coords": assign.cluster_norm_coords.astype(np.float32),
                                "cluster_mask": assign.cluster_mask.astype(np.float32),
                                "unit_to_cluster": assign.unit_to_cluster.astype(np.int64),
                                "unit_rel_cluster": assign.unit_rel_cluster.astype(np.float32),
                                "unit_obs": bundle.unit_obs.astype(np.float32),
                                "unit_extra": bundle.unit_extra.astype(np.float32),
                                "global_state": bundle.global_state.astype(np.float32),
                                "avail_actions": bundle.avail_actions.astype(np.float32),
                                "rnn_hidden": rnn_in_np.astype(np.float32),
                                "alive_count": int(len(bundle.observation.friendly)),
                                # Linux reference outputs:
                                "ref_proto_id": int(abs_out.proto_id.item()),
                                "ref_z_cont": abs_out.z_cont[0].cpu().numpy().astype(np.float32),
                                "ref_im_4ch": im_4ch_np.astype(np.float32) if im_4ch_np is not None else np.zeros((1, 1, 1), dtype=np.float32),
                                "ref_gran_idx": int(gran_idx.item()),
                                "ref_skill_ids": cached_skill_ids.astype(np.int64) if cached_skill_ids is not None else np.zeros((policy.max_clusters,), dtype=np.int64),
                                "ref_actions": np.array(actions_list, dtype=np.int64),
                                "ref_logits": logits_t[0].cpu().numpy().astype(np.float32),
                                "ref_v_upper": float(v_upper),
                                "ref_encode_ms": float(enc_ms),
                            })

                        # Save top-exemplar candidate for this prototype
                        if is_macro and len(bundle.observation.friendly) >= 3 and len(bundle.observation.enemy) >= 2:
                            pid_cur = macro_records[-1]["proto_id"]
                            d_cur = macro_records[-1]["dist_min"]
                            pool = proto_exemplars[pid_cur]
                            # Keep up to 6 closest exemplars per prototype, preferring distinct opponents
                            same_opp_idx = [i for i, item in enumerate(pool) if item[1] == opponent]
                            should_store = False
                            if same_opp_idx:
                                if d_cur < pool[same_opp_idx[0]][0]:
                                    pool.pop(same_opp_idx[0])
                                    should_store = True
                            elif len(pool) < 6 or d_cur < max(item[0] for item in pool):
                                should_store = True
                            if should_store:
                                snap = serialize_units(
                                    bundle.observation, bundle.agent_tags, assign.unit_to_cluster,
                                    cached_skill_ids, actions_list, im_grid,
                                )
                                snap.update({
                                    "ep_id": ep_id, "step_idx": step_idx, "opponent": opponent,
                                    "layout": layout.id if layout is not None else "default",
                                    "proto_id": pid_cur, "dist_min": round(d_cur, 5),
                                    "V_upper": macro_records[-1]["V_upper"],
                                    "M_actual": macro_records[-1]["M_actual"],
                                    "d_min": macro_records[-1]["d_min"],
                                    "hp_margin": macro_records[-1]["hp_margin"],
                                    "ally_hp_ratio": macro_records[-1]["ally_hp_ratio"],
                                    "enemy_hp_ratio": macro_records[-1]["enemy_hp_ratio"],
                                })
                                pool.append((
                                    d_cur, opponent, snap,
                                    im_4ch_np.copy() if im_4ch_np is not None else None,
                                    eng_8x8_np.copy() if eng_8x8_np is not None else None,
                                    attn_info["map_with_8x8"].copy() if attn_info is not None else None,
                                    attn_info["map_no_8x8"].copy() if attn_info is not None else None,
                                ))
                                pool.sort(key=lambda x: x[0])
                                if len(pool) > 6:
                                    pool.pop()

                            # Also capture high-contrast heterogeneous clustering + attention showcase frames
                            if (
                                len(clustering_exemplars) < 12
                                and assign.num_clusters >= 3
                                and xy_labels_for_snap is not None
                                and not math.isnan(role_pur_ours)
                                and not math.isnan(role_pur_xy)
                                and (role_pur_ours - role_pur_xy >= 0.15)
                                and attn_info is not None
                                and macro_records[-1]["engage_max"] > 0.15
                            ):
                                csnap = serialize_units(
                                    bundle.observation, bundle.agent_tags, assign.unit_to_cluster,
                                    cached_skill_ids, actions_list, im_grid,
                                )
                                # Attach xy cluster label to each ally
                                tag_to_xy = {u.tag: l for u, l in zip(ours_units, xy_labels_for_snap)}
                                for a in csnap["allies"]:
                                    a["xy_cluster"] = int(tag_to_xy.get(a["tag"], -1))
                                csnap.update({
                                    "ep_id": ep_id, "step_idx": step_idx, "opponent": opponent,
                                    "role_pur_ours": round(role_pur_ours, 4),
                                    "role_pur_xy": round(role_pur_xy, 4),
                                    "attn_top25_with": round(attn_info["top25_mass_with"], 4),
                                    "attn_top25_no": round(attn_info["top25_mass_no"], 4),
                                    "attn_ent_with": round(attn_info["ent_with"], 4),
                                    "attn_ent_no": round(attn_info["ent_no"], 4),
                                    "im_4ch": im_4ch_np.copy() if im_4ch_np is not None else None,
                                    "engage_8x8": eng_8x8_np.copy() if eng_8x8_np is not None else None,
                                    "attn_with": attn_info["map_with_8x8"].copy(),
                                    "attn_no": attn_info["map_no_8x8"].copy(),
                                })
                                clustering_exemplars.append(csnap)

                        # Snapshot pre-step obs for displacement & skill behavioral profiling
                        prev_obs = bundle.observation
                        prev_tags = bundle.agent_tags
                        prev_avail = bundle.avail_actions
                        prev_local_im = u_im_local_t[0].cpu().numpy() if u_im_local_t is not None else None

                        bundle = env.step_unit_actions(actions_list)
                        ep_step_rewards.append(float(bundle.reward))

                        # Update skill behavior profile using actual actions & displacements
                        if cached_skill_ids is not None:
                            prev_f_by_tag = {u.tag: u for u in prev_obs.friendly}
                            next_f_by_tag = {u.tag: u for u in bundle.observation.friendly}
                            enemies_prev = prev_obs.enemy
                            for i, tag in enumerate(prev_tags):
                                if tag is None or tag not in prev_f_by_tag:
                                    continue
                                c_sl = int(cached_unit_to_cluster[i])
                                if c_sl < 0 or c_sl >= len(cached_skill_ids):
                                    continue
                                sk = int(cached_skill_ids[c_sl])
                                u_prev = prev_f_by_tag[tag]
                                role = classify_unit_role(u_prev)
                                st = skill_beh[(sk, role)]
                                st["n_steps"] += 1
                                a = int(actions_list[i])
                                if a >= 6:
                                    st["attack"] += 1
                                    # Focus-fire check for non-medivac attacking enemy slot (a - 6)
                                    if (not u_prev.is_medivac) and enemies_prev:
                                        # Check legal attackable enemy slots
                                        legal_targets = [j for j in range(6, prev_avail.shape[1]) if prev_avail[i, j] > 0.5]
                                        if len(legal_targets) >= 2 and (a - 6) < len(enemies_prev):
                                            # Map enemy slots safely if lengths match
                                            if len(enemies_prev) == env.n_enemies:
                                                hps_leg = [enemies_prev[j - 6].effective_health for j in legal_targets if (j - 6) < len(enemies_prev)]
                                                if hps_leg:
                                                    chosen_hp = enemies_prev[a - 6].effective_health
                                                    st["focus_low_hp_n"] += 1
                                                    if chosen_hp <= min(hps_leg) + 1e-3:
                                                        st["focus_low_hp_hits"] += 1
                                elif 2 <= a <= 5:
                                    st["move"] += 1
                                    if tag in next_f_by_tag:
                                        u_next = next_f_by_tag[tag]
                                        dx = float(u_next.x - u_prev.x)
                                        dy = float(u_next.y - u_prev.y)
                                        norm_d = math.hypot(dx, dy)
                                        if norm_d > 0.05 and enemies_prev:
                                            # Vector to nearest enemy
                                            dists = [math.hypot(e.x - u_prev.x, e.y - u_prev.y) for e in enemies_prev]
                                            ne = enemies_prev[int(np.argmin(dists))]
                                            ex_d, ey_d = float(ne.x - u_prev.x), float(ne.y - u_prev.y)
                                            norm_e = math.hypot(ex_d, ey_d)
                                            if norm_e > 1e-4:
                                                st["advance_cos_sum"] += (dx * ex_d + dy * ey_d) / (norm_d * norm_e)
                                                st["advance_cos_n"] += 1
                                            # Alignment with ATIF balance gradient (grad_x, -grad_y in world coords)
                                            if prev_local_im is not None and prev_local_im.shape[1] >= 5:
                                                gx_b = float(prev_local_im[i, 3])
                                                gy_b = float(-prev_local_im[i, 4])
                                                norm_g = math.hypot(gx_b, gy_b)
                                                if norm_g > 1e-4:
                                                    st["grad_b_cos_sum"] += (dx * gx_b + dy * gy_b) / (norm_d * norm_g)
                                                    st["grad_b_cos_n"] += 1
                                else:
                                    st["stop"] += 1

                        step_idx += 1

                    # Backfill episode outcome, progress, R_macro (4-step), and R_ep_rem
                    audit = env.episode_details(first_obs, bundle.observation, bundle.info)
                    ep_len = max(step_idx, 1)
                    gamma = float(cfg.gamma)
                    # Discounted return-to-go from every atomic step
                    rtg = np.zeros(len(ep_step_rewards), dtype=np.float64)
                    acc = 0.0
                    for t_i in range(len(ep_step_rewards) - 1, -1, -1):
                        acc = ep_step_rewards[t_i] + gamma * acc
                        rtg[t_i] = acc

                    for m_rec_idx, m_step in zip(ep_macro_indices, ep_macro_steps):
                        # 4-step discounted macro return
                        r_mac = 0.0
                        g_pow = 1.0
                        for k_i in range(cfg.macro_interval):
                            if m_step + k_i < len(ep_step_rewards):
                                r_mac += g_pow * ep_step_rewards[m_step + k_i]
                                g_pow *= gamma
                        r_rem = float(rtg[m_step]) if m_step < len(rtg) else 0.0
                        macro_records[m_rec_idx]["outcome"] = audit["outcome"]
                        macro_records[m_rec_idx]["ep_len"] = ep_len
                        macro_records[m_rec_idx]["ep_progress"] = round(float(m_step / ep_len), 4)
                        macro_records[m_rec_idx]["R_macro"] = round(float(r_mac), 5)
                        macro_records[m_rec_idx]["R_ep_rem"] = round(float(r_rem), 5)

                    episode_summaries.append({
                        "ep_id": ep_id,
                        "layout": layout.id if layout is not None else "default",
                        "opponent": opponent,
                        "repeat": rep,
                        **audit,
                        "total_reward": round(float(sum(ep_step_rewards)), 4),
                    })
                    ep_id += 1
    finally:
        env.close()

    fp_after = policy_state_fingerprint(policy)
    assert fp_before == fp_after, "Policy mutated during frozen probe!"

    # Pack outputs
    arm_out = out_dir / arm_id
    arm_out.mkdir(parents=True, exist_ok=True)

    # Save macro records & z_cont
    z_cont_arr = np.stack(z_cont_list, axis=0) if z_cont_list else np.zeros((0, cfg.proto_dim), dtype=np.float32)
    np.savez_compressed(arm_out / "z_cont.npz", z_cont=z_cont_arr)

    # Select top 10 most frequent prototypes and save their exemplars cleanly
    proto_counts = Counter(r["proto_id"] for r in macro_records)
    top_protos = [pid for pid, _ in proto_counts.most_common(10)]
    exemplars_meta = {}
    exemplars_arrays = {}
    for pid in top_protos:
        items = proto_exemplars.get(pid, [])[:4]
        exemplars_meta[str(pid)] = []
        for idx, (_, opp, snap, im4, eng8, aw, an) in enumerate(items):
            key_prefix = f"p{pid}_ex{idx}"
            exemplars_meta[str(pid)].append({"key": key_prefix, **snap})
            if im4 is not None:
                exemplars_arrays[f"{key_prefix}_im4"] = im4.astype(np.float32)
            if eng8 is not None:
                exemplars_arrays[f"{key_prefix}_eng8"] = eng8.astype(np.float32)
            if aw is not None:
                exemplars_arrays[f"{key_prefix}_attnw"] = aw.astype(np.float32)
            if an is not None:
                exemplars_arrays[f"{key_prefix}_attnn"] = an.astype(np.float32)

    # Save clustering exemplars
    clust_meta = []
    for idx, csnap in enumerate(clustering_exemplars[:6]):
        c_out = {k: v for k, v in csnap.items() if k not in ("im_4ch", "engage_8x8", "attn_with", "attn_no")}
        c_out["key"] = f"clust_{idx}"
        clust_meta.append(c_out)
        if csnap["im_4ch"] is not None:
            exemplars_arrays[f"clust_{idx}_im4"] = csnap["im_4ch"].astype(np.float32)
        if csnap["engage_8x8"] is not None:
            exemplars_arrays[f"clust_{idx}_eng8"] = csnap["engage_8x8"].astype(np.float32)
        exemplars_arrays[f"clust_{idx}_attnw"] = csnap["attn_with"].astype(np.float32)
        exemplars_arrays[f"clust_{idx}_attnn"] = csnap["attn_no"].astype(np.float32)

    if exemplars_arrays:
        np.savez_compressed(arm_out / "exemplar_grids.npz", **exemplars_arrays)

    # Save cross-platform replay pack
    if save_replay and replay_frames:
        rpack = {}
        for k in replay_frames[0].keys():
            if k in ("ep_id", "step_idx", "opponent", "alive_count", "ref_proto_id", "ref_gran_idx", "ref_v_upper", "ref_encode_ms"):
                rpack[k] = np.array([fr[k] for fr in replay_frames])
            else:
                rpack[k] = np.stack([fr[k] for fr in replay_frames], axis=0)
        np.savez_compressed(arm_out / "replay_frames.npz", **rpack)

    # Format skill behavior table
    skill_beh_out = {}
    for (sk, role), d in sorted(skill_beh.items()):
        n = max(d["n_steps"], 1)
        skill_beh_out[f"s{sk}__{role}"] = {
            "skill_id": sk,
            "role": role,
            "n_steps": d["n_steps"],
            "attack_rate": round(d["attack"] / n, 4),
            "move_rate": round(d["move"] / n, 4),
            "stop_rate": round(d["stop"] / n, 4),
            "advance_cos": round(d["advance_cos_sum"] / d["advance_cos_n"], 4) if d["advance_cos_n"] > 0 else None,
            "advance_cos_n": d["advance_cos_n"],
            "grad_b_cos": round(d["grad_b_cos_sum"] / d["grad_b_cos_n"], 4) if d["grad_b_cos_n"] > 0 else None,
            "grad_b_cos_n": d["grad_b_cos_n"],
            "focus_low_hp_rate": round(d["focus_low_hp_hits"] / d["focus_low_hp_n"], 4) if d["focus_low_hp_n"] > 0 else None,
            "focus_low_hp_n": d["focus_low_hp_n"],
        }

    win_rate = float(np.mean([1.0 if e["outcome"] == "win" else 0.0 for e in episode_summaries]))
    wall_s = perf_counter() - t_start
    result = {
        "arm_id": arm_id,
        "policy_device": str(device),
        "sc2_engine": engine_meta,
        "scenario": cfg.scenario,
        "regime": cfg.regime,
        "seed": cfg.seed,
        "im_mode": cfg.im_mode,
        "use_engage_zone": cfg.use_engage_zone,
        "fingerprint": fp_before,
        "n_episodes": len(episode_summaries),
        "win_rate": round(win_rate, 4),
        "n_macro_steps": len(macro_records),
        "n_replay_frames": len(replay_frames),
        "wall_seconds": round(wall_s, 2),
        "codebook_diagnostics": policy.abstractor.codebook.diagnostics(),
        "episodes": episode_summaries,
        "macro_records": macro_records,
        "proto_exemplars": exemplars_meta,
        "clustering_exemplars": clust_meta,
        "skill_behavior": skill_beh_out,
    }
    with (arm_out / "probe_result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"[DONE] {arm_id}: {len(episode_summaries)} eps, WR={win_rate*100:.1f}%, "
          f"{len(macro_records)} macro steps, {len(replay_frames)} replay frames, {wall_s:.1f}s")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm-id", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--save-replay", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--expect-base-build", type=int, help="Require the base build reported by the live SC2 API")
    args = p.parse_args()
    run_probe_arm(args.arm_id, Path(args.ckpt), Path(args.out_dir), args.repeats, args.save_replay,
                  args.device, args.expect_base_build)


if __name__ == "__main__":
    main()
