"""Two-timescale Semi-MDP PPO trainer for DyIM-CHRL.

Co-trains:
  - Upper online IM-CNN + EMA-VQ dynamic prototype pool (Split/Merge/Prune) +
    granularity head + extensible cluster guidance head + upper centralized critic
    at macro interval tau.
  - Lower cluster-conditioned FiLM GRU-Actor + lower centralized CTDE critic at every
    environment step over native atomic unit actions (zero manual macros).
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from bch.records import json_line, write_json

from .anneal import AdaptiveAnnealController, AnnealSnapshot, fixed_cosine_anneal
from .config import HRLv2Config
from .env_adapter import BaseMicroEnv, StepBundle
from .eval_protocol import evaluate_frozen
from .influence_map import (
    build_tactical_influence_map,
    compute_engagement_gate,
    compute_unit_engagement_gates,
    extract_entity_pack,
)
from .lower_policy import DyIMCHRLPolicy
from .tactical_cluster import TacticalClusterer


@dataclass
class LowerStepRecord:
    unit_obs: np.ndarray            # [N, obs_dim]
    unit_extra: np.ndarray          # [N, 4]
    unit_rel_cluster: np.ndarray    # [N, 2]
    unit_cluster_feat: np.ndarray   # [N, D_fc]
    unit_guidance: np.ndarray       # [N, D_g]
    rnn_hidden: np.ndarray          # [N, H]
    avail_actions: np.ndarray       # [N, A]
    global_state: np.ndarray        # [state_dim]
    actions: np.ndarray             # [N] int64
    log_probs: np.ndarray           # [N] float32
    values: np.ndarray              # [N] float32
    alive_mask: np.ndarray          # [N] float32
    reward: float
    done: bool
    next_values: np.ndarray         # [N] float32 (0 if done else bootstrap)
    unit_im_local: Optional[np.ndarray] = None  # [N, 5] optional local ATIF field/grad


@dataclass
class UpperMacroRecord:
    im_grid: Optional[np.ndarray]   # [C, H, W] for legacy mode; None for ATIF/none modes
    global_state: np.ndarray        # [state_dim]
    alive_count: int
    gran_idx: int
    cluster_feats: np.ndarray       # [M_max, D_c]
    cluster_norm_coords: np.ndarray # [M_max, 2]
    cluster_mask: np.ndarray        # [M_max]
    raw_guidance: np.ndarray        # [M_max] or [M_max, D_g]
    old_log_prob: float             # log p(gran) + log p(guidance)
    old_value: float
    macro_return: float             # discounted sum over tau steps
    span: int                       # actual number of micro steps executed in this macro option
    done: bool
    next_value: float               # V_high at next macro state (0 if done)
    entity_feats: Optional[np.ndarray] = None  # [U_max, 11] for ATIF / Unit-Set fusion
    entity_mask: Optional[np.ndarray] = None   # [U_max]
    engage_gate: float = 1.0                   # [0, 1] engagement-gated IM weight


def _compute_lower_gae(
    records: List[LowerStepRecord],
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-agent GAE over collected lower steps; returns (advantages [T, N], returns [T, N])."""
    t_len = len(records)
    n_agents = records[0].actions.shape[0]
    adv = np.zeros((t_len, n_agents), dtype=np.float32)
    last_gae = np.zeros((n_agents,), dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        rec = records[t]
        non_term = 0.0 if rec.done else 1.0
        next_v = rec.next_values if (t == t_len - 1 or rec.done) else records[t + 1].values
        delta = rec.reward + gamma * non_term * next_v - rec.values
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        adv[t] = last_gae * rec.alive_mask
    returns = adv + np.stack([r.values for r in records], axis=0)
    return adv, returns


def _compute_upper_gae(
    records: List[UpperMacroRecord],
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Semi-MDP GAE over macro transitions with variable option span; returns (adv, returns, td_errors)."""
    m_len = len(records)
    adv = np.zeros((m_len,), dtype=np.float32)
    td_errors = np.zeros((m_len,), dtype=np.float32)
    last_gae = 0.0
    for i in range(m_len - 1, -1, -1):
        rec = records[i]
        non_term = 0.0 if rec.done else 1.0
        disc = gamma ** max(rec.span, 1)
        next_v = rec.next_value if (i == m_len - 1 or rec.done) else records[i + 1].old_value
        delta = rec.macro_return + disc * non_term * next_v - rec.old_value
        td_errors[i] = delta
        last_gae = delta + disc * gae_lambda * non_term * last_gae
        adv[i] = last_gae
    returns = adv + np.asarray([r.old_value for r in records], dtype=np.float32)
    return adv, returns, td_errors


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_spec)
    if os.environ.get("OMP_NUM_THREADS") == "1":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    return dev


class DyIMCHRLTrainer:
    """End-to-end online trainer with dynamic codebook logging and frozen evaluation."""

    def __init__(
        self,
        cfg: HRLv2Config,
        env: BaseMicroEnv,
        *,
        train_opponents: Sequence[str],
        eval_opponents: Sequence[str],
        out_dir: Path,
        eval_env: Optional[BaseMicroEnv] = None,
    ):
        self.cfg = cfg
        self.env = env
        self.eval_env = eval_env if eval_env is not None else env
        self.train_opponents = tuple(train_opponents)
        self.eval_opponents = tuple(eval_opponents)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.device = resolve_device(cfg.device)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)

        self.policy = DyIMCHRLPolicy(
            cfg,
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            n_actions=env.n_actions,
            n_agents=env.n_agents,
        ).to(self.device)

        self.opt_upper = torch.optim.Adam(self.policy.upper_parameters(), lr=cfg.lr_upper, eps=1e-5)
        self.opt_actor = torch.optim.Adam(self.policy.actor_parameters(), lr=cfg.lr_actor, eps=1e-5)
        self.opt_critic = torch.optim.Adam(self.policy.critic_parameters(), lr=cfg.lr_critic, eps=1e-5)

        self.clusterer = TacticalClusterer(cfg, max_clusters_override=self.policy.max_clusters)
        self.max_entities = env.n_agents + env.n_enemies
        self.needs_entity = (cfg.im_mode != "legacy") or cfg.use_unit_fusion
        self.episode_budget_mode = int(cfg.train_episodes) > 0
        self.total_steps = 0
        self.total_episodes = 0
        self.update_count = 0
        self.learning_curve: List[dict] = []
        self.best_eval_score: float = -1.0
        self.best_eval_summary: Optional[dict] = None
        self._anneal_start_episode: int = 0
        self.annealer = AdaptiveAnnealController(
            enabled=cfg.adaptive_anneal,
            temp_start=cfg.anneal_temp_start,
            temp_end=cfg.anneal_temp_end,
            ent_start_frac=cfg.anneal_entropy_start_frac,
            ent_end_frac=cfg.anneal_entropy_end_frac,
            min_progress=cfg.adaptive_anneal_min_progress,
            force_start_progress=cfg.adaptive_anneal_force_start_progress,
            target_wr=cfg.adaptive_anneal_target_wr,
            collapse_drop=cfg.adaptive_anneal_collapse_drop,
            stale_guard=cfg.adaptive_anneal_stale_guard,
            cool_rate=cfg.adaptive_anneal_cool_rate,
        )
        self.recent_outcomes: deque = deque(maxlen=max(1, int(cfg.rolling_window)))
        self._ep_hist_path = self.out_dir / "episode_history.csv"
        self._frozen_eval_path = self.out_dir / "frozen_eval_500.jsonl"
        if not self._ep_hist_path.exists():
            self._ep_hist_path.write_text(
                "episode,step,outcome,rolling100_win_rate,rolling100_draw_rate,rolling100_stalemate_rate\n",
                encoding="utf-8",
            )

        # Live episode cursor for continuous rollout collection across PPO updates
        self._cur_bundle: Optional[StepBundle] = None
        self._cur_hidden: Optional[torch.Tensor] = None
        self._cur_ep_step = 0
        self._cur_layout_idx = 0
        self._cur_opp_idx = 0
        self._cur_macro_rec: Optional[UpperMacroRecord] = None
        self._cur_spatial: Optional[torch.Tensor] = None
        self._cur_engage: Optional[torch.Tensor] = None
        self._cur_local_fields: Optional[torch.Tensor] = None
        self._cur_grid_meta = None
        self._cur_guidance: Optional[torch.Tensor] = None
        self._cur_gate_t: Optional[torch.Tensor] = None
        self._cur_req_clusters = 1

    def _training_progress(self) -> float:
        if self.episode_budget_mode:
            return min(1.0, float(self.total_episodes) / max(float(self.cfg.train_episodes), 1.0))
        return min(1.0, float(self.total_steps) / max(float(self.cfg.train_steps), 1.0))

    def _anneal_active(self) -> bool:
        return bool(self.cfg.adaptive_anneal or self.cfg.anneal_tail_episodes > 0)

    def _anneal_progress(self) -> float:
        if self.episode_budget_mode:
            span = max(1.0, float(self.cfg.train_episodes - self._anneal_start_episode))
            return min(1.0, max(0.0, float(self.total_episodes - self._anneal_start_episode) / span))
        return self._training_progress()

    def _anneal_snapshot(self, *, update: bool = False) -> AnnealSnapshot:
        if self.cfg.adaptive_anneal:
            if update:
                r = self._rolling_stats()
                return self.annealer.observe(
                    progress=self._anneal_progress(),
                    episodes=self.total_episodes,
                    rolling_wr=r["rolling100_win_rate"],
                    rolling_stale=r["rolling100_stalemate_rate"],
                )
            return self.annealer.current()
        if int(self.cfg.anneal_tail_episodes) > 0 and self.episode_budget_mode:
            return fixed_cosine_anneal(
                total_episodes=self.total_episodes,
                train_episodes=self.cfg.train_episodes,
                anneal_tail_episodes=self.cfg.anneal_tail_episodes,
                temp_start=self.cfg.anneal_temp_start,
                temp_end=self.cfg.anneal_temp_end,
                ent_start_frac=self.cfg.anneal_entropy_start_frac,
                ent_end_frac=self.cfg.anneal_entropy_end_frac,
            )
        return AnnealSnapshot(0.0, 1.0, 1.0, 1.0, 0.0, "off")

    def _anneal_schedule(self) -> Tuple[float, float, float]:
        """Return (cool_progress_in_0_1, temperature, entropy_coef_scale)."""
        snap = self._anneal_snapshot(update=False)
        return float(snap.cool), float(snap.temperature), float(snap.ent_scale)

    def _compute_gates(self, bundle: StepBundle) -> Tuple[float, Optional[np.ndarray]]:
        if not self.cfg.im_engage_gate:
            return 1.0, None
        g_glob, g_units = compute_unit_engagement_gates(
            bundle.observation,
            bundle.agent_tags,
            mode=self.cfg.im_gate_mode,
            r_on=self.cfg.im_gate_r_on,
            r_off=self.cfg.im_gate_r_off,
            on_margin=self.cfg.im_gate_on_margin,
            off_margin=self.cfg.im_gate_off_margin,
            melee_floor=self.cfg.im_gate_melee_floor,
        )
        return g_glob, g_units

    def _rolling_stats(self) -> dict:
        if not self.recent_outcomes:
            return {
                "rolling100_win_rate": None,
                "rolling100_draw_rate": None,
                "rolling100_stalemate_rate": None,
            }
        n = float(len(self.recent_outcomes))
        wins = sum(1 for o in self.recent_outcomes if o == "win")
        stales = sum(1 for o in self.recent_outcomes if o == "stalemate_draw")
        draws = sum(1 for o in self.recent_outcomes if o in ("draw", "timeout", "stalemate_draw"))
        return {
            "rolling100_win_rate": round(wins / n, 4),
            "rolling100_draw_rate": round(draws / n, 4),
            "rolling100_stalemate_rate": round(stales / n, 4),
        }

    def _append_episode_history(self, outcome: str) -> None:
        r = self._rolling_stats()
        with self._ep_hist_path.open("a", encoding="utf-8") as fh:
            fh.write(
                f"{self.total_episodes},{self.total_steps},{outcome},"
                f"{r['rolling100_win_rate']},{r['rolling100_draw_rate']},{r['rolling100_stalemate_rate']}\n"
            )

    def _current_bot_sampling_prob(self) -> Optional[float]:
        """Compute smooth bot-anchored curriculum probability if enabled for multi-opponent pool."""
        if (
            self.cfg.curriculum_warmup_frac <= 0.0
            or "bot" not in self.train_opponents
            or len(self.train_opponents) <= 1
        ):
            return None
        alpha = min(1.0, self._training_progress() / max(float(self.cfg.curriculum_warmup_frac), 1e-6))
        uniform_p = 1.0 / float(len(self.train_opponents))
        start_p = float(np.clip(self.cfg.curriculum_bot_start_prob, uniform_p, 0.98))
        return start_p * (1.0 - alpha) + uniform_p * alpha

    def _sample_train_match(self):
        layout = self.env.train_layouts[int(self.rng.integers(len(self.env.train_layouts)))]
        p_bot = self._current_bot_sampling_prob()
        if p_bot is None:
            opponent = self.train_opponents[int(self.rng.integers(len(self.train_opponents)))]
            return layout, opponent
        non_bot = [o for o in self.train_opponents if o != "bot"]
        if float(self.rng.random()) < p_bot:
            opponent = "bot"
        else:
            opponent = non_bot[int(self.rng.integers(len(non_bot)))]
        return layout, opponent

    def _start_new_episode(self) -> None:
        layout, opponent = self._sample_train_match()
        self.clusterer.reset()
        self._cur_bundle = self.env.reset_round(layout, opponent)
        self._cur_hidden = self.policy.init_lower_hidden(1, self.env.n_agents, self.device)
        self._cur_ep_step = 0
        self._cur_macro_rec = None
        self._cur_spatial = None
        self._cur_engage = None
        self._cur_local_fields = None
        self._cur_grid_meta = None
        self._cur_guidance = None
        self._cur_gate_t = None
        self._cur_req_clusters = 1

    def _prepare_step_inputs(self, bundle: StepBundle, *, is_macro: bool):
        """Build legacy IM tensor and/or EntityPack consistent with cfg.im_mode."""
        if self.cfg.im_mode == "legacy":
            im_grid = build_tactical_influence_map(
                bundle.observation, grid_size=self.cfg.im_size, channels=self.cfg.im_channels
            )
            epack = (
                extract_entity_pack(
                    bundle.observation, bundle.agent_tags,
                    max_entities=self.max_entities, grid_size=self.cfg.im_size, grid_meta=im_grid,
                )
                if self.needs_entity else None
            )
            return im_grid, epack

        if is_macro or self._cur_grid_meta is None:
            epack = extract_entity_pack(
                bundle.observation, bundle.agent_tags,
                max_entities=self.max_entities, grid_size=self.cfg.im_size,
            )
            return epack.grid_meta, epack

        im_grid = self._cur_grid_meta
        epack = (
            extract_entity_pack(
                bundle.observation, bundle.agent_tags,
                max_entities=self.max_entities, grid_size=self.cfg.im_size, grid_meta=im_grid,
            )
            if self.policy.use_local_im else None
        )
        return im_grid, epack

    @torch.no_grad()
    def _collect_rollout(
        self, step_budget: int, *, temperature: float = 1.0
    ) -> Tuple[List[LowerStepRecord], List[UpperMacroRecord], dict]:
        self.policy.eval()
        lower_buf: List[LowerStepRecord] = []
        upper_buf: List[UpperMacroRecord] = []
        ep_wins = 0
        ep_finished = 0

        if self._cur_bundle is None or self._cur_bundle.done:
            self._start_new_episode()

        for _ in range(step_budget):
            if self.episode_budget_mode and self.total_episodes >= self.cfg.train_episodes:
                break
            bundle = self._cur_bundle
            assert bundle is not None and self._cur_hidden is not None
            is_macro = (self._cur_ep_step % self.cfg.macro_interval == 0) or (self._cur_macro_rec is None)
            im_grid, epack = self._prepare_step_inputs(bundle, is_macro=is_macro)

            if is_macro:
                im_t = (
                    torch.from_numpy(im_grid.tensor).unsqueeze(0).to(self.device)
                    if self.cfg.im_mode == "legacy" else None
                )
                ef_t = torch.from_numpy(epack.entity_feats).unsqueeze(0).to(self.device) if epack is not None else None
                em_t = torch.from_numpy(epack.entity_mask).unsqueeze(0).to(self.device) if epack is not None else None
                gstate_t = torch.from_numpy(bundle.global_state).unsqueeze(0).to(self.device)
                g_val, _ = self._compute_gates(bundle)
                self._cur_gate_t = (
                    torch.tensor([g_val], dtype=torch.float32, device=self.device)
                    if self.cfg.im_engage_gate else None
                )
                abs_out = self.policy.encode_upper(
                    im_t, entity_feats=ef_t, entity_mask=em_t, engage_gate=self._cur_gate_t
                )
                v_high = float(self.policy.value_upper(abs_out.z_quant, gstate_t).item())

                # Close previous macro option if one is open in the same episode
                if self._cur_macro_rec is not None:
                    self._cur_macro_rec.next_value = v_high
                    self._cur_macro_rec.done = False
                    upper_buf.append(self._cur_macro_rec)

                alive_n = len(bundle.observation.friendly)
                alive_t = torch.tensor([alive_n], dtype=torch.long, device=self.device)
                gran_idx_t, gran_lp_t, _ = self.policy.sample_granularity(
                    abs_out.z_quant, alive_t, temperature=temperature
                )
                gran_idx = int(gran_idx_t.item())
                self._cur_req_clusters = gran_idx + 1

                assign = self.clusterer.assign(
                    bundle.observation,
                    bundle.agent_tags,
                    im_grid,
                    requested_clusters=self._cur_req_clusters,
                    recluster=True,
                )
                c_feats_t = torch.from_numpy(assign.cluster_feats).unsqueeze(0).to(self.device)
                c_coords_t = torch.from_numpy(assign.cluster_norm_coords).unsqueeze(0).to(self.device)
                c_mask_t = torch.from_numpy(assign.cluster_mask).unsqueeze(0).to(self.device)
                fused_cf = self.policy.fuse_cluster_features(
                    abs_out.spatial_feat, c_feats_t, c_coords_t, c_mask_t,
                    engage_8x8=abs_out.engage_8x8, engage_gate=self._cur_gate_t,
                )
                g_out = self.policy.guidance_head.sample(
                    abs_out.z_quant, fused_cf, c_mask_t, temperature=temperature
                )

                self._cur_spatial = abs_out.spatial_feat
                self._cur_engage = abs_out.engage_8x8
                self._cur_local_fields = abs_out.local_fields_5ch
                self._cur_grid_meta = im_grid
                self._cur_guidance = g_out.cluster_guidance
                self._cur_macro_rec = UpperMacroRecord(
                    im_grid=im_grid.tensor.copy() if self.cfg.im_mode == "legacy" else None,
                    global_state=bundle.global_state.copy(),
                    alive_count=alive_n,
                    gran_idx=gran_idx,
                    cluster_feats=assign.cluster_feats.copy(),
                    cluster_norm_coords=assign.cluster_norm_coords.copy(),
                    cluster_mask=assign.cluster_mask.copy(),
                    raw_guidance=g_out.raw_action[0].detach().cpu().numpy().copy(),
                    old_log_prob=float((gran_lp_t + g_out.log_prob).item()),
                    old_value=v_high,
                    macro_return=0.0,
                    span=0,
                    done=False,
                    next_value=0.0,
                    entity_feats=epack.entity_feats.copy() if epack is not None else None,
                    entity_mask=epack.entity_mask.copy() if epack is not None else None,
                    engage_gate=float(g_val),
                )
            else:
                assign = self.clusterer.assign(
                    bundle.observation,
                    bundle.agent_tags,
                    im_grid,
                    requested_clusters=self._cur_req_clusters,
                    recluster=False,
                )
                c_feats_t = torch.from_numpy(assign.cluster_feats).unsqueeze(0).to(self.device)
                c_coords_t = torch.from_numpy(assign.cluster_norm_coords).unsqueeze(0).to(self.device)
                c_mask_t = torch.from_numpy(assign.cluster_mask).unsqueeze(0).to(self.device)
                fused_cf = self.policy.fuse_cluster_features(
                    self._cur_spatial, c_feats_t, c_coords_t, c_mask_t,
                    engage_8x8=self._cur_engage, engage_gate=self._cur_gate_t,
                )

            # Lower step decision
            u_obs_t = torch.from_numpy(bundle.unit_obs).unsqueeze(0).to(self.device)
            u_ext_t = torch.from_numpy(bundle.unit_extra).unsqueeze(0).to(self.device)
            u_rel_t = torch.from_numpy(assign.unit_rel_cluster).unsqueeze(0).to(self.device)
            u2c_t = torch.from_numpy(assign.unit_to_cluster).unsqueeze(0).to(self.device)
            avail_t = torch.from_numpy(bundle.avail_actions).unsqueeze(0).to(self.device)
            gstate_t = torch.from_numpy(bundle.global_state).unsqueeze(0).to(self.device)

            u_im_local_t = None
            u_im_local_np = None
            if self.policy.use_local_im and self._cur_local_fields is not None and epack is not None:
                ag_coords_t = torch.from_numpy(epack.agent_norm_coords).unsqueeze(0).to(self.device)
                alive_m_t = (u2c_t >= 0).float()
                u_im_local_t = self.policy.sample_unit_local_im(self._cur_local_fields, ag_coords_t, alive_m_t)
                if u_im_local_t is not None:
                    if self.cfg.im_engage_gate:
                        _, g_units_np = self._compute_gates(bundle)
                        if g_units_np is not None:
                            gu_t = torch.from_numpy(g_units_np).to(self.device).view(1, -1, 1)
                            u_im_local_t = u_im_local_t * gu_t
                    u_im_local_np = u_im_local_t[0].cpu().numpy().copy()

            u_cf_t, u_gd_t = self.policy.gather_unit_cluster_tensors(fused_cf, self._cur_guidance, u2c_t)
            h_in_np = self._cur_hidden[0].cpu().numpy().copy()

            actions_t, lp_t, _, val_t, h_next = self.policy.act_lower(
                u_obs_t,
                u_ext_t,
                u_rel_t,
                fused_cf,
                self._cur_guidance,
                u2c_t,
                self._cur_hidden,
                avail_t,
                gstate_t,
                deterministic=False,
                unit_im_local=u_im_local_t,
                temperature=temperature,
            )

            next_bundle = self.env.step_unit_actions(actions_t[0].cpu().tolist())
            intrinsic = self.policy.guidance_head.intrinsic_reward(
                bundle.observation, next_bundle.observation, assign, self._cur_macro_rec.raw_guidance
            )
            step_reward = float(next_bundle.reward) + float(intrinsic)
            alive_mask = (assign.unit_to_cluster >= 0).astype(np.float32)

            # Accumulate macro return
            assert self._cur_macro_rec is not None
            self._cur_macro_rec.macro_return += (self.cfg.gamma ** self._cur_macro_rec.span) * float(next_bundle.reward)
            self._cur_macro_rec.span += 1

            lower_buf.append(
                LowerStepRecord(
                    unit_obs=bundle.unit_obs.copy(),
                    unit_extra=bundle.unit_extra.copy(),
                    unit_rel_cluster=assign.unit_rel_cluster.copy(),
                    unit_cluster_feat=u_cf_t[0].cpu().numpy().copy(),
                    unit_guidance=u_gd_t[0].cpu().numpy().copy(),
                    rnn_hidden=h_in_np,
                    avail_actions=bundle.avail_actions.copy(),
                    global_state=bundle.global_state.copy(),
                    actions=actions_t[0].cpu().numpy().astype(np.int64),
                    log_probs=lp_t[0].cpu().numpy().astype(np.float32),
                    values=val_t[0].cpu().numpy().astype(np.float32),
                    alive_mask=alive_mask,
                    reward=step_reward,
                    done=next_bundle.done,
                    next_values=np.zeros((self.env.n_agents,), dtype=np.float32),
                    unit_im_local=u_im_local_np,
                )
            )

            self.total_steps += 1
            self._cur_ep_step += 1
            self._cur_bundle = next_bundle
            self._cur_hidden = h_next

            if next_bundle.done:
                self._cur_macro_rec.done = True
                self._cur_macro_rec.next_value = 0.0
                upper_buf.append(self._cur_macro_rec)
                self._cur_macro_rec = None
                self.total_episodes += 1
                ep_finished += 1
                if next_bundle.info.get("red_battle_won"):
                    ep_wins += 1
                    outcome = "win"
                elif next_bundle.info.get("blue_battle_won"):
                    outcome = "loss"
                elif next_bundle.info.get("stalemate"):
                    outcome = "stalemate_draw"
                elif next_bundle.observation.friendly and next_bundle.observation.enemy:
                    outcome = "timeout"
                else:
                    outcome = "draw"
                self.recent_outcomes.append(outcome)
                self._append_episode_history(outcome)
                if not (self.episode_budget_mode and self.total_episodes >= self.cfg.train_episodes):
                    self._start_new_episode()

        # Bootstrap last lower & open macro transitions if rollout ended mid-episode
        if lower_buf and not lower_buf[-1].done:
            b = self._cur_bundle
            assert b is not None and self._cur_hidden is not None
            im_grid, epack = self._prepare_step_inputs(b, is_macro=False)
            assign = self.clusterer.assign(
                b.observation,
                b.agent_tags,
                im_grid,
                requested_clusters=self._cur_req_clusters,
                recluster=False,
            )
            c_feats_t = torch.from_numpy(assign.cluster_feats).unsqueeze(0).to(self.device)
            c_coords_t = torch.from_numpy(assign.cluster_norm_coords).unsqueeze(0).to(self.device)
            c_mask_t = torch.from_numpy(assign.cluster_mask).unsqueeze(0).to(self.device)
            fused_cf = self.policy.fuse_cluster_features(
                self._cur_spatial, c_feats_t, c_coords_t, c_mask_t,
                engage_8x8=self._cur_engage, engage_gate=self._cur_gate_t,
            )
            u_obs_t = torch.from_numpy(b.unit_obs).unsqueeze(0).to(self.device)
            u_ext_t = torch.from_numpy(b.unit_extra).unsqueeze(0).to(self.device)
            u_rel_t = torch.from_numpy(assign.unit_rel_cluster).unsqueeze(0).to(self.device)
            u2c_t = torch.from_numpy(assign.unit_to_cluster).unsqueeze(0).to(self.device)
            avail_t = torch.from_numpy(b.avail_actions).unsqueeze(0).to(self.device)
            gstate_t = torch.from_numpy(b.global_state).unsqueeze(0).to(self.device)
            u_im_local_t = None
            if self.policy.use_local_im and self._cur_local_fields is not None and epack is not None:
                ag_coords_t = torch.from_numpy(epack.agent_norm_coords).unsqueeze(0).to(self.device)
                u_im_local_t = self.policy.sample_unit_local_im(
                    self._cur_local_fields, ag_coords_t, (u2c_t >= 0).float()
                )
                if u_im_local_t is not None and self.cfg.im_engage_gate:
                    _, g_units_np = self._compute_gates(b)
                    if g_units_np is not None:
                        u_im_local_t = u_im_local_t * torch.from_numpy(g_units_np).to(self.device).view(1, -1, 1)
            _, _, _, next_v_low, _ = self.policy.act_lower(
                u_obs_t, u_ext_t, u_rel_t, fused_cf, self._cur_guidance, u2c_t,
                self._cur_hidden, avail_t, gstate_t, deterministic=True,
                unit_im_local=u_im_local_t,
            )
            lower_buf[-1].next_values = next_v_low[0].cpu().numpy().astype(np.float32)

        if self._cur_macro_rec is not None and self._cur_macro_rec.span > 0:
            b = self._cur_bundle
            assert b is not None
            im_grid, epack = self._prepare_step_inputs(b, is_macro=True)
            im_t = (
                torch.from_numpy(im_grid.tensor).unsqueeze(0).to(self.device)
                if self.cfg.im_mode == "legacy" else None
            )
            ef_t = torch.from_numpy(epack.entity_feats).unsqueeze(0).to(self.device) if epack is not None else None
            em_t = torch.from_numpy(epack.entity_mask).unsqueeze(0).to(self.device) if epack is not None else None
            gstate_t = torch.from_numpy(b.global_state).unsqueeze(0).to(self.device)
            boot_g_val, _ = self._compute_gates(b)
            boot_gate_t = (
                torch.tensor([boot_g_val], dtype=torch.float32, device=self.device)
                if self.cfg.im_engage_gate else None
            )
            abs_out = self.policy.encode_upper(
                im_t, entity_feats=ef_t, entity_mask=em_t, engage_gate=boot_gate_t
            )
            self._cur_macro_rec.next_value = float(self.policy.value_upper(abs_out.z_quant, gstate_t).item())
            self._cur_macro_rec.done = False
            upper_buf.append(self._cur_macro_rec)
            # Clear open macro record so next rollout starts a clean macro step
            self._cur_macro_rec = None

        stats = {
            "episodes": self.total_episodes,
            "episodes_finished": ep_finished,
            "train_win_rate": (ep_wins / ep_finished) if ep_finished else None,
            **self._rolling_stats(),
            "lower_samples": len(lower_buf),
            "upper_samples": len(upper_buf),
            "curriculum_bot_prob": self._current_bot_sampling_prob(),
            "anneal_temp": round(float(temperature), 4),
        }
        return lower_buf, upper_buf, stats

    def _update_ppo(
        self,
        lower_buf: List[LowerStepRecord],
        upper_buf: List[UpperMacroRecord],
        *,
        temperature: float = 1.0,
        ent_scale: float = 1.0,
    ) -> Tuple[dict, List[dict]]:
        self.policy.train()
        self.update_count += 1
        cfg = self.cfg
        dev = self.device

        # ---------------- 1. Lower Cluster-Conditioned MAPPO Update ----------------
        low_adv, low_ret = _compute_lower_gae(lower_buf, cfg.gamma, cfg.gae_lambda)
        u_obs = torch.from_numpy(np.stack([r.unit_obs for r in lower_buf])).to(dev)
        u_ext = torch.from_numpy(np.stack([r.unit_extra for r in lower_buf])).to(dev)
        u_rel = torch.from_numpy(np.stack([r.unit_rel_cluster for r in lower_buf])).to(dev)
        u_cf = torch.from_numpy(np.stack([r.unit_cluster_feat for r in lower_buf])).to(dev)
        u_gd = torch.from_numpy(np.stack([r.unit_guidance for r in lower_buf])).to(dev)
        u_hid = torch.from_numpy(np.stack([r.rnn_hidden for r in lower_buf])).to(dev)
        u_avail = torch.from_numpy(np.stack([r.avail_actions for r in lower_buf])).to(dev)
        g_state = torch.from_numpy(np.stack([r.global_state for r in lower_buf])).to(dev)
        acts = torch.from_numpy(np.stack([r.actions for r in lower_buf])).to(dev)
        old_lp = torch.from_numpy(np.stack([r.log_probs for r in lower_buf])).to(dev)
        alive = torch.from_numpy(np.stack([r.alive_mask for r in lower_buf])).to(dev)
        adv_t = torch.from_numpy(low_adv).to(dev)
        ret_t = torch.from_numpy(low_ret).to(dev)
        u_im_loc = (
            torch.from_numpy(np.stack([r.unit_im_local for r in lower_buf])).to(dev)
            if (self.policy.use_local_im and lower_buf[0].unit_im_local is not None) else None
        )

        alive_bool = alive > 0.5
        if alive_bool.any():
            a_mean = adv_t[alive_bool].mean()
            a_std = adv_t[alive_bool].std(unbiased=False).clamp_min(1e-6)
            adv_norm = ((adv_t - a_mean) / a_std) * alive
            if self.policy.lower_popart is not None:
                self.policy.lower_popart.update(ret_t[alive_bool])
        else:
            adv_norm = adv_t

        ret_target = (
            self.policy.lower_popart.normalize(ret_t)
            if self.policy.lower_popart is not None else ret_t
        )

        t_len = len(lower_buf)
        mb = min(cfg.minibatch_size, max(1, t_len))
        low_policy_losses, low_value_losses, low_entropies = [], [], []

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(t_len, device=dev)
            for start in range(0, t_len, mb):
                idx = perm[start : start + mb]
                lp, ent, val = self.policy.evaluate_lower(
                    u_obs[idx], u_ext[idx], u_rel[idx], u_cf[idx], u_gd[idx],
                    u_hid[idx], u_avail[idx], g_state[idx], acts[idx],
                    unit_im_local=u_im_loc[idx] if u_im_loc is not None else None,
                    return_raw_values=(self.policy.lower_popart is not None),
                    temperature=temperature,
                )
                mask = alive[idx]
                denom = mask.sum().clamp_min(1.0)
                ratio = torch.exp((lp - old_lp[idx]).clamp(-10.0, 10.0))
                s1 = ratio * adv_norm[idx]
                s2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_norm[idx]
                p_loss = -(torch.minimum(s1, s2) * mask).sum() / denom
                v_loss = (0.5 * (val - ret_target[idx]).pow(2) * mask).sum() / denom
                e_bonus = (ent * mask).sum() / denom
                loss = p_loss + cfg.value_coef * v_loss - (cfg.entropy_coef * ent_scale) * e_bonus

                self.opt_actor.zero_grad(set_to_none=True)
                self.opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.actor_parameters(), cfg.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.policy.critic_parameters(), cfg.max_grad_norm)
                self.opt_actor.step()
                self.opt_critic.step()

                low_policy_losses.append(float(p_loss.item()))
                low_value_losses.append(float(v_loss.item()))
                low_entropies.append(float(e_bonus.item()))

        # ---------------- 2. Upper Online IM-CNN / ATIF + Dynamic VQ + Guidance Update ----------------
        up_policy_losses, up_value_losses, commit_losses, bisim_losses, rpred_losses = [], [], [], [], []
        sm_events: List[dict] = []

        if upper_buf:
            up_adv, up_ret, up_td = _compute_upper_gae(upper_buf, cfg.gamma, cfg.gae_lambda)
            im_b = (
                torch.from_numpy(np.stack([r.im_grid for r in upper_buf])).to(dev)
                if upper_buf[0].im_grid is not None else None
            )
            ef_b = (
                torch.from_numpy(np.stack([r.entity_feats for r in upper_buf])).to(dev)
                if upper_buf[0].entity_feats is not None else None
            )
            em_b = (
                torch.from_numpy(np.stack([r.entity_mask for r in upper_buf])).to(dev)
                if upper_buf[0].entity_mask is not None else None
            )
            gs_b = torch.from_numpy(np.stack([r.global_state for r in upper_buf])).to(dev)
            alive_n_b = torch.tensor([r.alive_count for r in upper_buf], dtype=torch.long, device=dev)
            gran_b = torch.tensor([r.gran_idx for r in upper_buf], dtype=torch.long, device=dev)
            cf_b = torch.from_numpy(np.stack([r.cluster_feats for r in upper_buf])).to(dev)
            cc_b = torch.from_numpy(np.stack([r.cluster_norm_coords for r in upper_buf])).to(dev)
            cm_b = torch.from_numpy(np.stack([r.cluster_mask for r in upper_buf])).to(dev)
            rg_b = torch.from_numpy(np.stack([r.raw_guidance for r in upper_buf])).to(dev)
            old_ulp = torch.tensor([r.old_log_prob for r in upper_buf], dtype=torch.float32, device=dev)
            m_ret_b = torch.tensor([r.macro_return for r in upper_buf], dtype=torch.float32, device=dev)
            next_v_b = torch.tensor([r.next_value for r in upper_buf], dtype=torch.float32, device=dev)
            eg_b = (
                torch.tensor([r.engage_gate for r in upper_buf], dtype=torch.float32, device=dev)
                if cfg.im_engage_gate else None
            )
            u_adv_t = torch.from_numpy(up_adv).to(dev)
            u_ret_t = torch.from_numpy(up_ret).to(dev)
            u_td_t = torch.from_numpy(up_td).to(dev)

            if self.policy.upper_popart is not None:
                self.policy.upper_popart.update(u_ret_t)
                u_ret_target = self.policy.upper_popart.normalize(u_ret_t)
            else:
                u_ret_target = u_ret_t

            # Online warm initialization of the dynamic codebook on the very first batch (zero offline data)
            if not bool(self.policy.abstractor.codebook.initialized.item()):
                with torch.no_grad():
                    z_init, _, _, _, _ = self.policy.abstractor.encode_latent(im_b, ef_b, em_b, engage_gate=eg_b)
                    self.policy.abstractor.codebook.warm_initialize(z_init)

            u_adv_norm = (u_adv_t - u_adv_t.mean()) / u_adv_t.std(unbiased=False).clamp_min(1e-6)
            u_len = len(upper_buf)
            u_mb = min(max(32, cfg.minibatch_size // 2), max(1, u_len))

            for _ in range(cfg.ppo_epochs):
                perm = torch.randperm(u_len, device=dev)
                for start in range(0, u_len, u_mb):
                    idx = perm[start : start + u_mb]
                    eg_mb = eg_b[idx] if eg_b is not None else None
                    abs_out = self.policy.encode_upper(
                        im_b[idx] if im_b is not None else None,
                        entity_feats=ef_b[idx] if ef_b is not None else None,
                        entity_mask=em_b[idx] if em_b is not None else None,
                        engage_gate=eg_mb,
                    )
                    gran_lp, gran_ent = self.policy.evaluate_granularity(
                        abs_out.z_quant, alive_n_b[idx], gran_b[idx], temperature=temperature
                    )
                    fused_cf = self.policy.fuse_cluster_features(
                        abs_out.spatial_feat, cf_b[idx], cc_b[idx], cm_b[idx],
                        engage_8x8=abs_out.engage_8x8, engage_gate=eg_mb,
                    )
                    g_eval = self.policy.guidance_head.evaluate(
                        abs_out.z_quant, fused_cf, cm_b[idx], rg_b[idx], temperature=temperature
                    )
                    new_ulp = gran_lp + g_eval.log_prob
                    ratio = torch.exp((new_ulp - old_ulp[idx]).clamp(-10.0, 10.0))
                    s1 = ratio * u_adv_norm[idx]
                    s2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * u_adv_norm[idx]
                    up_p_loss = -torch.minimum(s1, s2).mean()

                    if self.policy.upper_popart is not None:
                        v_pred = self.policy.value_upper_raw(abs_out.z_quant, gs_b[idx])
                    else:
                        v_pred = self.policy.value_upper(abs_out.z_quant, gs_b[idx])
                    up_v_loss = 0.5 * F.mse_loss(v_pred, u_ret_target[idx])

                    gran_oh = F.one_hot(gran_b[idx], num_classes=self.policy.max_clusters).float()
                    pooled_gd = (g_eval.cluster_guidance * cm_b[idx].unsqueeze(-1)).sum(dim=1) / cm_b[idx].sum(
                        dim=1, keepdim=True
                    ).clamp_min(1.0)
                    rpred_loss, bisim_loss = self.policy.abstractor.auxiliary_losses(
                        abs_out.z_cont, abs_out.z_quant, gran_oh, pooled_gd, m_ret_b[idx], next_v_b[idx]
                    )
                    up_ent = (gran_ent + g_eval.entropy).mean()

                    total_up_loss = (
                        up_p_loss
                        + cfg.value_coef * up_v_loss
                        + cfg.commitment_beta * abs_out.commit_loss
                        + cfg.reward_pred_coef * rpred_loss
                        + cfg.bisim_coef * bisim_loss
                        + cfg.skill_diversity_coef * g_eval.diversity_loss
                        - (cfg.skill_entropy_coef * ent_scale) * up_ent
                    )

                    self.opt_upper.zero_grad(set_to_none=True)
                    self.opt_critic.zero_grad(set_to_none=True)
                    total_up_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.upper_parameters(), cfg.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(self.policy.critic_parameters(), cfg.max_grad_norm)
                    self.opt_upper.step()
                    self.opt_critic.step()

                    up_policy_losses.append(float(up_p_loss.item()))
                    up_value_losses.append(float(up_v_loss.item()))
                    commit_losses.append(float(abs_out.commit_loss.item()))
                    bisim_losses.append(float(bisim_loss.item()))
                    rpred_losses.append(float(rpred_loss.item()))

            # Post-update EMA prototype refresh + TD/return heterogeneity tracking + delayed Split/Merge
            with torch.no_grad():
                abs_all = self.policy.encode_upper(im_b, entity_feats=ef_b, entity_mask=em_b, engage_gate=eg_b)
                v_all = self.policy.value_upper(abs_all.z_quant, gs_b)
                self.policy.abstractor.codebook.observe_online_stats(
                    abs_all.z_cont, abs_all.proto_id, u_td_t, m_ret_b, v_all
                )
                if (
                    self.update_count % cfg.split_merge_every == 0
                    and self._training_progress() >= cfg.split_merge_warmup_frac
                ):
                    sm_events = self.policy.abstractor.codebook.maybe_split_and_merge(self.update_count)

        metrics = {
            "update": self.update_count,
            "steps": self.total_steps,
            "episodes": self.total_episodes,
            "low_policy_loss": round(float(np.mean(low_policy_losses)), 5) if low_policy_losses else 0.0,
            "low_value_loss": round(float(np.mean(low_value_losses)), 5) if low_value_losses else 0.0,
            "low_entropy": round(float(np.mean(low_entropies)), 4) if low_entropies else 0.0,
            "up_policy_loss": round(float(np.mean(up_policy_losses)), 5) if up_policy_losses else 0.0,
            "up_value_loss": round(float(np.mean(up_value_losses)), 5) if up_value_losses else 0.0,
            "commit_loss": round(float(np.mean(commit_losses)), 5) if commit_losses else 0.0,
            "bisim_loss": round(float(np.mean(bisim_losses)), 5) if bisim_losses else 0.0,
            "reward_pred_loss": round(float(np.mean(rpred_losses)), 5) if rpred_losses else 0.0,
            "anneal_temp": round(float(temperature), 4),
            "anneal_ent_scale": round(float(ent_scale), 4),
            **self.policy.abstractor.codebook.diagnostics(),
            "split_merge_events": sm_events,
        }
        return metrics, sm_events

    def save_checkpoint(self, path: Path) -> None:
        torch.save({
            "format": "dyim-chrl-v3" if self.cfg.im_mode != "legacy" else "dyim-chrl-v2",
            "config": self.cfg.to_dict(),
            "n_agents": self.env.n_agents,
            "obs_dim": self.env.obs_dim,
            "state_dim": self.env.state_dim,
            "n_actions": self.env.n_actions,
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
            "update_count": self.update_count,
            "policy_state_dict": self.policy.state_dict(),
            "opt_upper_state_dict": self.opt_upper.state_dict(),
            "opt_actor_state_dict": self.opt_actor.state_dict(),
            "opt_critic_state_dict": self.opt_critic.state_dict(),
            "learning_curve": self.learning_curve,
            "annealer_state": self.annealer.state_dict() if self.cfg.adaptive_anneal else None,
            "anneal_start_episode": self._anneal_start_episode,
            "best_eval_score": self.best_eval_score,
        }, path)

    def _primary_eval_score(self, summary: dict) -> float:
        if self.cfg.is_legacy_mm() or self.cfg.regime == "fixed-bot":
            val = summary.get("bot_win_rate")
            return float(val) if val is not None else float(summary.get("all9_win_rate", 0.0))
        return float(summary.get("all9_win_rate", 0.0))

    def _maybe_save_best(self, summary: dict) -> None:
        if not self.cfg.save_best_checkpoint:
            return
        score = self._primary_eval_score(summary)
        if score >= self.best_eval_score:
            self.best_eval_score = score
            self.best_eval_summary = dict(summary)
            self.save_checkpoint(self.out_dir / "checkpoint_best.pt")

    def load_checkpoint(
        self,
        path: Path,
        *,
        load_optimizers: bool = True,
        load_history: bool = True,
    ) -> None:
        ckpt_path = Path(path)
        payload = torch.load(ckpt_path, weights_only=False, map_location=self.device)
        self.policy.load_state_dict(payload["policy_state_dict"])
        self.total_steps = int(payload.get("total_steps", 0))
        self.total_episodes = int(payload.get("total_episodes", 0))
        self.update_count = int(payload.get("update_count", 0))
        if self.cfg.adaptive_anneal:
            if isinstance(payload.get("annealer_state"), dict):
                self.annealer.load_state_dict(payload["annealer_state"])
                self._anneal_start_episode = int(payload.get("anneal_start_episode", 0))
            else:
                # Fresh continuation from a pre-v17 checkpoint (e.g. v15 -> zero-explore pilot)
                self._anneal_start_episode = int(self.total_episodes)
        if payload.get("best_eval_score") is not None:
            self.best_eval_score = float(payload["best_eval_score"])

        if load_optimizers:
            if "opt_upper_state_dict" in payload:
                self.opt_upper.load_state_dict(payload["opt_upper_state_dict"])
            if "opt_actor_state_dict" in payload:
                self.opt_actor.load_state_dict(payload["opt_actor_state_dict"])
            if "opt_critic_state_dict" in payload:
                self.opt_critic.load_state_dict(payload["opt_critic_state_dict"])

        if load_history:
            if isinstance(payload.get("learning_curve"), list) and payload["learning_curve"]:
                self.learning_curve = list(payload["learning_curve"])
            else:
                sibling_lc = ckpt_path.parent / "learning_curve.json"
                if sibling_lc.exists():
                    try:
                        loaded_lc = json.loads(sibling_lc.read_text(encoding="utf-8"))
                        if isinstance(loaded_lc, list):
                            self.learning_curve = loaded_lc
                    except Exception:
                        pass
            # Copy prior codebook evolution log & episode history when resuming into a fresh output directory
            src_evo = ckpt_path.parent / "codebook_evolution.jsonl"
            dst_evo = self.out_dir / "codebook_evolution.jsonl"
            if src_evo.exists() and src_evo.resolve() != dst_evo.resolve() and not dst_evo.exists():
                dst_evo.write_text(src_evo.read_text(encoding="utf-8"), encoding="utf-8")

            src_hist = ckpt_path.parent / "episode_history.csv"
            dst_hist = self._ep_hist_path
            if src_hist.exists() and src_hist.resolve() != dst_hist.resolve():
                existing_lines = dst_hist.read_text(encoding="utf-8", errors="ignore").splitlines() if dst_hist.exists() else []
                if len(existing_lines) <= 1:
                    dst_hist.write_text(src_hist.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
            # Seed Rolling-100 window from episode_history.csv so continuation has zero seam discontinuity
            hist_to_read = dst_hist if dst_hist.exists() else src_hist
            if hist_to_read.exists():
                try:
                    lines = [ln.strip() for ln in hist_to_read.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                    if len(lines) > 1:
                        tail_rows = lines[1:][-self.recent_outcomes.maxlen :]
                        self.recent_outcomes.clear()
                        for row in tail_rows:
                            parts = row.split(",")
                            if len(parts) >= 3 and parts[2]:
                                self.recent_outcomes.append(parts[2])
                except Exception:
                    pass

    def _emit_live_status(self, summary: Optional[dict] = None) -> None:
        raw = os.environ.get("HRL_V2_STATUS_META")
        if not raw:
            return
        try:
            meta = json.loads(raw)
            last_eval = summary if summary is not None else (self.learning_curve[-1] if self.learning_curve else None)
            wr = None
            if last_eval is not None:
                wr = last_eval["bot_win_rate"] if (self.cfg.is_legacy_mm() or self.cfg.regime == "fixed-bot") else last_eval["all9_win_rate"]
            rolling = self._rolling_stats()
            if self.episode_budget_mode:
                prog_cur = int(self.total_episodes)
                prog_tgt = int(self.cfg.train_episodes)
            else:
                prog_cur = int(self.total_steps)
                prog_tgt = int(self.cfg.train_steps)
            ann_snap = self._anneal_snapshot(update=False)
            payload = {
                **meta,
                "state": "running",
                "steps": prog_cur,
                "target_steps": prog_tgt,
                "env_steps": int(self.total_steps),
                "episodes": int(self.total_episodes),
                "target_episodes": int(self.cfg.train_episodes) if self.episode_budget_mode else None,
                "rolling100_win_rate": (
                    round(float(rolling["rolling100_win_rate"]) * 100.0, 2)
                    if rolling["rolling100_win_rate"] is not None else None
                ),
                "all9_win_rate": round(float(wr) * 100.0, 2) if wr is not None else None,
                "anneal_temp": round(float(ann_snap.temperature), 4) if self._anneal_active() else None,
                "anneal_progress": round(float(ann_snap.cool), 4) if self._anneal_active() else None,
                "anneal_phase": ann_snap.phase if self._anneal_active() else None,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            write_json(self.out_dir / "status.json", payload)
        except Exception:
            pass

    def _run_validation_checkpoint(self, step_tag: int, *, final: bool = False) -> Tuple[dict, List[dict]]:
        if self.cfg.is_legacy_mm():
            layouts = self.eval_env.test_layouts
            opps = ("bot",)
            reps = self.cfg.legacy_final_episodes if final else self.cfg.legacy_eval_episodes
            proto_tag = "final" if final else ("v15_matched_frozen" if self.cfg.val_use_test_layouts else "val")
        else:
            if final:
                # Match v10/v11 final eval: standard + near layouts across all 9 opponents
                std = [l for l in self.eval_env.train_layouts if l.id == "standard"]
                layouts = tuple(std) + tuple(self.eval_env.test_layouts)
                reps = self.cfg.test_repeats
                opps = self.eval_opponents
                proto_tag = "final"
            elif self.cfg.val_use_test_layouts:
                std = [l for l in self.eval_env.train_layouts if l.id == "standard"]
                layouts = tuple(std) + tuple(self.eval_env.test_layouts)
                if self.cfg.regime == "fixed-bot":
                    opps = ("bot",)
                    reps = max(1, int(self.cfg.legacy_eval_episodes) // max(len(layouts), 1))
                else:
                    opps = self.eval_opponents
                    reps = self.cfg.val_repeats
                proto_tag = "v15_matched_frozen"
            else:
                layouts = self.eval_env.val_layouts
                reps = self.cfg.val_repeats
                opps = self.eval_opponents
                proto_tag = "val"
        summary, rows = evaluate_frozen(
            self.eval_env, self.policy, self.cfg, self.device,
            layouts=layouts, opponents=opps, repeats=reps, step_tag=step_tag,
            episode_tag=self.total_episodes,
        )
        ann_snap = self._anneal_snapshot(update=False)
        summary.update(self._rolling_stats())
        summary["eval_protocol"] = proto_tag
        if self._anneal_active():
            summary["anneal_progress"] = round(float(ann_snap.cool), 4)
            summary["anneal_temp"] = round(float(ann_snap.temperature), 4)
            summary["anneal_ent_scale"] = round(float(ann_snap.ent_scale), 4)
            summary["anneal_phase"] = ann_snap.phase
        return summary, rows

    def _has_frozen_eval_at_ep(self, episode: int) -> bool:
        if not self._frozen_eval_path.is_file():
            return False
        try:
            for ln in self._frozen_eval_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if int(obj.get("checkpoint_episodes", -1)) == int(episode):
                    return True
        except Exception:
            pass
        return False

    def _append_frozen_eval_log(self, summary: dict) -> None:
        if self.cfg.val_use_test_layouts or self._anneal_active():
            with self._frozen_eval_path.open("a", encoding="utf-8") as fh:
                fh.write(json_line(summary))

    def train(self) -> dict:
        t0 = perf_counter()
        cfg = self.cfg
        evo_path = self.out_dir / "codebook_evolution.jsonl"
        val_eps_path = self.out_dir / "val_episodes.jsonl"

        ep_mode = self.episode_budget_mode
        eval_interval_ep = max(1, int(cfg.eval_every_episodes or max(1, cfg.train_episodes // 6))) if ep_mode else 0
        resumed = (self.total_episodes > 0) if ep_mode else (self.total_steps > 0)

        if resumed:
            if ep_mode:
                next_eval_at = ((self.total_episodes // eval_interval_ep) + 1) * eval_interval_ep
            else:
                next_eval_at = ((self.total_steps // cfg.eval_every) + 1) * cfg.eval_every
            if self.learning_curve:
                write_json(self.out_dir / "learning_curve.json", self.learning_curve)
            if cfg.val_use_test_layouts and cfg.eval_init and not self._has_frozen_eval_at_ep(self.total_episodes):
                summary, rows = self._run_validation_checkpoint(self.total_steps, final=False)
                self.learning_curve.append(summary)
                self._append_frozen_eval_log(summary)
                with val_eps_path.open("a", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json_line(row))
                write_json(self.out_dir / "learning_curve.json", self.learning_curve)
                self._emit_live_status(summary)
            self._cur_bundle = None
        else:
            next_eval_at = 0 if cfg.eval_init else (eval_interval_ep if ep_mode else cfg.eval_every)
            if cfg.eval_init:
                summary, rows = self._run_validation_checkpoint(0, final=False)
                self.learning_curve.append(summary)
                self._append_frozen_eval_log(summary)
                with val_eps_path.open("a", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json_line(row))
                write_json(self.out_dir / "learning_curve.json", self.learning_curve)
                next_eval_at = eval_interval_ep if ep_mode else cfg.eval_every
                # Ensure training resumes cleanly after eval on shared env
                self._cur_bundle = None

        with evo_path.open("a", encoding="utf-8") as evo_f:
            while (self.total_episodes < cfg.train_episodes) if ep_mode else (self.total_steps < cfg.train_steps):
                if ep_mode:
                    batch_steps = cfg.rollout_steps
                else:
                    remaining = cfg.train_steps - self.total_steps
                    batch_steps = min(cfg.rollout_steps, remaining)
                ann_snap = self._anneal_snapshot(update=True)
                ann_p, ann_temp, ann_ent = ann_snap.cool, ann_snap.temperature, ann_snap.ent_scale
                lower_buf, upper_buf, roll_stats = self._collect_rollout(batch_steps, temperature=ann_temp)
                if not lower_buf:
                    break
                upd_metrics, _ = self._update_ppo(
                    lower_buf, upper_buf, temperature=ann_temp, ent_scale=ann_ent
                )
                evo_f.write(json_line({
                    **upd_metrics,
                    **roll_stats,
                    "anneal_progress": round(ann_p, 4),
                    "anneal_phase": ann_snap.phase,
                }))
                evo_f.flush()
                self._emit_live_status()

                cur_prog = self.total_episodes if ep_mode else self.total_steps
                tgt_prog = cfg.train_episodes if ep_mode else cfg.train_steps
                if cur_prog >= next_eval_at and next_eval_at <= tgt_prog:
                    summary, rows = self._run_validation_checkpoint(self.total_steps, final=False)
                    self.learning_curve.append(summary)
                    self._append_frozen_eval_log(summary)
                    with val_eps_path.open("a", encoding="utf-8") as f:
                        for row in rows:
                            f.write(json_line(row))
                    write_json(self.out_dir / "learning_curve.json", self.learning_curve)
                    self.save_checkpoint(self.out_dir / "checkpoint_latest.pt")
                    self._maybe_save_best(summary)
                    self._emit_live_status(summary)
                    r100 = summary.get("rolling100_win_rate")
                    r100_str = f"{r100:.3f}" if r100 is not None else "n/a"
                    temp_str = f" T={ann_temp:.3f}({ann_snap.phase})" if self._anneal_active() else ""
                    print(
                        f"[hrl_v2 {cfg.scenario}/{cfg.regime}] "
                        f"{'ep=' + str(self.total_episodes) + '/' + str(cfg.train_episodes) + ' ' if ep_mode else ''}"
                        f"step={self.total_steps} all9={summary['all9_win_rate']:.3f} "
                        f"bot={summary['bot_win_rate']} r100={r100_str} "
                        f"K_t={summary['active_prototypes']} clu={summary['mean_clusters']:.2f}{temp_str}",
                        flush=True,
                    )
                    step_inc = eval_interval_ep if ep_mode else cfg.eval_every
                    while next_eval_at <= cur_prog:
                        next_eval_at += step_inc
                    if self.eval_env is self.env:
                        self._cur_bundle = None

        self.save_checkpoint(self.out_dir / "checkpoint_final.pt")
        final_summary, final_rows = self._run_validation_checkpoint(self.total_steps, final=True)
        self._maybe_save_best(final_summary)
        with (self.out_dir / "final_eval_episodes.jsonl").open("w", encoding="utf-8") as f:
            for row in final_rows:
                f.write(json_line(row))

        elapsed = perf_counter() - t0
        rolling_final = self._rolling_stats()
        algo_tag = (
            "dyim-v3-egate" if (cfg.im_mode != "legacy" and cfg.im_engage_gate)
            else "dyim-v3" if cfg.im_mode != "legacy"
            else "dyim-chrl"
        )
        report = {
            "format": "dyim-chrl-report-v3" if cfg.im_mode != "legacy" else "dyim-chrl-report-v2",
            "algorithm": algo_tag,
            "scenario": cfg.scenario,
            "backend": "legacy_mm" if cfg.is_legacy_mm() else "sc2ba",
            "regime": cfg.regime,
            "seed": cfg.seed,
            "train_steps": self.total_steps,
            "train_episodes": self.total_episodes,
            "target_episodes": cfg.train_episodes if ep_mode else None,
            "updates": self.update_count,
            "resumed_from": cfg.resume_from,
            "curriculum_warmup_frac": cfg.curriculum_warmup_frac,
            "rolling100_win_rate": rolling_final["rolling100_win_rate"],
            "rolling100_draw_rate": rolling_final["rolling100_draw_rate"],
            "rolling100_stalemate_rate": rolling_final["rolling100_stalemate_rate"],
            "wall_seconds": round(elapsed, 2),
            "config": cfg.to_dict(),
            "final_eval": final_summary,
            "learning_curve_points": len(self.learning_curve),
        }
        write_json(self.out_dir / "report.json", report)
        write_json(self.out_dir / "done.json", {
            "algorithm": report["algorithm"],
            "scenario": cfg.scenario,
            "regime": cfg.regime,
            "seed": cfg.seed,
            "train_steps": self.total_steps,
            "train_episodes": self.total_episodes,
            "resumed_from": cfg.resume_from,
            "all9_win_rate": final_summary["all9_win_rate"],
            "algos8_win_rate": final_summary["algos8_win_rate"],
            "worst3_algos_win_rate": final_summary["worst3_algos_win_rate"],
            "bot_win_rate": final_summary["bot_win_rate"],
            "rolling100_win_rate": rolling_final["rolling100_win_rate"],
            "draw_rate": final_summary["draw_rate"],
            "stalemate_rate": final_summary["stalemate_rate"],
            "timeout_rate": final_summary["timeout_rate"],
            "mean_hp_margin": final_summary["mean_hp_margin"],
            "active_prototypes": final_summary["active_prototypes"],
            "wall_seconds": round(elapsed, 2),
        })
        return report
