"""Dual-Agent Head-to-Head PK Arena for SC2BA without needing APyMARL.

Uses SC2BA's native dual-Agent mode:
    StarCraft2BAEnv(map_name=scenario, players=[Agent(a_race, RED), Agent(b_race, BLUE)], random_enemy=False)

Supports reciprocal Red-vs-Blue matches between ANY combination of:
  - ``dyim:<path/to/checkpoint_final.pt>``  (DyIM-CHRL, with mirrored Observation for Camp.BLUE)
  - ``qmix:<path/to/checkpoint_final.pt>``  (PyMARL QMIX checkpoint trained via hrl_v2.run_baseline)
  - ``vdn:<path/to/checkpoint_final.pt>``   (PyMARL VDN checkpoint trained via hrl_v2.run_baseline)
  - ``iql:<path/to/checkpoint_final.pt>``   (PyMARL IQL checkpoint trained via hrl_v2.run_baseline)
  - ``qtran:<path/to/checkpoint_final.pt>`` (PyMARL QTRAN checkpoint trained via hrl_v2.run_baseline)
  - ``coma:<path/to/checkpoint_final.pt>``  (PyMARL COMA checkpoint trained via hrl_v2.run_baseline)
  - ``mappo:<path/to/checkpoint_final.pt>`` (on-policy MAPPO checkpoint trained via hrl_v2.run_baseline)
  - ``sc2ba:<policy_name>``                 (SC2BA built-in frozen pool: qmix/vdn/dop/fop/qplex/coma/iql/qtran)
"""

from abc import ABC, abstractmethod
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from bch.observation import Observation, Unit
from bch.plan import Layout, read_plan, scenario_seeds
from bch.records import json_line, write_json

from .baselines import (
    BaselineConfig,
    DEFAULT_ONPOLICY_ROOT,
    DEFAULT_PYMARL_ROOT,
    PyMARLQMIXModel,
    _build_onpolicy_args,
    _ensure_sys_path,
    _make_spaces,
)
from .config import (
    DEFAULT_LEGACY_MAP_ROOT,
    DEFAULT_SC2BA_PLAN,
    HRLv2Config,
    LEGACY_MM_SCENARIOS,
    resolve_extended_limit,
)
from .env_adapter import StalemateTracker, _build_unit_extra
from .influence_map import build_tactical_influence_map, extract_entity_pack
from .lower_policy import DyIMCHRLPolicy
from .tactical_cluster import TacticalClusterer
from .trainer import resolve_device


@dataclass
class CampView:
    """Canonical per-camp observation bundle (Camp.BLUE already mirrored to Red perspective)."""

    camp_name: str  # "RED" | "BLUE"
    observation: Observation
    unit_obs: np.ndarray
    unit_extra: np.ndarray
    global_state: np.ndarray
    avail_actions: np.ndarray
    agent_tags: Tuple[Optional[int], ...]


def mirror_observation_for_blue(
    obs_red_view: Observation,
    *,
    center_x: float,
    center_y: float,
) -> Observation:
    """Mirror world coordinates around (center_x, center_y) and swap friendly/enemy for Camp.BLUE.

    Ensures a Blue-side DyIM-CHRL agent sees the exact same canonical left-to-right battlefield
    geometry in its 4-channel Influence Map and TacticalClusterer as SC2BA's mirrored get_obs(BLUE).
    """

    def flip_unit(u: Unit) -> Unit:
        return Unit(
            tag=u.tag,
            x=float(2.0 * center_x - u.x),
            y=float(2.0 * center_y - u.y),
            health=u.health,
            health_max=u.health_max,
            radius=u.radius,
            cooldown=u.cooldown,
            shield=u.shield,
            shield_max=u.shield_max,
            unit_type=u.unit_type,
            attack_range=u.attack_range,
            is_medivac=u.is_medivac,
            energy=u.energy,
        )

    return Observation(
        friendly=tuple(flip_unit(u) for u in obs_red_view.enemy),
        enemy=tuple(flip_unit(u) for u in obs_red_view.friendly),
        step=obs_red_view.step,
        game_loop=obs_red_view.game_loop,
        map_height=obs_red_view.map_height,
        influence_scale=obs_red_view.influence_scale,
    )


class PKAgentAdapter(ABC):
    """Unified deterministic inference interface for any contender in the PK arena."""

    label: str
    kind: str

    @abstractmethod
    def reset(self) -> None:
        ...

    @abstractmethod
    def select_actions(self, view: CampView, step_idx: int) -> List[int]:
        ...

    def on_step_result(self, actions: List[int], reward: float, done: bool, step_idx: int) -> None:
        pass


class DyIMCHRLPKAdapter(PKAgentAdapter):
    def __init__(self, label: str, ckpt_path: Path, device: torch.device):
        self.label = label
        self.kind = "dyim"
        self.device = device
        payload = torch.load(ckpt_path, weights_only=False, map_location=device)
        self.cfg = HRLv2Config.from_dict(payload["config"])
        self.n_agents_ckpt = int(payload.get("n_agents", 0))
        self.policy = DyIMCHRLPolicy(
            self.cfg,
            obs_dim=int(payload["obs_dim"]),
            state_dim=int(payload["state_dim"]),
            n_actions=int(payload["n_actions"]),
            n_agents=self.n_agents_ckpt,
        ).to(device)
        self.policy.load_state_dict(payload["policy_state_dict"])
        self.policy.eval()

        self.clusterer = TacticalClusterer(self.cfg, max_clusters_override=self.policy.max_clusters)
        self.needs_entity = (self.cfg.im_mode != "legacy") or self.cfg.use_unit_fusion
        self._hidden: Optional[torch.Tensor] = None
        self._cached_spatial: Optional[torch.Tensor] = None
        self._cached_engage: Optional[torch.Tensor] = None
        self._cached_local_fields: Optional[torch.Tensor] = None
        self._cached_grid_meta = None
        self._cached_guidance: Optional[torch.Tensor] = None
        self._req_clusters = 1

    def reset(self) -> None:
        self.clusterer.reset()
        self._hidden = None
        self._cached_spatial = None
        self._cached_engage = None
        self._cached_local_fields = None
        self._cached_grid_meta = None
        self._cached_guidance = None
        self._req_clusters = 1

    @torch.inference_mode()
    def select_actions(self, view: CampView, step_idx: int) -> List[int]:
        n_agents = view.unit_obs.shape[0]
        if self._hidden is None:
            self._hidden = self.policy.init_lower_hidden(1, n_agents, self.device)
        max_entities = max(n_agents * 2, len(view.observation.friendly) + len(view.observation.enemy), 1)
        is_macro = (step_idx % self.cfg.macro_interval == 0) or (self._cached_spatial is None)

        if is_macro:
            if self.cfg.im_mode == "legacy":
                im_grid = build_tactical_influence_map(
                    view.observation, grid_size=self.cfg.im_size, channels=self.cfg.im_channels
                )
                im_t = torch.from_numpy(im_grid.tensor).unsqueeze(0).to(self.device)
                epack = (
                    extract_entity_pack(
                        view.observation, view.agent_tags,
                        max_entities=max_entities, grid_size=self.cfg.im_size, grid_meta=im_grid,
                    )
                    if self.needs_entity else None
                )
            else:
                epack = extract_entity_pack(
                    view.observation, view.agent_tags,
                    max_entities=max_entities, grid_size=self.cfg.im_size,
                )
                im_grid = epack.grid_meta
                im_t = None

            ef_t = torch.from_numpy(epack.entity_feats).unsqueeze(0).to(self.device) if epack is not None else None
            em_t = torch.from_numpy(epack.entity_mask).unsqueeze(0).to(self.device) if epack is not None else None
            abs_out = self.policy.encode_upper(im_t, entity_feats=ef_t, entity_mask=em_t)
            alive_t = torch.tensor([len(view.observation.friendly)], dtype=torch.long, device=self.device)
            gran_idx, _, _ = self.policy.sample_granularity(abs_out.z_quant, alive_t, deterministic=True)
            self._req_clusters = int(gran_idx.item()) + 1
            assign = self.clusterer.assign(
                view.observation, view.agent_tags, im_grid,
                requested_clusters=self._req_clusters, recluster=True,
            )
            c_feats_t = torch.from_numpy(assign.cluster_feats).unsqueeze(0).to(self.device)
            c_coords_t = torch.from_numpy(assign.cluster_norm_coords).unsqueeze(0).to(self.device)
            c_mask_t = torch.from_numpy(assign.cluster_mask).unsqueeze(0).to(self.device)
            fused_cf = self.policy.fuse_cluster_features(
                abs_out.spatial_feat, c_feats_t, c_coords_t, c_mask_t, engage_8x8=abs_out.engage_8x8
            )
            g_out = self.policy.guidance_head.sample(abs_out.z_quant, fused_cf, c_mask_t, deterministic=True)
            self._cached_spatial = abs_out.spatial_feat
            self._cached_engage = abs_out.engage_8x8
            self._cached_local_fields = abs_out.local_fields_5ch
            self._cached_grid_meta = im_grid
            self._cached_guidance = g_out.cluster_guidance
        else:
            if self.cfg.im_mode == "legacy":
                im_grid = build_tactical_influence_map(
                    view.observation, grid_size=self.cfg.im_size, channels=self.cfg.im_channels
                )
            else:
                assert self._cached_grid_meta is not None
                im_grid = self._cached_grid_meta
            epack = (
                extract_entity_pack(
                    view.observation, view.agent_tags,
                    max_entities=max_entities, grid_size=self.cfg.im_size, grid_meta=im_grid,
                )
                if self.policy.use_local_im else None
            )
            assign = self.clusterer.assign(
                view.observation, view.agent_tags, im_grid,
                requested_clusters=self._req_clusters, recluster=False,
            )
            c_feats_t = torch.from_numpy(assign.cluster_feats).unsqueeze(0).to(self.device)
            c_coords_t = torch.from_numpy(assign.cluster_norm_coords).unsqueeze(0).to(self.device)
            c_mask_t = torch.from_numpy(assign.cluster_mask).unsqueeze(0).to(self.device)
            fused_cf = self.policy.fuse_cluster_features(
                self._cached_spatial, c_feats_t, c_coords_t, c_mask_t, engage_8x8=self._cached_engage
            )

        u2c_t = torch.from_numpy(assign.unit_to_cluster).unsqueeze(0).to(self.device)
        u_im_local_t = None
        if self.policy.use_local_im and self._cached_local_fields is not None and epack is not None:
            ag_coords_t = torch.from_numpy(epack.agent_norm_coords).unsqueeze(0).to(self.device)
            u_im_local_t = self.policy.sample_unit_local_im(
                self._cached_local_fields, ag_coords_t, (u2c_t >= 0).float()
            )

        actions_t, _, _, _, self._hidden = self.policy.act_lower(
            torch.from_numpy(view.unit_obs).unsqueeze(0).to(self.device),
            torch.from_numpy(view.unit_extra).unsqueeze(0).to(self.device),
            torch.from_numpy(assign.unit_rel_cluster).unsqueeze(0).to(self.device),
            fused_cf,
            self._cached_guidance,
            u2c_t,
            self._hidden,
            torch.from_numpy(view.avail_actions).unsqueeze(0).to(self.device),
            torch.from_numpy(view.global_state).unsqueeze(0).to(self.device),
            deterministic=True,
            unit_im_local=u_im_local_t,
        )
        return actions_t[0].cpu().tolist()


def _resolve_baseline_cfg(
    payload_cfg: dict,
    *,
    kind_override: Optional[str] = None,
) -> BaselineConfig:
    """Rehydrate BaselineConfig while safely resolving cross-OS third-party repo roots."""
    cfg = BaselineConfig(**{k: v for k, v in payload_cfg.items() if k in BaselineConfig.__dataclass_fields__})
    if kind_override:
        cfg.algo = str(kind_override).lower()
    if not Path(cfg.pymarl_root).exists():
        cfg.pymarl_root = str(DEFAULT_PYMARL_ROOT)
    if not Path(cfg.onpolicy_root).exists():
        cfg.onpolicy_root = str(DEFAULT_ONPOLICY_ROOT)
    return cfg


class PyMARLQMIXPKAdapter(PKAgentAdapter):
    """Inference adapter for PyMARL value-based checkpoints: QMIX, VDN, IQL, and QTRAN."""

    def __init__(
        self,
        label: str,
        ckpt_path: Path,
        device: torch.device,
        *,
        kind_override: Optional[str] = None,
    ):
        self.label = label
        payload = torch.load(ckpt_path, weights_only=False, map_location=device)
        cfg = _resolve_baseline_cfg(
            payload["config"],
            kind_override=kind_override or payload.get("algorithm"),
        )
        self.kind = str(cfg.algo).lower()
        self.model = PyMARLQMIXModel(
            cfg,
            n_agents=int(payload["n_agents"]),
            obs_dim=int(payload["obs_dim"]),
            state_dim=int(payload["state_dim"]),
            n_actions=int(payload["n_actions"]),
            device=device,
        )
        self.model.agent.load_state_dict(payload["agent_state_dict"])
        if self.model.mixer is not None and payload.get("mixer_state_dict") is not None:
            self.model.mixer.load_state_dict(payload["mixer_state_dict"])
        self.model.eval_mode()
        self._hidden: Optional[torch.Tensor] = None
        self._last_act_oh: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._hidden = self.model.init_hidden(1)
        self._last_act_oh = np.zeros((self.model.n_agents, self.model.n_actions), dtype=np.float32)

    @torch.inference_mode()
    def select_actions(self, view: CampView, step_idx: int) -> List[int]:
        if self._hidden is None or self._last_act_oh is None:
            self.reset()
        actions, self._hidden = self.model.select_actions(
            view.unit_obs, view.avail_actions, self._last_act_oh, self._hidden, epsilon=0.0
        )
        self._last_act_oh = np.eye(self.model.n_actions, dtype=np.float32)[np.asarray(actions, dtype=np.int64)]
        return actions


class PyMARLCOMAPKAdapter(PKAgentAdapter):
    """Deterministic inference adapter for PyMARL COMA checkpoints (matches PyMARLCOMATrainer)."""

    def __init__(self, label: str, ckpt_path: Path, device: torch.device):
        self.label = label
        self.kind = "coma"
        self.device = device
        payload = torch.load(ckpt_path, weights_only=False, map_location=device)
        cfg = _resolve_baseline_cfg(payload["config"], kind_override="coma")
        pymarl_root = Path(cfg.pymarl_root)
        _ensure_sys_path([pymarl_root, pymarl_root / "src"])
        from modules.agents.rnn_agent import RNNAgent

        self.n_agents = int(payload["n_agents"])
        self.obs_dim = int(payload["obs_dim"])
        self.n_actions = int(payload["n_actions"])
        self.input_shape = self.obs_dim + self.n_actions + self.n_agents
        agent_args = SimpleNamespace(
            rnn_hidden_dim=cfg.qmix_rnn_hidden_dim,
            n_actions=self.n_actions,
        )
        self.agent = RNNAgent(self.input_shape, agent_args).to(device)
        self.agent.load_state_dict(payload["agent_state_dict"])
        self.agent.eval()
        self.agent_ids = torch.eye(self.n_agents, dtype=torch.float32, device=device)
        self._hidden: Optional[torch.Tensor] = None
        self._last_act_oh: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._hidden = self.agent.init_hidden().unsqueeze(0).expand(1, self.n_agents, -1).contiguous()
        self._last_act_oh = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)

    @torch.inference_mode()
    def select_actions(self, view: CampView, step_idx: int) -> List[int]:
        if self._hidden is None or self._last_act_oh is None:
            self.reset()
        obs_t = torch.from_numpy(view.unit_obs).unsqueeze(0).to(self.device)
        la_t = torch.from_numpy(self._last_act_oh).unsqueeze(0).to(self.device)
        av_t = torch.from_numpy(view.avail_actions).unsqueeze(0).to(self.device)
        aid = self.agent_ids.unsqueeze(0)
        x = torch.cat([obs_t, la_t, aid], dim=-1).reshape(self.n_agents, self.input_shape)
        logits, h_next = self.agent(x, self._hidden.reshape(self.n_agents, -1))
        pi = torch.nn.functional.softmax(logits, dim=-1).reshape(1, self.n_agents, self.n_actions)
        pi = pi * (av_t > 0.5).float()
        denom = pi.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pi = (pi / denom) * (av_t > 0.5).float()
        masked = pi[0].clone()
        masked[av_t[0] <= 0.5] = -1.0
        actions = masked.argmax(dim=-1).cpu().tolist()
        self._hidden = h_next.reshape(1, self.n_agents, -1)
        self._last_act_oh = np.eye(self.n_actions, dtype=np.float32)[np.asarray(actions, dtype=np.int64)]
        return actions


class OnPolicyMAPPOPKAdapter(PKAgentAdapter):
    def __init__(self, label: str, ckpt_path: Path, device: torch.device):
        self.label = label
        self.kind = "mappo"
        payload = torch.load(ckpt_path, weights_only=False, map_location=device)
        cfg = _resolve_baseline_cfg(payload["config"], kind_override="mappo")
        _ensure_sys_path([Path(cfg.onpolicy_root)])
        from onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy

        self.n_agents = int(payload["n_agents"])
        obs_sp, cent_sp, act_sp = _make_spaces(
            int(payload["obs_dim"]), int(payload["state_dim"]), int(payload["n_actions"])
        )
        self.op_args = _build_onpolicy_args(cfg, episode_length=cfg.mappo_rollout_steps, data_chunk_length=10)
        self.policy = R_MAPPOPolicy(self.op_args, obs_sp, cent_sp, act_sp, device=device)
        self.policy.actor.load_state_dict(payload["actor_state_dict"])
        self.policy.critic.load_state_dict(payload["critic_state_dict"])
        self.policy.actor.eval()
        self.policy.critic.eval()
        self._rnn_a: Optional[np.ndarray] = None
        self._masks: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._rnn_a = np.zeros(
            (self.n_agents, self.op_args.recurrent_N, self.op_args.hidden_size), dtype=np.float32
        )
        self._masks = np.ones((self.n_agents, 1), dtype=np.float32)

    @torch.inference_mode()
    def select_actions(self, view: CampView, step_idx: int) -> List[int]:
        if self._rnn_a is None or self._masks is None:
            self.reset()
        act_t, rnn_a_t = self.policy.act(
            view.unit_obs, self._rnn_a, self._masks, view.avail_actions, deterministic=True
        )
        self._rnn_a = rnn_a_t.cpu().numpy()
        return act_t.cpu().numpy().reshape(-1).astype(int).tolist()


class SC2BAPoolPKAdapter(PKAgentAdapter):
    """Wraps SC2BA's built-in frozen EnemyControl models (qmix/vdn/dop/fop/qplex/coma/iql/qtran)."""

    def __init__(self, label: str, policy_name: str, scenario: str, env_info: dict):
        from sc2ba.enemycontrol.enemy_control import EnemyControl, enemy_name

        self.label = label
        self.kind = "sc2ba"
        if policy_name not in enemy_name or enemy_name[policy_name] == 0:
            raise ValueError(f"Unknown SC2BA built-in pool policy '{policy_name}'")
        self._code = int(enemy_name[policy_name])
        with redirect_stdout(StringIO()):
            self._ctrl = EnemyControl(env_info, scenario)

    def reset(self) -> None:
        self._ctrl.reset(self._code)

    @torch.inference_mode()
    def select_actions(self, view: CampView, step_idx: int) -> List[int]:
        self._ctrl.batch.update({
            "obs": view.unit_obs[None, ...],
            "avail_actions": view.avail_actions.astype(np.int32)[None, ...],
        }, ts=step_idx)
        return self._ctrl.mac.select_actions(self._ctrl.batch, t_ep=step_idx, test_mode=True)[0].tolist()

    def on_step_result(self, actions: List[int], reward: float, done: bool, step_idx: int) -> None:
        self._ctrl.update_action_reward(actions, reward, done, step_idx)


class SidePairedPKAdapter(PKAgentAdapter):
    """Wraps complementary Red-side and Blue-side checkpoints (e.g., MM4 + MM4m mirror pairs)."""

    def __init__(self, red_adapter: PKAgentAdapter, blue_adapter: PKAgentAdapter):
        self.label = red_adapter.label
        self.kind = red_adapter.kind
        self.red_adapter = red_adapter
        self.blue_adapter = blue_adapter

    def for_camp(self, camp: str) -> PKAgentAdapter:
        return self.blue_adapter if camp.upper() == "BLUE" else self.red_adapter

    def reset(self) -> None:
        self.red_adapter.reset()
        self.blue_adapter.reset()

    def select_actions(self, view: CampView, step_idx: int) -> List[int]:
        return self.for_camp(view.camp_name).select_actions(view, step_idx)

    def on_step_result(self, actions: List[int], reward: float, done: bool, step_idx: int) -> None:
        self.red_adapter.on_step_result(actions, reward, done, step_idx)
        self.blue_adapter.on_step_result(actions, reward, done, step_idx)


def build_pk_adapter(
    label: str,
    spec: str,
    *,
    scenario: str,
    device: torch.device,
    env_info: Optional[dict] = None,
) -> PKAgentAdapter:
    if ":" not in spec:
        raise ValueError(f"Agent spec must be '<kind>:<path_or_name>', got '{spec}'")
    kind, target = spec.split(":", 1)
    kind = kind.strip().lower()
    target = target.strip()
    if "||" in target and kind != "sc2ba":
        red_tgt, blue_tgt = [p.strip() for p in target.split("||", 1)]
        red_ad = build_pk_adapter(label, f"{kind}:{red_tgt}", scenario=scenario, device=device, env_info=env_info)
        blue_ad = build_pk_adapter(label, f"{kind}:{blue_tgt}", scenario=scenario, device=device, env_info=env_info)
        return SidePairedPKAdapter(red_ad, blue_ad)
    if kind == "dyim":
        return DyIMCHRLPKAdapter(label, Path(target), device)
    if kind in ("qmix", "vdn", "iql", "qtran"):
        return PyMARLQMIXPKAdapter(label, Path(target), device, kind_override=kind)
    if kind == "coma":
        return PyMARLCOMAPKAdapter(label, Path(target), device)
    if kind == "mappo":
        return OnPolicyMAPPOPKAdapter(label, Path(target), device)
    if kind == "sc2ba":
        if env_info is None:
            raise ValueError("env_info required to instantiate sc2ba built-in pool adapter")
        return SC2BAPoolPKAdapter(label, target, scenario, env_info)
    raise ValueError(
        f"Unsupported agent kind '{kind}' (use dyim, qmix, vdn, iql, qtran, coma, mappo, or sc2ba)"
    )


class SC2BADualPKArena:
    """Runs symmetric dual-Agent Red vs Blue matches natively inside SC2BA."""

    def __init__(
        self,
        scenario: str,
        seed: int,
        step_mul: int = 8,
        plan_path: Path = DEFAULT_SC2BA_PLAN,
        extended_horizon: bool = False,
        stalemate_window: int = 0,
    ):
        from absl import flags
        from sc2ba.env import Agent, Camp, StarCraft2BAEnv
        from sc2ba.env.starcraft2.maps import get_map_params
        from bch.arena import UNIT_ATTACK_RANGE

        self._Camp = Camp
        self._UNIT_ATTACK_RANGE = UNIT_ATTACK_RANGE
        self.scenario = scenario
        self.extended_horizon = bool(extended_horizon)
        self.stalemate_window = int(stalemate_window)

        document, available, _, _ = read_plan(plan_path)
        if scenario not in available:
            raise ValueError(f"Scenario '{scenario}' not found in {plan_path}")
        sc = available[scenario]
        self.layouts = tuple(sc.layouts)
        engine_seed, _, _ = scenario_seeds(seed, document, sc.name)

        params = get_map_params(scenario)
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["hrl_v2_pk"])

        self._env = StarCraft2BAEnv(
            map_name=scenario,
            players=[Agent(params["a_race"], Camp.RED.name), Agent(params["b_race"], Camp.BLUE.name)],
            seed=engine_seed,
            step_mul=step_mul,
            random_enemy=False,
            window_size_x=320,
            window_size_y=240,
        )
        self._env.episode_limit = resolve_extended_limit(
            scenario, int(self._env.episode_limit), self.extended_horizon
        )
        self._stalemate = StalemateTracker(self.stalemate_window)
        self._default_blue = self._env.blue_start_position
        self._default_mirror = self._env.mirror_create_blue_camp
        self._default_blue_units = dict(params["blue_units"])
        self._initial_scale = 16 * max(self._env.n_red_agents, self._env.n_blue_agents)
        self.env_info = self._env.get_env_info()

    def _read_observation_red(self) -> Tuple[Observation, Tuple[Optional[int], ...], Tuple[Optional[int], ...]]:
        env = self._env

        def read_side(side):
            out = []
            for unit in sorted(side.values(), key=lambda item: item.tag):
                if unit.health <= 0:
                    continue
                utype = env.get_unit_type_id(unit) or 1
                out.append(
                    Unit(
                        int(unit.tag),
                        float(unit.pos.x),
                        float(unit.pos.y),
                        float(unit.health),
                        float(unit.health_max),
                        float(unit.radius),
                        float(unit.weapon_cooldown),
                        shield=float(getattr(unit, "shield", 0.0)),
                        shield_max=float(getattr(unit, "shield_max", 0.0)),
                        unit_type=int(utype),
                        attack_range=float(self._UNIT_ATTACK_RANGE.get(utype, 5.0)),
                        is_medivac=(utype == 3),
                        energy=float(getattr(unit, "energy", 0.0)),
                    )
                )
            return tuple(out)

        red_tags = tuple(
            int(env.agents[idx].tag) if idx in env.agents and env.agents[idx].health > 0 else None
            for idx in range(env.n_red_agents)
        )
        blue_tags = tuple(
            int(env.enemies[idx].tag) if idx in env.enemies and env.enemies[idx].health > 0 else None
            for idx in range(env.n_blue_agents)
        )
        obs_red = Observation(
            read_side(env.agents),
            read_side(env.enemies),
            int(env.episode_steps),
            int(env._obs.observation.game_loop),
            int(env.map_y),
            float(self._initial_scale),
        )
        return obs_red, red_tags, blue_tags

    def _build_views(self) -> Tuple[CampView, CampView]:
        env = self._env
        Camp = self._Camp
        obs_red, red_tags, blue_tags = self._read_observation_red()
        obs_blue = mirror_observation_for_blue(obs_red, center_x=float(env.center_x), center_y=float(env.center_y))

        red_by_tag = {u.tag: u for u in obs_red.friendly}
        blue_by_tag = {u.tag: u for u in obs_blue.friendly}

        red_view = CampView(
            camp_name="RED",
            observation=obs_red,
            unit_obs=np.asarray(env.get_obs(Camp.RED), dtype=np.float32),
            unit_extra=_build_unit_extra(env.n_red_agents, red_tags, red_by_tag),
            global_state=np.asarray(env.get_state(Camp.RED), dtype=np.float32),
            avail_actions=np.asarray(env.get_avail_actions(Camp.RED), dtype=np.float32),
            agent_tags=red_tags,
        )
        blue_view = CampView(
            camp_name="BLUE",
            observation=obs_blue,
            unit_obs=np.asarray(env.get_obs(Camp.BLUE), dtype=np.float32),
            unit_extra=_build_unit_extra(env.n_blue_agents, blue_tags, blue_by_tag),
            global_state=np.asarray(env.get_state(Camp.BLUE), dtype=np.float32),
            avail_actions=np.asarray(env.get_avail_actions(Camp.BLUE), dtype=np.float32),
            agent_tags=blue_tags,
        )
        return red_view, blue_view

    def mirror_audit(self) -> dict:
        env = self._env
        red_pts = [(float(u.pos.x), float(u.pos.y)) for u in env.agents.values() if u.health > 0]
        blue_pts = [(float(u.pos.x), float(u.pos.y)) for u in env.enemies.values() if u.health > 0]
        expected_blue = [(2.0 * env.center_x - x, 2.0 * env.center_y - y) for x, y in red_pts]
        # Nearest-neighbor mirror error (works for any unit count without factorial blowup)
        errs = [
            min(math.hypot(ex - bx, ey - by) for bx, by in blue_pts)
            for ex, ey in expected_blue
        ] if red_pts and blue_pts else [0.0]
        return {
            "center": [float(env.center_x), float(env.center_y)],
            "red_units": len(red_pts),
            "blue_units": len(blue_pts),
            "max_mirror_pos_error": round(float(max(errs)), 4),
        }

    def play_match(
        self,
        red_agent: PKAgentAdapter,
        blue_agent: PKAgentAdapter,
        layout: Layout,
        *,
        audit_mirror: bool = False,
    ) -> Tuple[dict, Optional[dict]]:
        env = self._env
        for attempt in range(3):
            env.red_start_position = layout.red or env.red_start_position
            env.blue_start_position = layout.blue or self._default_blue
            env.mirror_create_blue_camp = self._default_mirror and layout.blue is None
            env.blue_units_config = dict(self._default_blue_units)
            restarts_before = env.force_restarts
            with redirect_stdout(StringIO()):
                env.reset()
            red_agent.reset()
            blue_agent.reset()
            obs_init, _, _ = self._read_observation_red()
            self._stalemate.reset(obs_init)
            audit_info = self.mirror_audit() if audit_mirror else None

            red_ret = 0.0
            blue_ret = 0.0
            step_idx = 0
            info = {}
            interrupted = False

            while step_idx < env.episode_limit:
                red_view, blue_view = self._build_views()
                if not red_view.observation.friendly or not blue_view.observation.friendly:
                    interrupted = True
                    break
                red_acts = red_agent.select_actions(red_view, step_idx)
                blue_acts = blue_agent.select_actions(blue_view, step_idx)

                # Enforce strict action legality audit
                for i, a in enumerate(red_acts):
                    if red_view.avail_actions[i, a] <= 0.5:
                        raise RuntimeError(f"Illegal RED action {a} from {red_agent.label} at step {step_idx}")
                for i, a in enumerate(blue_acts):
                    if blue_view.avail_actions[i, a] <= 0.5:
                        raise RuntimeError(f"Illegal BLUE action {a} from {blue_agent.label} at step {step_idx}")

                (r_rew, b_rew), done, info = env.step(list(red_acts) + list(blue_acts))
                if env.force_restarts != restarts_before or ("red_battle_won" not in info and done):
                    interrupted = True
                    break
                info = dict(info)
                if not done and self.stalemate_window > 0:
                    obs_after, _, _ = self._read_observation_red()
                    is_stale, reason = self._stalemate.update(obs_after)
                    if is_stale:
                        done = True
                        info["stalemate"] = True
                        info["stalemate_reason"] = reason
                red_ret += float(r_rew)
                blue_ret += float(b_rew)
                red_agent.on_step_result(red_acts, float(r_rew), bool(done), step_idx)
                blue_agent.on_step_result(blue_acts, float(b_rew), bool(done), step_idx)
                step_idx += 1
                if done:
                    break

            if not interrupted:
                break
            with redirect_stdout(StringIO()):
                env.full_restart()
            if attempt == 2:
                raise RuntimeError(f"SC2BA PK match interrupted 3 times for {red_agent.label} vs {blue_agent.label}")

        obs_red, _, _ = self._read_observation_red()
        red_hp = float(sum(u.effective_health for u in obs_red.friendly))
        blue_hp = float(sum(u.effective_health for u in obs_red.enemy))
        outcome = (
            "win" if info.get("red_battle_won")
            else "loss" if info.get("blue_battle_won")
            else "stalemate_draw" if info.get("stalemate")
            else "timeout" if (obs_red.friendly and obs_red.enemy)
            else "draw"
        )
        row = {
            "scenario": self.scenario,
            "layout": layout.id,
            "red": red_agent.label,
            "blue": blue_agent.label,
            "red_result": outcome,
            "steps": step_idx,
            "red_return": round(red_ret, 4),
            "blue_return": round(blue_ret, 4),
            "red_hp": round(red_hp, 2),
            "blue_hp": round(blue_hp, 2),
            "hp_margin": round(red_hp - blue_hp, 2),
        }
        return row, audit_info

    def close(self) -> None:
        self._env.close()


# Exact initial Marine spawn coordinates extracted directly from the 6 legacy MM-6 SC2Maps.
# Notice the exact mirror-pair symmetry: Side1(MM4) == Side2(MM4m), Side1(MM4dist) == Side2(MM4distm),
# Side1(MM8) == Side2(MM8m). Shifting each formation's centroid to COMMON.SC2Map center (16.0, 16.0)
# preserves 100% of pairwise distances & relative (dx, dy) inside COMMON.SC2Map's open [0..32]x[8..24] arena.
LEGACY_MM6_FORMATIONS: Dict[str, Dict[str, Tuple[Tuple[float, float], ...]]] = {
    "MM4": {
        "red":  ((54.0, 61.0), (56.0, 61.0), (56.0, 63.0), (62.0, 61.0)),
        "blue": ((56.0, 58.0), (58.0, 58.0), (58.0, 61.0), (64.0, 61.0)),
    },
    "MM4m": {
        "red":  ((56.0, 58.0), (58.0, 58.0), (58.0, 61.0), (64.0, 61.0)),
        "blue": ((54.0, 61.0), (56.0, 61.0), (56.0, 63.0), (62.0, 61.0)),
    },
    "MM4dist": {
        "red":  ((54.0, 62.0), (54.0, 64.0), (56.0, 62.0), (56.0, 64.0)),
        "blue": ((52.0, 60.0), (52.0, 66.0), (58.0, 60.0), (58.0, 66.0)),
    },
    "MM4distm": {
        "red":  ((52.0, 60.0), (52.0, 66.0), (58.0, 60.0), (58.0, 66.0)),
        "blue": ((54.0, 62.0), (54.0, 64.0), (56.0, 62.0), (56.0, 64.0)),
    },
    "MM8": {
        "red":  ((49.0, 64.0), (49.0, 74.0), (51.0, 63.0), (51.0, 70.0), (57.0, 67.0), (61.0, 64.0), (61.0, 70.0), (62.0, 63.0)),
        "blue": ((47.0, 61.0), (47.0, 76.0), (49.0, 60.0), (52.0, 68.0), (56.0, 69.0), (58.0, 62.0), (60.0, 60.0), (63.0, 72.0)),
    },
    "MM8m": {
        "red":  ((47.0, 61.0), (47.0, 76.0), (49.0, 60.0), (52.0, 68.0), (56.0, 69.0), (58.0, 62.0), (60.0, 60.0), (63.0, 72.0)),
        "blue": ((49.0, 64.0), (49.0, 74.0), (51.0, 63.0), (51.0, 70.0), (57.0, 67.0), (61.0, 64.0), (61.0, 70.0), (62.0, 63.0)),
    },
}


class LegacyMMDualPKArena:
    """Runs reciprocal dual-Agent Red vs Blue matches for Legacy MM-6 maps on SC2BA's COMMON.SC2Map.

    Legacy MM*.SC2Map files only expose 1 User + 1 Computer slot (rejecting a 2nd Agent with
    ResponseJoinGame.Error.NoSpaceForUser). Running on SC2BA's single-controller dual-camp
    COMMON.SC2Map with exact DebugCreateUnit spawns centered at (16.0, 16.0) preserves 100% of
    each MM-6 formation's relative geometry, unit counts, LegacyMMUnitEnv observation/action
    encoding, and instant reset speed. When contenders provide paired mirror checkpoints
    (``kind:red_ckpt||blue_ckpt``, e.g., MM4 + MM4m), both Red and Blue execute in native
    unmirrored training coordinates with zero geometric distribution shift.
    """

    def __init__(
        self,
        scenario: str,
        seed: int,
        step_mul: int = 8,
        stalemate_window: int = 0,
        episode_limit: Optional[int] = None,
    ):
        from absl import flags
        from s2clientprotocol import common_pb2 as sc_common
        from s2clientprotocol import debug_pb2 as d_pb
        from s2clientprotocol import raw_pb2 as r_pb
        from s2clientprotocol import sc2api_pb2 as sc_pb
        from sc2ba.env import Agent, Camp, StarCraft2BAEnv
        from sc2ba.env.starcraft2.maps.sc2ba_maps import map_param_registry

        if scenario not in LEGACY_MM_SCENARIOS or scenario not in LEGACY_MM6_FORMATIONS:
            raise ValueError(f"Unknown legacy MM-6 scenario '{scenario}'")
        spec = LEGACY_MM_SCENARIOS[scenario]
        form = LEGACY_MM6_FORMATIONS[scenario]

        self.scenario = scenario
        self.n_agents = int(spec["n_units"])
        self.n_enemies = int(spec["n_units"])
        self.episode_limit = int(episode_limit) if episode_limit is not None else int(spec["limit"])
        self.step_mul = int(step_mul)
        self.stalemate_window = int(stalemate_window)
        self.n_actions = 6 + self.n_enemies
        self.move_amount = 2.0
        self.shoot_range = 6.0
        self.sight_range = 12.0
        self.map_size = 32.0
        self._initial_scale = 16.0 * self.n_agents
        self.obs_dim = 4 + self.n_enemies * 5 + (self.n_agents - 1) * 5 + 2
        self.state_dim = self.n_agents * 5 + self.n_enemies * 4 + 1
        self._stalemate = StalemateTracker(self.stalemate_window)
        self._Camp = Camp
        self._sc_common = sc_common
        self._d_pb = d_pb
        self._r_pb = r_pb
        self._sc_pb = sc_pb

        all_raw = list(form["red"]) + list(form["blue"])
        raw_cx = float(np.mean([p[0] for p in all_raw]))
        raw_cy = float(np.mean([p[1] for p in all_raw]))
        self._target_cx = 16.0
        self._target_cy = 16.0
        self._red_spawns = tuple((round(x - raw_cx + self._target_cx, 3), round(y - raw_cy + self._target_cy, 3)) for x, y in form["red"])
        self._blue_spawns = tuple((round(x - raw_cx + self._target_cx, 3), round(y - raw_cy + self._target_cy, 3)) for x, y in form["blue"])

        # Dynamically register a 4v4 or 8v8 Marine map entry on COMMON.SC2Map
        pk_map_key = f"__mm6_pk_{self.n_agents}v{self.n_agents}"
        if pk_map_key not in map_param_registry:
            map_param_registry[pk_map_key] = {
                "n_agents": self.n_agents,
                "n_enemies": self.n_enemies,
                "limit": self.episode_limit,
                "a_race": "T",
                "b_race": "T",
                "unit_type_bits": 0,
                "map_type": "marines",
                "red_units": {"marine": self.n_agents},
                "blue_units": {"marine": self.n_enemies},
                "red_start_position": (10, 16),
                "blue_start_position": (22, 16),
                "blue_control_models": [0],
                "playable_area": {"lower_left": (0, 0), "upper_right": (32, 32)},
                "mirror_position": False,
                "map_name": "COMMON",
            }

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["hrl_v2_pk"])

        self._env = StarCraft2BAEnv(
            map_name=pk_map_key,
            players=[Agent("T", Camp.RED.name), Agent("T", Camp.BLUE.name)],
            seed=int(seed),
            step_mul=self.step_mul,
            random_enemy=False,
            window_size_x=320,
            window_size_y=240,
        )
        self._env.episode_limit = self.episode_limit
        self._env.create_all_units = self._spawn_exact_mm6_units

        # Resolve SC2 4.6.2 (move=16, stop=4, attack=23) vs 5.0+ ability IDs cleanly
        from sc2ba.env.starcraft2.starcraft2ba import actions as sc2ba_actions
        self._ability_move = int(sc2ba_actions["move"])
        self._ability_stop = int(sc2ba_actions["stop"])
        self._ability_attack = int(sc2ba_actions["attack"])

        self.layouts = (
            Layout(id="standard", split="test", red=(0.0, 0.0), blue=None, red_units=(), blue_units=()),
        )
        self.env_info = {
            "n_agents": self.n_agents,
            "obs_shape": self.obs_dim,
            "state_shape": self.state_dim,
            "n_actions": self.n_actions,
            "episode_limit": self.episode_limit,
        }
        self._slot_red_tags: List[int] = []
        self._slot_blue_tags: List[int] = []
        self._launched = False

    def _clear_and_spawn_mm6(self) -> None:
        env = self._env
        env._obs = env._controller.observe()
        stale_tags = [int(u.tag) for u in env._obs.observation.raw_data.units if float(u.health) > 0]
        if stale_tags:
            env._controller.debug([self._d_pb.DebugCommand(kill_unit=self._d_pb.DebugKillUnit(tag=stale_tags))])
            for _ in range(20):
                env._controller.step(1)
                env._obs = env._controller.observe()
                if not any(float(u.health) > 0 for u in env._obs.observation.raw_data.units):
                    break
        self._spawn_exact_mm6_units()

    def _spawn_exact_mm6_units(self) -> None:
        env = self._env
        Camp = self._Camp
        cmds = []
        for camp, spawns, rl_flag in (
            (Camp.RED, self._red_spawns, env.red_agent_flag),
            (Camp.BLUE, self._blue_spawns, env.blue_agent_flag),
        ):
            unit_type_id = env._get_unit_type("marine", rl_flag)
            for x, y in spawns:
                cmds.append(
                    self._d_pb.DebugCommand(
                        create_unit=self._d_pb.DebugCreateUnit(
                            unit_type=unit_type_id,
                            owner=camp.value,
                            pos=self._sc_common.Point2D(x=float(x), y=float(y)),
                            quantity=1,
                        )
                    )
                )
        env._controller.debug(cmds)
        expected = self.n_agents + self.n_enemies
        for _ in range(40):
            env._controller.step(1)
            env._obs = env._controller.observe()
            if len(env._obs.observation.raw_data.units) >= expected:
                return
        raise RuntimeError(
            f"SC2 did not spawn all MM-6 units for {self.scenario}: "
            f"got {len(env._obs.observation.raw_data.units)}/{expected}"
        )

    def _read_units(self) -> Tuple[Dict[int, Unit], Dict[int, Unit], int]:
        env = self._env
        reds: Dict[int, Unit] = {}
        blues: Dict[int, Unit] = {}
        for u in env._obs.observation.raw_data.units:
            if float(u.health) <= 0:
                continue
            unit = Unit(
                tag=int(u.tag),
                x=float(u.pos.x),
                y=float(u.pos.y),
                health=float(u.health),
                health_max=max(float(u.health_max), 45.0),
                radius=float(getattr(u, "radius", 0.375)),
                cooldown=float(getattr(u, "weapon_cooldown", 0.0)),
                shield=0.0,
                shield_max=0.0,
                unit_type=1,
                attack_range=5.0,
                is_medivac=False,
                energy=0.0,
            )
            if int(u.owner) == 1:
                reds[unit.tag] = unit
            elif int(u.owner) == 2:
                blues[unit.tag] = unit
        game_loop = int(env._obs.observation.game_loop)
        return reds, blues, game_loop

    def _build_camp_view(
        self,
        camp_name: str,
        allies: Dict[int, Unit],
        enemies: Dict[int, Unit],
        slot_allies: Sequence[int],
        slot_enemies: Sequence[int],
        step_idx: int,
        game_loop: int,
    ) -> CampView:
        obs = Observation(
            friendly=tuple(allies[t] for t in slot_allies if t in allies),
            enemy=tuple(enemies[t] for t in slot_enemies if t in enemies),
            step=step_idx,
            game_loop=game_loop,
            map_height=int(self.map_size),
            influence_scale=float(self._initial_scale),
        )
        agent_tags = tuple(t if t in allies else None for t in slot_allies)
        unit_obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        avail = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        all_coords = [(u.x, u.y) for u in obs.friendly + obs.enemy]
        cx = float(np.mean([p[0] for p in all_coords])) if all_coords else self._target_cx
        cy = float(np.mean([p[1] for p in all_coords])) if all_coords else self._target_cy

        for i, tag in enumerate(slot_allies):
            u = allies.get(tag)
            if u is None:
                avail[i, 0] = 1.0
                continue
            avail[i, 1] = 1.0
            can_n = float(u.y + self.move_amount < self.map_size - 1.0)
            can_s = float(u.y - self.move_amount > 1.0)
            can_e = float(u.x + self.move_amount < self.map_size - 1.0)
            can_w = float(u.x - self.move_amount > 1.0)
            avail[i, 2:6] = [can_n, can_s, can_e, can_w]

            feat = [can_n, can_s, can_e, can_w]
            for j, etag in enumerate(slot_enemies):
                eu = enemies.get(etag)
                if eu is None:
                    feat.extend([0.0, 0.0, 0.0, 0.0, 0.0])
                else:
                    dx = eu.x - u.x
                    dy = eu.y - u.y
                    d = float(np.hypot(dx, dy))
                    in_shoot = 1.0 if d <= self.shoot_range else 0.0
                    if in_shoot:
                        avail[i, 6 + j] = 1.0
                    feat.extend([
                        in_shoot,
                        min(d / self.sight_range, 2.0),
                        np.clip(dx / self.sight_range, -2.0, 2.0),
                        np.clip(dy / self.sight_range, -2.0, 2.0),
                        eu.health / max(eu.health_max, 1.0),
                    ])
            for k, atag in enumerate(slot_allies):
                if k == i:
                    continue
                au = allies.get(atag)
                if au is None:
                    feat.extend([0.0, 0.0, 0.0, 0.0, 0.0])
                else:
                    dx = au.x - u.x
                    dy = au.y - u.y
                    d = float(np.hypot(dx, dy))
                    feat.extend([
                        1.0,
                        min(d / self.sight_range, 2.0),
                        np.clip(dx / self.sight_range, -2.0, 2.0),
                        np.clip(dy / self.sight_range, -2.0, 2.0),
                        au.health / max(au.health_max, 1.0),
                    ])
            feat.extend([u.health / max(u.health_max, 1.0), float(np.clip(u.cooldown / 15.0, 0.0, 1.0))])
            unit_obs[i] = np.asarray(feat, dtype=np.float32)

        g: List[float] = []
        for tag in slot_allies:
            u = allies.get(tag)
            if u is None:
                g.extend([0.0, 0.0, 0.0, 0.0, 0.0])
            else:
                g.extend([
                    u.health / max(u.health_max, 1.0),
                    float(np.clip(u.cooldown / 15.0, 0.0, 1.0)),
                    (u.x - cx) / 16.0,
                    (u.y - cy) / 16.0,
                    1.0,
                ])
        for tag in slot_enemies:
            eu = enemies.get(tag)
            if eu is None:
                g.extend([0.0, 0.0, 0.0, 0.0])
            else:
                g.extend([
                    eu.health / max(eu.health_max, 1.0),
                    (eu.x - cx) / 16.0,
                    (eu.y - cy) / 16.0,
                    1.0,
                ])
        g.append(step_idx / max(float(self.episode_limit), 1.0))
        global_state = np.asarray(g, dtype=np.float32)
        unit_extra = _build_unit_extra(self.n_agents, agent_tags, allies)
        return CampView(
            camp_name=camp_name,
            observation=obs,
            unit_obs=unit_obs,
            unit_extra=unit_extra,
            global_state=global_state,
            avail_actions=avail,
            agent_tags=agent_tags,
        )

    def _actions_to_sc_actions(
        self,
        actions: Sequence[int],
        allies: Dict[int, Unit],
        enemies: Dict[int, Unit],
        slot_allies: Sequence[int],
        slot_enemies: Sequence[int],
    ) -> list:
        out = []
        for i, act in enumerate(actions):
            act = int(act)
            tag = slot_allies[i]
            u = allies.get(tag)
            if u is None or act == 0:
                continue
            if act == 1:
                cmd = self._r_pb.ActionRawUnitCommand(
                    ability_id=self._ability_stop,
                    unit_tags=[tag],
                    queue_command=False,
                )
            elif act == 2:
                cmd = self._r_pb.ActionRawUnitCommand(
                    ability_id=self._ability_move,
                    target_world_space_pos=self._sc_common.Point2D(x=u.x, y=min(self.map_size - 1.0, u.y + self.move_amount)),
                    unit_tags=[tag],
                    queue_command=False,
                )
            elif act == 3:
                cmd = self._r_pb.ActionRawUnitCommand(
                    ability_id=self._ability_move,
                    target_world_space_pos=self._sc_common.Point2D(x=u.x, y=max(1.0, u.y - self.move_amount)),
                    unit_tags=[tag],
                    queue_command=False,
                )
            elif act == 4:
                cmd = self._r_pb.ActionRawUnitCommand(
                    ability_id=self._ability_move,
                    target_world_space_pos=self._sc_common.Point2D(x=min(self.map_size - 1.0, u.x + self.move_amount), y=u.y),
                    unit_tags=[tag],
                    queue_command=False,
                )
            elif act == 5:
                cmd = self._r_pb.ActionRawUnitCommand(
                    ability_id=self._ability_move,
                    target_world_space_pos=self._sc_common.Point2D(x=max(1.0, u.x - self.move_amount), y=u.y),
                    unit_tags=[tag],
                    queue_command=False,
                )
            else:
                e_idx = act - 6
                if 0 <= e_idx < len(slot_enemies) and slot_enemies[e_idx] in enemies:
                    cmd = self._r_pb.ActionRawUnitCommand(
                        ability_id=self._ability_attack,
                        target_unit_tag=int(slot_enemies[e_idx]),
                        unit_tags=[tag],
                        queue_command=False,
                    )
                else:
                    continue
            out.append(self._sc_pb.Action(action_raw=self._r_pb.ActionRaw(unit_command=cmd)))
        return out

    def play_match(
        self,
        red_agent: PKAgentAdapter,
        blue_agent: PKAgentAdapter,
        layout: Layout,
        *,
        audit_mirror: bool = False,
    ) -> Tuple[dict, Optional[dict]]:
        env = self._env
        for attempt in range(3):
            if not self._launched:
                with redirect_stdout(StringIO()):
                    env.reset()
                self._launched = True
            else:
                try:
                    self._clear_and_spawn_mm6()
                except Exception:
                    with redirect_stdout(StringIO()):
                        env.full_restart()
            reds, blues, game_loop = self._read_units()
            if len(reds) == self.n_agents and len(blues) == self.n_enemies:
                break
            with redirect_stdout(StringIO()):
                env.full_restart()
            if attempt == 2:
                raise RuntimeError(f"MM-6 reset failed on {self.scenario}: red={len(reds)} blue={len(blues)}")

        # Sort spatially identical to LegacyMMUnitEnv.reset_round: (x, y, tag)
        self._slot_red_tags = [u.tag for u in sorted(reds.values(), key=lambda u: (u.x, u.y, u.tag))]
        self._slot_blue_tags = [u.tag for u in sorted(blues.values(), key=lambda u: (u.x, u.y, u.tag))]
        while len(self._slot_red_tags) < self.n_agents:
            self._slot_red_tags.append(-1 - len(self._slot_red_tags))
        while len(self._slot_blue_tags) < self.n_enemies:
            self._slot_blue_tags.append(-100 - len(self._slot_blue_tags))

        red_exec = red_agent.for_camp("RED") if isinstance(red_agent, SidePairedPKAdapter) else red_agent
        blue_exec = blue_agent.for_camp("BLUE") if isinstance(blue_agent, SidePairedPKAdapter) else blue_agent
        red_exec.reset()
        blue_exec.reset()

        red_view = self._build_camp_view("RED", reds, blues, self._slot_red_tags, self._slot_blue_tags, 0, game_loop)
        blue_view = self._build_camp_view("BLUE", blues, reds, self._slot_blue_tags, self._slot_red_tags, 0, game_loop)
        self._stalemate.reset(red_view.observation)

        audit_info = None
        if audit_mirror:
            red_pts = sorted((round(u.x, 2), round(u.y, 2)) for u in reds.values())
            blue_pts = sorted((round(u.x, 2), round(u.y, 2)) for u in blues.values())
            audit_info = {
                "arena": "COMMON.SC2Map_MM6_exact",
                "center": [self._target_cx, self._target_cy],
                "red_units": len(red_pts),
                "blue_units": len(blue_pts),
                "paired_mirror_checkpoints": bool(isinstance(red_agent, SidePairedPKAdapter) and isinstance(blue_agent, SidePairedPKAdapter)),
            }

        step_idx = 0
        stalemate_hit = False
        while step_idx < self.episode_limit:
            red_acts = red_exec.select_actions(red_view, step_idx)
            blue_acts = blue_exec.select_actions(blue_view, step_idx)
            for i, a in enumerate(red_acts):
                if red_view.avail_actions[i, a] <= 0.5:
                    raise RuntimeError(f"Illegal RED action {a} from {red_agent.label} on {self.scenario} step {step_idx}")
            for i, a in enumerate(blue_acts):
                if blue_view.avail_actions[i, a] <= 0.5:
                    raise RuntimeError(f"Illegal BLUE action {a} from {blue_agent.label} on {self.scenario} step {step_idx}")

            sc_acts = self._actions_to_sc_actions(red_acts, reds, blues, self._slot_red_tags, self._slot_blue_tags)
            sc_acts.extend(self._actions_to_sc_actions(blue_acts, blues, reds, self._slot_blue_tags, self._slot_red_tags))
            env._controller.actions(self._sc_pb.RequestAction(actions=sc_acts))
            env._controller.step(self.step_mul)
            env._obs = env._controller.observe()
            step_idx += 1

            reds, blues, game_loop = self._read_units()
            red_view = self._build_camp_view("RED", reds, blues, self._slot_red_tags, self._slot_blue_tags, step_idx, game_loop)
            blue_view = self._build_camp_view("BLUE", blues, reds, self._slot_blue_tags, self._slot_red_tags, step_idx, game_loop)
            done = bool(not reds or not blues or step_idx >= self.episode_limit)
            if not done and self.stalemate_window > 0:
                is_stale, _ = self._stalemate.update(red_view.observation)
                if is_stale:
                    stalemate_hit = True
                    done = True
            red_exec.on_step_result(red_acts, 0.0, done, step_idx - 1)
            blue_exec.on_step_result(blue_acts, 0.0, done, step_idx - 1)
            if done:
                break

        red_hp = float(sum(u.effective_health for u in reds.values()))
        blue_hp = float(sum(u.effective_health for u in blues.values()))
        red_won = bool(reds and not blues)
        blue_won = bool(blues and not reds)
        outcome = (
            "win" if red_won
            else "loss" if blue_won
            else "stalemate_draw" if stalemate_hit
            else "timeout" if (reds and blues)
            else "draw"
        )
        row = {
            "scenario": self.scenario,
            "layout": layout.id,
            "red": red_agent.label,
            "blue": blue_agent.label,
            "red_result": outcome,
            "steps": step_idx,
            "red_return": 0.0,
            "blue_return": 0.0,
            "red_hp": round(red_hp, 2),
            "blue_hp": round(blue_hp, 2),
            "hp_margin": round(red_hp - blue_hp, 2),
        }
        return row, audit_info

    def close(self) -> None:
        self._env.close()


def aggregate_pk_results(
    labels: Sequence[str],
    matches: Sequence[dict],
) -> dict:
    """Aggregate reciprocal Red/Blue PK results into a symmetric win-rate matrix and ranking."""
    totals = Counter()
    hp_sum: Dict[Tuple[str, str], float] = Counter()
    hp_cnt: Dict[Tuple[str, str], int] = Counter()

    for m in matches:
        r, b, res = m["red"], m["blue"], m["red_result"]
        totals[(r, b, res)] += 1
        hp_sum[(r, b)] += float(m["hp_margin"])
        hp_cnt[(r, b)] += 1

    pairwise = []
    matrix = {a: {} for a in labels}
    for a in labels:
        for b in labels:
            if a == b:
                matrix[a][b] = None
                continue
            r_w = totals[(a, b, "win")]
            r_l = totals[(a, b, "loss")]
            r_st = totals[(a, b, "stalemate_draw")]
            r_to = totals[(a, b, "timeout")]
            r_d = totals[(a, b, "draw")] + r_to + r_st
            b_w = totals[(b, a, "loss")]
            b_l = totals[(b, a, "win")]
            b_st = totals[(b, a, "stalemate_draw")]
            b_to = totals[(b, a, "timeout")]
            b_d = totals[(b, a, "draw")] + b_to + b_st
            games = r_w + r_l + r_d + b_w + b_l + b_d
            wins = r_w + b_w
            losses = r_l + b_l
            draws = r_d + b_d
            wr = wins / games if games else 0.0
            mean_hp = (
                (hp_sum[(a, b)] - hp_sum[(b, a)]) / max(hp_cnt[(a, b)] + hp_cnt[(b, a)], 1)
            )
            matrix[a][b] = round(wr, 4)
            pairwise.append({
                "policy": a,
                "opponent": b,
                "games": games,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "stalemate_draws": r_st + b_st,
                "timeout_draws": r_to + b_to,
                "win_rate": round(wr, 4),
                "red_wins": r_w,
                "red_games": r_w + r_l + r_d,
                "blue_wins": b_w,
                "blue_games": b_w + b_l + b_d,
                "mean_hp_margin": round(mean_hp, 2),
            })

    ranking = sorted(
        [
            {
                "policy": a,
                "mean_win_rate": round(
                    float(np.mean([matrix[a][b] for b in labels if b != a])) if len(labels) > 1 else 0.0, 4
                ),
            }
            for a in labels
        ],
        key=lambda x: (-x["mean_win_rate"], x["policy"]),
    )
    return {"labels": list(labels), "matrix": matrix, "pairwise": pairwise, "ranking": ranking}


def _isolate_temp_dir(tag: str) -> None:
    tmp_dir = Path(tempfile.gettempdir()) / f"sc2ba_hrl_v2_pk_{tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    tempfile.tempdir = str(tmp_dir)


def _emit_pk_live_status(out_dir: Path, completed_matches: int, total_matches: int) -> None:
    raw = os.environ.get("HRL_V2_STATUS_META")
    if not raw:
        return
    try:
        meta = json.loads(raw)
        payload = {
            **meta,
            "state": "running",
            "steps": int(completed_matches),
            "target_steps": int(total_matches),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(out_dir / "status.json", payload)
    except Exception:
        pass


def parse_args():
    p = argparse.ArgumentParser(description="Run reciprocal head-to-head dual-agent PK in SC2BA.")
    p.add_argument("--scenario", required=True, help="SC2BA scenario name (e.g. 3m, 2s3z)")
    p.add_argument(
        "--agent",
        action="append",
        required=True,
        help="Contender spec '<label>=<kind>:<path_or_name>' (kinds: dyim, qmix, vdn, iql, qtran, coma, mappo, sc2ba). Pass >=2 times.",
    )
    p.add_argument("--layouts", default="standard,offset,diagonal,near", help="Comma-separated layout IDs to evaluate")
    p.add_argument("--repeats", type=int, default=5, help="Repeats per (layout, ordered red-vs-blue pair)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    p.add_argument("--extended-horizon", action="store_true", help="Use extended SC2BA episode step limits")
    p.add_argument("--stalemate-window", type=int, default=0, help="Zero-damage consecutive steps before stalemate_draw")
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    if len(args.agent) < 2:
        raise ValueError("Pass at least two --agent specifications for head-to-head PK.")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _isolate_temp_dir(f"{args.scenario}_{out_dir.name}")

    device = resolve_device(args.device)
    t0 = perf_counter()
    if args.scenario in LEGACY_MM_SCENARIOS:
        arena = LegacyMMDualPKArena(
            args.scenario,
            seed=args.seed,
            stalemate_window=args.stalemate_window,
        )
    else:
        arena = SC2BADualPKArena(
            args.scenario,
            seed=args.seed,
            extended_horizon=args.extended_horizon,
            stalemate_window=args.stalemate_window,
        )
    try:
        wanted = {s.strip() for s in args.layouts.split(",") if s.strip()}
        layouts = [l for l in arena.layouts if l.id in wanted]
        if not layouts:
            layouts = list(arena.layouts)

        adapters: Dict[str, PKAgentAdapter] = {}
        specs_meta: Dict[str, str] = {}
        for raw in args.agent:
            if "=" not in raw:
                raise ValueError(f"Expected --agent label=kind:target, got '{raw}'")
            label, spec = raw.split("=", 1)
            label = label.strip()
            adapters[label] = build_pk_adapter(
                label, spec, scenario=args.scenario, device=device, env_info=arena.env_info
            )
            specs_meta[label] = spec

        labels = list(adapters.keys())
        ordered_pairs = list(itertools.permutations(labels, 2))
        total_expected_matches = len(ordered_pairs) * len(layouts) * int(args.repeats)
        matches: List[dict] = []
        mirror_audit = None
        matches_path = out_dir / "pk_matches.jsonl"

        _emit_pk_live_status(out_dir, 0, total_expected_matches)
        with matches_path.open("w", encoding="utf-8") as f:
            for idx, (red_lbl, blue_lbl) in enumerate(ordered_pairs):
                for layout in layouts:
                    for rep in range(args.repeats):
                        row, audit = arena.play_match(
                            adapters[red_lbl],
                            adapters[blue_lbl],
                            layout,
                            audit_mirror=(mirror_audit is None),
                        )
                        if audit is not None:
                            mirror_audit = audit
                        row["repeat"] = rep
                        matches.append(row)
                        f.write(json_line(row))
                f.flush()
                _emit_pk_live_status(out_dir, len(matches), total_expected_matches)
                print(
                    f"[PK {args.scenario}] completed {idx + 1}/{len(ordered_pairs)}: "
                    f"{red_lbl} (RED) vs {blue_lbl} (BLUE)",
                    flush=True,
                )
    finally:
        arena.close()

    agg = aggregate_pk_results(labels, matches)
    elapsed = round(perf_counter() - t0, 2)
    payload = {
        "format": "hrl-v2-pk-matrix-v1",
        "scenario": args.scenario,
        "seed": args.seed,
        "layouts": [l.id for l in layouts],
        "repeats_per_side": args.repeats,
        "total_matches": len(matches),
        "wall_seconds": elapsed,
        "mirror_audit": mirror_audit,
        "agents": specs_meta,
        **agg,
    }
    write_json(out_dir / "pk_matrix.json", payload)
    write_json(out_dir / "done.json", {
        "scenario": args.scenario,
        "total_matches": len(matches),
        "ranking": agg["ranking"],
        "wall_seconds": elapsed,
    })
    with (out_dir / "pk_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "policy", "opponent", "games", "wins", "losses", "draws",
                "stalemate_draws", "timeout_draws",
                "win_rate", "red_wins", "red_games", "blue_wins", "blue_games", "mean_hp_margin",
            ],
        )
        writer.writeheader()
        writer.writerows(agg["pairwise"])

    print(f"[DONE PK {args.scenario}] {len(matches)} matches in {elapsed}s -> {out_dir}", flush=True)
    for r in agg["ranking"]:
        print(f"  {r['policy']:24s} mean_WR = {r['mean_win_rate'] * 100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
