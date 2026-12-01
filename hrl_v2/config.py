"""Configuration dataclasses for DyIM-CHRL (hrl_v2)."""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Optional


def _resolve_default_legacy_map_root() -> Path:
    env_val = os.environ.get("HRL_V2_LEGACY_MM_ROOT")
    if env_val:
        return Path(env_val)
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "third_party" / "legacy_mm" / "experiment_map",
        Path("/data/Share/Student/2020/BaiChunhui/SC2BA-Lab/hrl_v2/third_party/legacy_mm/experiment_map"),
        Path("/data/Share/Student/2020/BaiChunhui/HRL-IMCBS/experiment_map"),
        Path(r"D:\pycharm\PycharmProjects\HRL-IMCBS-test\experiment_map"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[-1]


DEFAULT_SC2BA_PLAN = Path(__file__).resolve().parent.parent / "bch" / "configs" / "v10_all13.json"
DEFAULT_LEGACY_MAP_ROOT = _resolve_default_legacy_map_root()

LEGACY_MM_SCENARIOS = {
    "MM4": {"map_name": "local_enemy_test_1", "filename": "MM4.SC2Map", "n_units": 4, "limit": 312},
    "MM4m": {"map_name": "local_enemy_test_1_mirror", "filename": "MM4m.SC2Map", "n_units": 4, "limit": 312},
    "MM4dist": {"map_name": "MarineMicro_MvsM_4_dist", "filename": "MM4dist.SC2Map", "n_units": 4, "limit": 312},
    "MM4distm": {"map_name": "MarineMicro_MvsM_4_dist_mirror", "filename": "MM4distm.SC2Map", "n_units": 4, "limit": 312},
    "MM8": {"map_name": "MarineMicro_MvsM_8_far", "filename": "MM8.SC2Map", "n_units": 8, "limit": 312},
    "MM8m": {"map_name": "MarineMicro_MvsM_8_far_mirror", "filename": "MM8m.SC2Map", "n_units": 8, "limit": 312},
}

# Extended per-scenario episode step limits (1.8x-2.0x SC2BA defaults) to avoid premature
# timeout draws during genuine kiting/healing battles while StalemateTracker catches true deadlocks.
EXTENDED_SC2BA_LIMITS = {
    "3m": 120,
    "5m_vs_6m": 140,
    "8m": 220,
    "2s3z": 220,
    "3z_vs_3s": 220,
    "5z_vs_3s": 220,
    "25m": 280,
    "3s5z": 280,
    "10m_vs_11m": 280,
    "MMM": 300,
    "1c3s5z": 320,
    "MMM2": 320,
    "3s5z_vs_3s6z": 320,
}

# Scenario-differentiated training episode budgets for v14 (aligned with v13 10-seed convergence audit).
V14_EPISODE_BUDGETS = {
    "MM4": 4000,          # v13 10-seed >=90% @ 739-942 eps
    "MM4dist": 4000,      # v13 10-seed >=90% @ 813-1,488 eps
    "MM4distm": 4000,     # v13 10-seed >=90% @ 724-1,290 eps
    "MM4m": 8000,         # v13 10-seed >=90% @ 1,788-2,099 eps (4x margin)
    "MM8": 10000,         # calibrated via v14 MM8m (DyIM 96% @ 1.2k, MAPPO 95% @ 2.5k, QMIX 95% @ 8.8k)
    "MM8m": 20000,        # already running in v14 core
    "5z_vs_3s": 8000,     # v13 10-seed >=90% @ 1,110-1,285 eps
    "3z_vs_3s": 10000,    # v13 10-seed >=90% @ 993-1,448 eps
    "3m": 12000,
    "8m": 12000,
    "5m_vs_6m": 12000,
    "2s3z": 15000,
    "MMM": 15000,
    "10m_vs_11m": 15000,
    "25m": 15000,
    "MMM2": 15000,
    "3s5z": 20000,
    "1c3s5z": 20000,
    "3s5z_vs_3s6z": 20000,
}


def resolve_extended_limit(scenario: str, default_limit: int, extended: bool) -> int:
    if not extended:
        return int(default_limit)
    if scenario in EXTENDED_SC2BA_LIMITS:
        return int(EXTENDED_SC2BA_LIMITS[scenario])
    # Custom mirrored formations (e.g. 8m_tight, MMM_surrm, 1c3s5z_randm) inherit their base map limit
    for suffix in ("_tightm", "_tight", "_surrm", "_surr", "_randm", "_rand"):
        if scenario.endswith(suffix):
            base = scenario[: -len(suffix)]
            if base in EXTENDED_SC2BA_LIMITS:
                return int(EXTENDED_SC2BA_LIMITS[base])
    return int(default_limit)


def resolve_adaptive_max_clusters(base_max_clusters: int, n_agents: int, adaptive: bool) -> int:
    if not adaptive:
        return int(base_max_clusters)
    return int(max(3, min(6, (int(n_agents) + 3) // 4)))


@dataclass
class HRLv2Config:
    # Scenario & protocol
    scenario: str = "3m"
    regime: str = "pool-all9"  # pool-all9 | fixed-bot | pool-algos8 | fixed-<opp>
    seed: int = 101
    step_mul: int = 8
    device: str = "auto"

    # Multi-channel / Adaptive Tactical Influence Map (ATIF)
    im_size: int = 64
    im_channels: int = 4  # legacy: 4 or 1; ATIF: 4 (I+, I-, E, B) or 1 (I+ - I-)
    im_mode: str = "legacy"  # legacy | none | analytical | learnable
    im_kernel: str = "range_adaptive"  # ring | gaussian | range_adaptive
    im_sigma: float = 3.0  # base spatial bandwidth sigma_0 for Gaussian/range-adaptive IM
    im_weight_mode: str = "learnable"  # equal | analytical | learnable
    use_engage_zone: bool = True  # explicit E(p)=sqrt(I+*I-) channel + cross-attn prior

    # Dual-stream Unit + IM fusion & spatial cross-attention (DyIM-v3)
    use_unit_fusion: bool = False  # True in DyIM-v3: fuse raw entity set + local 5D IM field/grad
    use_im_cross_attn: bool = False  # True in DyIM-v3: Cluster-Query -> IM-Token Cross-Attention
    # Engagement-gated IM activation (dyim-v3-egate): skip/mute IM pre-combat, smoothly ramp
    # IM on across [r_on, r_off]. Supports:
    #   - "unit_adaptive": pairwise R_eff(i,j)=max(r_atk_i, r_atk_j, 2.5), r_on=R_eff+on_margin,
    #                      r_off=R_eff+off_margin -> per-unit gate g_i for local IM & g_global=max_i g_i
    #   - "global": fixed (im_gate_r_on=6.5, im_gate_r_off=10.0) matching SC2BA shoot/sight range
    im_engage_gate: bool = False
    im_gate_mode: str = "unit_adaptive"
    im_gate_r_on: float = 6.5
    im_gate_r_off: float = 10.0
    im_gate_on_margin: float = 1.0
    im_gate_off_margin: float = 4.0
    im_gate_melee_floor: float = 2.5

    # Upper online adaptive state abstraction (IM-CNN + EMA-VQ + Bisim Split/Merge)
    proto_dim: int = 32
    init_prototypes: int = 8
    min_prototypes: int = 4
    max_prototypes: int = 48
    ema_decay: float = 0.98
    commitment_beta: float = 0.25
    bisim_coef: float = 0.20
    reward_pred_coef: float = 0.15
    dynamic_codebook: bool = True
    split_merge_every: int = 4
    split_merge_warmup_frac: float = 0.0  # e.g. 0.30 in v14 to stabilize under opponent switching
    split_cooldown: int = 2
    min_proto_count: float = 16.0
    dead_proto_count: float = 1.5
    dead_proto_age: int = 6
    split_score_threshold: float = 0.35
    merge_dist_threshold: float = 0.22
    merge_value_threshold: float = 0.35
    proto_buffer_size: int = 64

    # Mid-level tactical spatial-role clustering
    macro_interval: int = 4  # tau: upper decision horizon in env steps
    max_clusters: int = 3    # granularity choices M_t in {1..max_clusters}
    adaptive_max_clusters: bool = False  # True in v14: scale M_max in [3, 6] by army size
    cluster_role_weight: float = 0.45
    cluster_hp_weight: float = 0.20
    cluster_kmeans_iters: int = 8

    # Extensible Upper -> Lower guidance interface
    guidance_type: str = "latent_skill"  # latent_skill | continuous_latent
    num_skills: int = 6
    guidance_dim: int = 16
    use_guidance: bool = True  # False = flat MAPPO ablation
    skill_entropy_coef: float = 0.02
    skill_diversity_coef: float = 0.05

    # Lower cluster-conditioned MAPPO + PopArt value normalization
    lower_hidden_dim: int = 64
    critic_hidden_dim: int = 128
    use_popart: bool = False  # True in v14: running mean/std value normalization on critics
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    ppo_epochs: int = 4
    rollout_steps: int = 1024
    minibatch_size: int = 256
    lr_actor: float = 5e-4
    lr_critic: float = 1e-3
    lr_upper: float = 3e-4
    entropy_coef: float = 0.015
    value_coef: float = 0.50
    max_grad_norm: float = 1.0

    # Training & evaluation budgets (supports both legacy step-based and v14 episode-based!)
    train_steps: int = 40000
    eval_every: int = 8000
    train_episodes: int = 0        # > 0 activates episode-based training budget (v14)
    eval_every_episodes: int = 0   # > 0 evaluates every N training episodes (v14)
    rolling_window: int = 100      # rolling-100 training win/draw rate window
    extended_horizon: bool = False # True in v14: use EXTENDED_SC2BA_LIMITS
    stalemate_window: int = 0      # > 0 (e.g. 40) enables zero-damage stalemate early-draw
    eval_init: bool = True
    val_repeats: int = 2
    test_repeats: int = 5
    legacy_eval_episodes: int = 30
    legacy_final_episodes: int = 120
    legacy_episode_limit: Optional[int] = None

    # Optional curriculum warm-start & checkpoint continuation
    curriculum_warmup_frac: float = 0.0
    curriculum_bot_start_prob: float = 0.85
    resume_from: Optional[str] = None

    # v15: Gradual late-stage 3-level temperature/entropy annealing + matched periodic frozen eval
    anneal_tail_episodes: int = 0
    anneal_temp_start: float = 1.0
    anneal_temp_end: float = 0.08
    anneal_entropy_start_frac: float = 1.0
    anneal_entropy_end_frac: float = 0.05
    val_use_test_layouts: bool = False

    # v17: Closed-loop adaptive zero-exploration annealing + best-checkpoint retention
    adaptive_anneal: bool = False
    adaptive_anneal_min_progress: float = 0.25
    adaptive_anneal_force_start_progress: float = 0.72
    adaptive_anneal_target_wr: float = 0.62
    adaptive_anneal_collapse_drop: float = 0.12
    adaptive_anneal_stale_guard: float = 0.18
    adaptive_anneal_cool_rate: float = 0.06
    save_best_checkpoint: bool = True

    # Paths (read-only references to existing configs/maps; outputs always isolated)
    plan_path: str = str(DEFAULT_SC2BA_PLAN)
    legacy_map_root: str = str(DEFAULT_LEGACY_MAP_ROOT)
    legacy_fast_reset: bool = True

    # Per-operation ablations. Older configs keep all three operations enabled.
    enable_split: bool = True
    enable_merge: bool = True
    enable_prune: bool = True

    def is_legacy_mm(self) -> bool:
        return self.scenario in LEGACY_MM_SCENARIOS

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "HRLv2Config":
        valid = {k: v for k, v in payload.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
