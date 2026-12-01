"""CLI entrypoint for isolated DyIM-CHRL (hrl_v2) runs & the 2+2 MVP comparison suite.

Strictly isolated from ``bch/`` and ``bch/runs/``:
  - Uses dedicated TEMP/TMP subdirectories (``sc2ba_hrl_v2_*``)
  - Writes outputs solely under ``D:\\Binich\\project\\SC2BA-Lab\\hrl_v2\\runs\\`` (or --out-dir)
  - Supports SC2BA multi-opponent regimes (pool-all9 vs fixed-bot) on 3m, 2s3z, etc.
  - Supports legacy HRL-IMCBS maps (MM4m, MM8) under the identical atomic-action protocol.
"""

import argparse
import os
from pathlib import Path
import tempfile

from bch.v10_suite import ALL_OPPONENTS, resolve_regime_opponents

from .config import HRLv2Config, LEGACY_MM_SCENARIOS
from .env_adapter import create_env
from .trainer import DyIMCHRLTrainer

DEFAULT_RUNS_ROOT = Path(__file__).resolve().parent / "runs"

# Default 2+2 MVP comparison matrix requested by user:
#   SC2BA (pool-all9 vs fixed-bot): 3m, 2s3z
#   Legacy HRL-IMCBS (built-in):    MM4m, MM8
MVP_2PLUS2_JOBS = (
    ("3m", "pool-all9"),
    ("3m", "fixed-bot"),
    ("2s3z", "pool-all9"),
    ("2s3z", "fixed-bot"),
    ("MM4m", "fixed-bot"),
    ("MM8", "fixed-bot"),
)


def _isolate_temp_dir(tag: str) -> None:
    tmp_dir = Path(tempfile.gettempdir()) / f"sc2ba_hrl_v2_{tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    # gettempdir() above caches the original directory; SC2 uses mkdtemp().
    tempfile.tempdir = str(tmp_dir)


def run_single(cfg: HRLv2Config, out_dir: Path) -> dict:
    tag = f"{cfg.scenario}_{cfg.regime}_s{cfg.seed}".replace(":", "_")
    _isolate_temp_dir(tag)

    env, _meta = create_env(cfg)
    try:
        if cfg.is_legacy_mm():
            train_opps = ("bot",)
            eval_opps = ("bot",)
        else:
            train_opps = resolve_regime_opponents(cfg.regime)
            eval_opps = ALL_OPPONENTS

        trainer = DyIMCHRLTrainer(
            cfg,
            env,
            train_opponents=train_opps,
            eval_opponents=eval_opps,
            out_dir=out_dir,
        )
        if cfg.resume_from:
            trainer.load_checkpoint(Path(cfg.resume_from), load_optimizers=True, load_history=True)
            print(
                f"[RESUME hrl_v2] {cfg.scenario}/{cfg.regime} loaded {cfg.resume_from} "
                f"at step={trainer.total_steps} -> target={cfg.train_steps}",
                flush=True,
            )
        report = trainer.train()
    finally:
        env.close()

    fe = report["final_eval"]
    print(
        f"[DONE hrl_v2] {cfg.scenario} | {cfg.regime} | seed={cfg.seed} | "
        f"all9={fe['all9_win_rate']:.3f} | 8algo={fe['algos8_win_rate']:.3f} | "
        f"worst3={fe['worst3_algos_win_rate']:.3f} | bot={fe['bot_win_rate']} | "
        f"K_final={fe['active_prototypes']} | {report['wall_seconds']}s -> {out_dir}",
        flush=True,
    )
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Run isolated DyIM-CHRL (hrl_v2) experiments.")
    p.add_argument("--scenario", default="3m", help="SC2BA scenario (3m, 2s3z, ...) or Legacy map (MM4m, MM8)")
    p.add_argument("--regime", default="pool-all9", help="pool-all9 | fixed-bot | pool-algos8 | fixed-<opp>")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--train-steps", type=int, default=40000)
    p.add_argument("--eval-every", type=int, default=8000)
    p.add_argument("--train-episodes", type=int, default=0, help=">0 switches training budget from steps to episodes (v14)")
    p.add_argument("--eval-every-episodes", type=int, default=0, help="Evaluation interval in episodes when --train-episodes > 0")
    p.add_argument("--rolling-window", type=int, default=100, help="Rolling window size for training win/draw rate")
    p.add_argument("--extended-horizon", action="store_true", help="Use extended per-map SC2BA step limits (~1.8x-2.0x)")
    p.add_argument("--stalemate-window", type=int, default=0, help="Zero-damage consecutive steps before stalemate_draw (e.g. 40)")
    p.add_argument("--rollout-steps", type=int, default=1024)
    p.add_argument("--im-channels", type=int, choices=[1, 4], default=4)
    p.add_argument("--im-mode", choices=["legacy", "none", "analytical", "learnable"], default="legacy")
    p.add_argument("--im-kernel", choices=["ring", "gaussian", "range_adaptive"], default="range_adaptive")
    p.add_argument("--im-sigma", type=float, default=3.0)
    p.add_argument("--im-weight-mode", choices=["equal", "analytical", "learnable"], default="learnable")
    p.add_argument("--no-engage-zone", action="store_true", help="Disable explicit Engagement Zone E(p) channel & attention bias")
    p.add_argument("--use-unit-fusion", action="store_true", help="Enable dual-stream Raw Entity Set + local 5D ATIF fusion")
    p.add_argument("--use-im-cross-attn", action="store_true", help="Enable Cluster-Query -> IM-Token spatial cross-attention")
    p.add_argument("--im-engage-gate", action="store_true", help="Enable engagement-gated IM activation (off pre-combat, smooth ramp on contact)")
    p.add_argument("--im-gate-mode", choices=["unit_adaptive", "global"], default="unit_adaptive", help="unit_adaptive (pairwise weapon-range) or global fixed (6.5/10.0)")
    p.add_argument("--im-gate-r-on", type=float, default=6.5, help="Global-mode distance threshold for full IM activation (g=1.0)")
    p.add_argument("--im-gate-r-off", type=float, default=10.0, help="Global-mode distance threshold for IM off pre-combat (g=0.0)")
    p.add_argument("--im-gate-on-margin", type=float, default=1.0, help="Unit-adaptive margin above pairwise R_eff for g=1.0")
    p.add_argument("--im-gate-off-margin", type=float, default=4.0, help="Unit-adaptive margin above pairwise R_eff for g=0.0")
    p.add_argument("--im-gate-melee-floor", type=float, default=2.5, help="Unit-adaptive minimum R_eff floor for melee vs melee")
    p.add_argument("--adaptive-max-clusters", action="store_true", help="Scale M_max in [3, 6] by army size")
    p.add_argument("--use-popart", action="store_true", help="Enable PopArt value normalization on upper & lower critics")
    p.add_argument("--split-merge-warmup-frac", type=float, default=0.0, help="Delay Split/Merge until this progress fraction (e.g. 0.30)")
    p.add_argument("--macro-interval", type=int, default=4)
    p.add_argument("--num-skills", type=int, default=6)
    p.add_argument("--guidance-type", choices=["latent_skill", "continuous_latent"], default="latent_skill")
    p.add_argument("--no-dynamic-codebook", action="store_true", help="Disable all prototype operations")
    p.add_argument("--no-split", action="store_true", help="Disable prototype splitting")
    p.add_argument("--no-merge", action="store_true", help="Disable prototype merging")
    p.add_argument("--no-prune", action="store_true", help="Disable dead prototype pruning")
    p.add_argument("--init-prototypes", type=int, choices=range(4, 49), metavar="4..48", default=8)
    p.add_argument("--no-guidance", action="store_true", help="Ablation: flat MAPPO without upper guidance")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--mvp-2plus2",
        action="store_true",
        help="Run the full 2+2 minimal verification suite sequentially (single-worker, zero conflict with v11).",
    )
    p.add_argument("--val-repeats", type=int, default=2)
    p.add_argument("--test-repeats", type=int, default=5)
    p.add_argument("--legacy-eval-episodes", type=int, default=30)
    p.add_argument("--legacy-final-episodes", type=int, default=120)
    p.add_argument("--legacy-episode-limit", type=int, default=None, help="Override legacy MM max step limit (default 312 = 2496 loops)")
    p.add_argument("--resume-from", type=str, default=None, help="Path to checkpoint_final.pt/checkpoint_latest.pt to resume training")
    p.add_argument("--curriculum-warmup-frac", type=float, default=0.0, help="Bot-anchored smooth curriculum warmup fraction for pool-all9 (e.g. 0.25)")
    p.add_argument("--curriculum-bot-start-prob", type=float, default=0.85, help="Initial bot sampling probability during curriculum warmup")
    p.add_argument("--merge-dist-threshold", type=float, default=0.22, help="Dynamic codebook cosine-distance threshold for prototype merging")
    p.add_argument("--anneal-tail-episodes", type=int, default=0, help="v15: cosine 3-level temperature & entropy annealing episodes (0=off)")
    p.add_argument("--anneal-temp-start", type=float, default=1.0, help="Starting sampling temperature")
    p.add_argument("--anneal-temp-end", type=float, default=0.08, help="Final sampling temperature (0.01 for zero-exploration)")
    p.add_argument("--anneal-entropy-start-frac", type=float, default=1.0, help="Initial entropy coef fraction (e.g. 0.05 when resuming v15)")
    p.add_argument("--anneal-entropy-end-frac", type=float, default=0.05, help="Final entropy coef fraction (0.0 for zero-exploration)")
    p.add_argument("--adaptive-anneal", action="store_true", help="v17: closed-loop performance-driven adaptive annealing to 0 exploration")
    p.add_argument("--adaptive-anneal-min-progress", type=float, default=0.25, help="Min budget progress before adaptive cooling starts (0.0 for v15 resume)")
    p.add_argument("--adaptive-anneal-force-start-progress", type=float, default=0.72, help="Progress where gentle convergence floor begins pulling exploration to 0")
    p.add_argument("--adaptive-anneal-target-wr", type=float, default=0.62, help="EMA win-rate threshold triggering smooth cooling")
    p.add_argument("--adaptive-anneal-collapse-drop", type=float, default=0.12, help="EMA drop from peak triggering anti-collapse relaxation")
    p.add_argument("--adaptive-anneal-stale-guard", type=float, default=0.18, help="Rolling stalemate rate triggering anti-collapse relaxation")
    p.add_argument("--adaptive-anneal-cool-rate", type=float, default=0.06, help="Cooling step per adaptive tick")
    p.add_argument("--no-save-best-checkpoint", action="store_true", help="Disable automatic checkpoint_best.pt retention")
    p.add_argument("--val-use-test-layouts", action="store_true", help="v15: periodic frozen eval uses matched standard+near layouts (32-36 games)")
    return p.parse_args()


def main():
    args = parse_args()
    base_kwargs = dict(
        seed=args.seed,
        train_steps=args.train_steps,
        eval_every=args.eval_every,
        train_episodes=args.train_episodes,
        eval_every_episodes=args.eval_every_episodes,
        rolling_window=args.rolling_window,
        extended_horizon=args.extended_horizon,
        stalemate_window=args.stalemate_window,
        rollout_steps=args.rollout_steps,
        im_channels=args.im_channels,
        im_mode=args.im_mode,
        im_kernel=args.im_kernel,
        im_sigma=args.im_sigma,
        im_weight_mode=args.im_weight_mode,
        use_engage_zone=not args.no_engage_zone,
        use_unit_fusion=args.use_unit_fusion,
        use_im_cross_attn=args.use_im_cross_attn,
        im_engage_gate=args.im_engage_gate,
        im_gate_mode=args.im_gate_mode,
        im_gate_r_on=args.im_gate_r_on,
        im_gate_r_off=args.im_gate_r_off,
        im_gate_on_margin=args.im_gate_on_margin,
        im_gate_off_margin=args.im_gate_off_margin,
        im_gate_melee_floor=args.im_gate_melee_floor,
        adaptive_max_clusters=args.adaptive_max_clusters,
        use_popart=args.use_popart,
        split_merge_warmup_frac=args.split_merge_warmup_frac,
        macro_interval=args.macro_interval,
        num_skills=args.num_skills,
        guidance_type=args.guidance_type,
        dynamic_codebook=not args.no_dynamic_codebook,
        enable_split=not args.no_split,
        enable_merge=not args.no_merge,
        enable_prune=not args.no_prune,
        init_prototypes=args.init_prototypes,
        use_guidance=not args.no_guidance,
        device=args.device,
        val_repeats=args.val_repeats,
        test_repeats=args.test_repeats,
        legacy_eval_episodes=args.legacy_eval_episodes,
        legacy_final_episodes=args.legacy_final_episodes,
        legacy_episode_limit=args.legacy_episode_limit,
        resume_from=args.resume_from,
        curriculum_warmup_frac=args.curriculum_warmup_frac,
        curriculum_bot_start_prob=args.curriculum_bot_start_prob,
        merge_dist_threshold=args.merge_dist_threshold,
        anneal_tail_episodes=args.anneal_tail_episodes,
        anneal_temp_start=args.anneal_temp_start,
        anneal_temp_end=args.anneal_temp_end,
        anneal_entropy_start_frac=args.anneal_entropy_start_frac,
        anneal_entropy_end_frac=args.anneal_entropy_end_frac,
        adaptive_anneal=args.adaptive_anneal,
        adaptive_anneal_min_progress=args.adaptive_anneal_min_progress,
        adaptive_anneal_force_start_progress=args.adaptive_anneal_force_start_progress,
        adaptive_anneal_target_wr=args.adaptive_anneal_target_wr,
        adaptive_anneal_collapse_drop=args.adaptive_anneal_collapse_drop,
        adaptive_anneal_stale_guard=args.adaptive_anneal_stale_guard,
        adaptive_anneal_cool_rate=args.adaptive_anneal_cool_rate,
        save_best_checkpoint=not args.no_save_best_checkpoint,
        val_use_test_layouts=args.val_use_test_layouts,
    )

    if args.mvp_2plus2:
        root = args.out_dir or (DEFAULT_RUNS_ROOT / f"mvp_2plus2_seed{args.seed}")
        for scenario, regime in MVP_2PLUS2_JOBS:
            job_dir = root / scenario / regime / f"seed_{args.seed}"
            if (job_dir / "done.json").exists():
                print(f"[SKIP completed] {job_dir}", flush=True)
                continue
            cfg = HRLv2Config(scenario=scenario, regime=regime, **base_kwargs)
            run_single(cfg, job_dir)
        return

    regime = "fixed-bot" if args.scenario in LEGACY_MM_SCENARIOS else args.regime
    cfg = HRLv2Config(scenario=args.scenario, regime=regime, **base_kwargs)
    out_dir = args.out_dir or (DEFAULT_RUNS_ROOT / cfg.scenario / cfg.regime / f"seed_{cfg.seed}")
    run_single(cfg, out_dir)


if __name__ == "__main__":
    main()
