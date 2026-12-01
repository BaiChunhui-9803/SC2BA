"""Zero-training scenario fairness & difficulty calibration tool for custom SC2BA formations.

Solves the key question: "How do we measure side-fairness (symmetry) and tactical difficulty
of brand-new custom formations when no pretrained MARL checkpoints exist for those formations?"

Provides four complementary calibration layers:
  1. ``geometric`` (CPU-only, instant):
       Exact mirror verification, intra/cross-team spacing, initial t=0 weapon-range exposure
       asymmetry between Red and Blue, and spatial compactness vs native SMAC (14.0).
  2. ``heuristic-vs-bot`` (SC2 headless, zero training):
       Runs SC2BA's built-in closest-target heuristic micro (heuristic_ai=True) against
       SC2 Very Hard Bot on mirrored pairs (X, Xm):
         - Pair Mean WR = 0.5 * (WR(X) + WR(Xm)) -> Difficulty Grade
           (<5% BRUTAL, 5-15% HARD, 15-60% IDEAL_SWEET_SPOT, 60-80% MODERATE_EASY, >80% TOO_EASY)
         - Mirror Asymmetry = |WR(X) - WR(Xm)| -> Positional advantage of inner vs outer / left vs right
  3. ``dual-bot`` (SC2 headless, zero training):
       Runs SC2 Very Hard Bot on BOTH Red and Blue (via Bot-vs-Bot on COMMON.SC2Map) across (X, Xm):
       directly measures pure geometric/engine bias independent of RL action discretization
       (symmetric tight/rand maps should sit near 50% +- 5%; surr+surrm should sum near 100%).
  4. ``vs-all9`` (SC2 headless, zero training):
       Probes heuristic micro against all 9 SC2BA opponents (bot + 8 pretrained PyMARL models)
       on custom layouts to verify pretrained opponents fight cleanly without OOD freezing.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .custom_formations import (
    CUSTOM_FORMATIONS,
    CustomFormationSpec,
    V17_ALL_CUSTOM_SCENARIOS,
    get_custom_formation,
)

UNIT_RANGE_BY_NAME: Dict[str, float] = {
    "marine": 5.0,
    "marauder": 6.0,
    "medivac": 4.0,
    "zealot": 0.5,
    "stalker": 6.0,
    "colossus": 6.0,
    "zergling": 0.5,
    "hydralisk": 5.0,
    "baneling": 0.5,
}


def classify_difficulty(pair_mean_wr: float) -> str:
    if pair_mean_wr < 0.05:
        return "BRUTAL"
    if pair_mean_wr < 0.15:
        return "HARD"
    if pair_mean_wr <= 0.60:
        return "IDEAL_SWEET_SPOT"
    if pair_mean_wr <= 0.80:
        return "MODERATE_EASY"
    return "TOO_EASY"


def compute_geometric_metrics(spec: CustomFormationSpec) -> dict:
    """Instant CPU-only geometric fairness & engagement-intensity audit for a custom formation."""
    mirror_spec = CUSTOM_FORMATIONS[spec.mirror_pair]
    mirror_exact = True
    min_pair_d = float("inf")
    min_cross_d = float("inf")
    mean_cross_ds: List[float] = []
    red_t0_in_range: List[float] = []
    blue_t0_in_range: List[float] = []

    for lay, m_lay in zip(spec.layouts, mirror_spec.layouts):
        if lay.red_spawns != m_lay.blue_spawns or lay.blue_spawns != m_lay.red_spawns:
            mirror_exact = False
        r_pts = lay.red_spawns
        b_pts = lay.blue_spawns
        all_pts = [(u, x, y, "R") for u, x, y in r_pts] + [(u, x, y, "B") for u, x, y in b_pts]
        for i, (ui, xi, yi, ci) in enumerate(all_pts):
            for j in range(i + 1, len(all_pts)):
                uj, xj, yj, cj = all_pts[j]
                if "medivac" in (ui, uj) and ui != uj:
                    continue
                d = math.hypot(xi - xj, yi - yj)
                min_pair_d = min(min_pair_d, d)
                if ci != cj:
                    min_cross_d = min(min_cross_d, d)

        # Nearest-enemy distance & t=0 weapon exposure for each combat unit
        r_in, b_in = 0, 0
        r_comb, b_comb = 0, 0
        for ur, rx, ry in r_pts:
            dists = [math.hypot(rx - bx, ry - by) for _, bx, by in b_pts]
            d_near = min(dists)
            mean_cross_ds.append(d_near)
            if ur != "medivac":
                r_comb += 1
                if d_near <= max(UNIT_RANGE_BY_NAME.get(ur, 5.0), 1.0) + 1.0:
                    r_in += 1
        for ub, bx, by in b_pts:
            dists = [math.hypot(bx - rx, by - ry) for _, rx, ry in r_pts]
            d_near = min(dists)
            if ub != "medivac":
                b_comb += 1
                if d_near <= max(UNIT_RANGE_BY_NAME.get(ub, 5.0), 1.0) + 1.0:
                    b_in += 1
        red_t0_in_range.append(r_in / max(r_comb, 1))
        blue_t0_in_range.append(b_in / max(b_comb, 1))

    r_exp = float(np.mean(red_t0_in_range))
    b_exp = float(np.mean(blue_t0_in_range))
    mean_d = float(np.mean(mean_cross_ds))
    return {
        "scenario": spec.name,
        "base_scenario": spec.base_scenario,
        "formation_kind": spec.formation_kind,
        "mirrored": spec.mirrored,
        "mirror_pair": spec.mirror_pair,
        "mirror_exact": mirror_exact,
        "min_pair_dist": round(min_pair_d, 2),
        "min_cross_dist": round(min_cross_d, 2),
        "mean_nearest_enemy_dist": round(mean_d, 2),
        "compactness_vs_native_smac": round(mean_d / 14.0, 3),
        "red_t0_in_range_frac": round(r_exp, 3),
        "blue_t0_in_range_frac": round(b_exp, 3),
        "t0_exposure_asymmetry": round(abs(r_exp - b_exp), 3),
    }


def _make_custom_spawner(env, layout_holder: dict):
    from s2clientprotocol import common_pb2 as sc_common
    from s2clientprotocol import debug_pb2 as d_pb
    from sc2ba.env import Camp

    def _spawn():
        lay = layout_holder["layout"]
        cmds = []
        for camp, spawns, rl_flag in (
            (Camp.RED, lay.red_spawns, env.red_agent_flag),
            (Camp.BLUE, lay.blue_spawns, env.blue_agent_flag),
        ):
            for unit_name, x, y in spawns:
                utid = env._get_unit_type(unit_name, rl_flag)
                cmds.append(
                    d_pb.DebugCommand(
                        create_unit=d_pb.DebugCreateUnit(
                            unit_type=utid,
                            owner=camp.value,
                            pos=sc_common.Point2D(x=float(x), y=float(y)),
                            quantity=1,
                        )
                    )
                )
        env._controller.debug(cmds)
        expected = env.n_red_agents + env.n_blue_agents
        for _ in range(40):
            env._controller.step(1)
            env._obs = env._controller.observe()
            if len(env._obs.observation.raw_data.units) >= expected:
                return

    return _spawn


def run_sc2_calibration_scenario(
    scenario: str,
    *,
    mode: str = "heuristic-vs-bot",
    games: int = 16,
    seed: int = 101,
) -> dict:
    """Run zero-training SC2 calibration (heuristic-vs-bot, dual-bot, or vs-all9) on one scenario."""
    from absl import flags
    from sc2ba.enemycontrol.enemy_control import enemy_name
    from sc2ba.env import Agent, Bot, Camp, StarCraft2BAEnv, difficulties
    from sc2ba.env.starcraft2.maps import get_map_params

    spec = get_custom_formation(scenario)
    if spec is None:
        raise ValueError(f"Unknown custom scenario '{scenario}'.")
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["calibrate_formations"])

    params = get_map_params(spec.base_scenario)
    use_dual_bot = (mode == "dual-bot")
    use_all9 = (mode == "vs-all9")

    if use_dual_bot:
        players = [
            Bot(params["a_race"], Camp.RED.name, difficulties["7"]),
            Bot(params["b_race"], Camp.BLUE.name, difficulties["7"]),
        ]
    else:
        players = [
            Agent(params["a_race"], Camp.RED.name),
            Bot(params["b_race"], Camp.BLUE.name, difficulties["7"]),
        ]

    env = StarCraft2BAEnv(
        map_name=spec.base_scenario,
        players=players,
        seed=seed,
        step_mul=8,
        heuristic_ai=(not use_dual_bot),
        heuristic_rest=True,
        random_enemy=use_all9,
        window_size_x=320,
        window_size_y=240,
    )
    layout_holder = {"layout": spec.layouts[0]}
    env.create_all_units = _make_custom_spawner(env, layout_holder)

    opp_map = {"bot": 0, **{name: code for name, code in enemy_name.items() if code}}
    opponents = tuple(opp_map.keys()) if use_all9 else ("bot",)
    per_opp: Dict[str, dict] = {}
    all_wins, all_losses, all_draws, all_steps = 0, 0, 0, []

    try:
        for opp in opponents:
            ow, ol, od, osteps = 0, 0, 0, []
            n_g = max(1, games // len(opponents)) if use_all9 else games
            for g_idx in range(n_g):
                lay = spec.layouts[g_idx % len(spec.layouts)]
                layout_holder["layout"] = lay
                env.random_enemy_seq = [opp_map[opp]]
                with redirect_stdout(StringIO()):
                    env.reset()
                done = False
                steps = 0
                info = {}
                dummy_acts = [0] * env.n_red_agents
                while not done:
                    _, done, info = env.step(dummy_acts)
                    steps += 1
                osteps.append(steps)
                all_steps.append(steps)
                if info.get("red_battle_won"):
                    ow += 1
                    all_wins += 1
                elif info.get("blue_battle_won"):
                    ol += 1
                    all_losses += 1
                else:
                    od += 1
                    all_draws += 1
            tot_o = max(ow + ol + od, 1)
            per_opp[opp] = {
                "games": tot_o,
                "win_rate": round(ow / tot_o, 4),
                "draw_rate": round(od / tot_o, 4),
                "mean_steps": round(float(np.mean(osteps)), 1),
            }
    finally:
        if getattr(env, "_sc2_proc", None) is not None:
            env.close()

    tot = max(all_wins + all_losses + all_draws, 1)
    return {
        "scenario": scenario,
        "mode": mode,
        "games": tot,
        "win_rate": round(all_wins / tot, 4),
        "loss_rate": round(all_losses / tot, 4),
        "draw_rate": round(all_draws / tot, 4),
        "mean_steps": round(float(np.mean(all_steps)), 1) if all_steps else 0.0,
        "per_opponent": per_opp,
    }


def summarize_mirrored_pairs(results: Sequence[dict]) -> List[dict]:
    """Pair each scenario X with its mirror Xm to compute Pair Fairness & Difficulty Grade."""
    by_name = {r["scenario"]: r for r in results}
    seen = set()
    pairs = []
    for name, res in by_name.items():
        spec = CUSTOM_FORMATIONS.get(name)
        if spec is None or name in seen:
            continue
        pair_name = spec.mirror_pair
        seen.add(name)
        seen.add(pair_name)
        m_res = by_name.get(pair_name)
        wr_a = float(res["win_rate"])
        wr_b = float(m_res["win_rate"]) if m_res is not None else wr_a
        pair_mean = 0.5 * (wr_a + wr_b)
        sym_bias = abs(wr_a - wr_b)
        pairs.append({
            "pair": f"{name} <-> {pair_name}",
            "base_scenario": spec.base_scenario,
            "formation_kind": spec.formation_kind,
            "wr_base": round(wr_a, 4),
            "wr_mirror": round(wr_b, 4),
            "pair_mean_wr": round(pair_mean, 4),
            "mirror_asymmetry": round(sym_bias, 4),
            "difficulty_grade": classify_difficulty(pair_mean),
        })
    return pairs


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate fairness & difficulty of custom SC2BA formations without training.")
    p.add_argument("--mode", choices=["geometric", "heuristic-vs-bot", "dual-bot", "vs-all9"], default="geometric")
    p.add_argument("--scenarios", type=str, default="", help="Comma-separated custom scenarios (default: all 24)")
    p.add_argument("--games", type=int, default=16, help="Episodes per scenario for SC2 modes")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    scenarios = (
        [s.strip() for s in args.scenarios.split(",") if s.strip()]
        if args.scenarios else list(V17_ALL_CUSTOM_SCENARIOS)
    )
    if args.mode == "geometric":
        rows = [compute_geometric_metrics(CUSTOM_FORMATIONS[s]) for s in scenarios]
        payload = {"mode": "geometric", "count": len(rows), "scenarios": rows}
    else:
        rows = [
            run_sc2_calibration_scenario(s, mode=args.mode, games=args.games, seed=args.seed)
            for s in scenarios
        ]
        payload = {
            "mode": args.mode,
            "games_per_scenario": args.games,
            "scenarios": rows,
            "mirrored_pairs": summarize_mirrored_pairs(rows),
        }

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
