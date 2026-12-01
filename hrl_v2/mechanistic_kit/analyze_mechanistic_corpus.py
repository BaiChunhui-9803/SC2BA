"""Full-corpus offline mechanistic analysis of v14_dyim_v3 & v15_anneal_eval.

Zero subsampling: processes 100% of completed arms, codebook_evolution.jsonl rows,
split_merge_events, structural ablations (396 arms), and IM kernel sensitivities (144 arms).
Saves structured JSON to D:/Binich/project/SC2BA-Lab/hrl_v2/figures/mechanistic_v14_v15/mechanistic_stats_summary.json
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(r"D:\Binich\project\SC2BA-Lab")
OUT_DIR = REPO_ROOT / "hrl_v2" / "figures" / "mechanistic_v14_v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCHES = {
    "v14": REPO_ROOT / "hrl_v2" / "runs" / "v14_dyim_v3" / "arms",
    "v15": REPO_ROOT / "hrl_v2" / "runs" / "v15_anneal_eval" / "arms",
}

SC2BA_CORE5 = ["3m", "2s3z", "MMM", "3s5z", "1c3s5z"]
SC2BA_EXT8 = ["5z_vs_3s", "3z_vs_3s", "8m", "5m_vs_6m", "10m_vs_11m", "3s5z_vs_3s6z", "25m", "MMM2"]
LEGACY_MM6 = ["MM4", "MM4dist", "MM4distm", "MM4m", "MM8", "MM8m"]
ALL_19 = LEGACY_MM6 + SC2BA_CORE5 + SC2BA_EXT8

ABLATION_METHODS = [
    "ab-fixed-k",
    "ab-no-guid",
    "ab-no-im",
    "ab-fixed-im1ch",
    "ab-no-engage",
    "ab-no-unit-fusion",
]
SENS_METHODS = [
    "im-ring",
    "im-gauss-s15",
    "im-gauss-s30",
    "im-gauss-s50",
    "im-ana-weight",
    "im-equal-1ch",
]
SENS_SCENARIOS = ["3m", "2s3z", "MMM", "3s5z"]


def load_json(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def paired_stats(a: np.ndarray, b: np.ndarray, seed: int = 42) -> dict:
    """Compute paired stats for diff = a - b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = int(len(d))
    mean_d = float(np.mean(d)) if n else float("nan")
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    med_d = float(np.median(d)) if n else float("nan")
    iqr_d = float(np.percentile(d, 75) - np.percentile(d, 25)) if n > 1 else 0.0
    if n > 1 and sd_d > 1e-12:
        t_stat, t_p = stats.ttest_rel(a, b)
        cohen_dz = mean_d / sd_d
    else:
        t_stat, t_p, cohen_dz = 0.0, 1.0, 0.0
    # Wilcoxon signed-rank (handle all-zero diffs)
    nonzero = d[np.abs(d) > 1e-12]
    if len(nonzero) >= 3:
        w_stat, w_p = stats.wilcoxon(a, b, zero_method="wilcox")
    elif len(nonzero) > 0:
        w_stat, w_p = float("nan"), float("nan")
    else:
        w_stat, w_p = 0.0, 1.0
    # Bootstrap 95% CI
    rng = np.random.default_rng(seed)
    if n > 1:
        idx = rng.integers(0, n, size=(4000, n))
        boots = d[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    else:
        ci_lo, ci_hi = mean_d, mean_d
    return {
        "n": n,
        "mean_a": float(np.mean(a)) if n else float("nan"),
        "sd_a": float(np.std(a, ddof=1)) if n > 1 else 0.0,
        "mean_b": float(np.mean(b)) if n else float("nan"),
        "sd_b": float(np.std(b, ddof=1)) if n > 1 else 0.0,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "median_diff": med_d,
        "iqr_diff": iqr_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "t_stat": float(t_stat),
        "t_p": float(t_p),
        "wilcoxon_stat": float(w_stat) if not math.isnan(w_stat) else None,
        "wilcoxon_p": float(w_p) if not math.isnan(w_p) else None,
        "cohen_dz": float(cohen_dz),
        "n_better_a": int(np.sum(d > 1e-9)),
        "n_better_b": int(np.sum(d < -1e-9)),
        "n_tie": int(np.sum(np.abs(d) <= 1e-9)),
    }


def scan_batch_reports(arms_root: Path) -> List[dict]:
    records = []
    for rep_path in sorted(arms_root.rglob("report.json")):
        rel = rep_path.relative_to(arms_root).parts
        # Expected: scenario / regime / method / seed_XXX / report.json
        if len(rel) != 5:
            continue
        scenario, regime, method, seed_dir, _ = rel
        seed = int(seed_dir.replace("seed_", ""))
        rep = load_json(rep_path)
        fe = rep.get("final_eval") or {}
        cb = fe.get("codebook_diagnostics") or {}
        # Unified win rate
        wr = fe.get("all9_win_rate")
        if wr is None:
            wr = fe.get("win_rate")
        if wr is None:
            wr = fe.get("bot_win_rate")
        per_opp = fe.get("per_opponent") or {}
        opp_wrs = {k: float(v["win_rate"]) for k, v in per_opp.items() if isinstance(v, dict) and "win_rate" in v}
        # Opponent win-rate dispersion (std across opponents)
        opp_wr_std = float(np.std(list(opp_wrs.values()))) if len(opp_wrs) > 1 else 0.0
        r100_val = rep.get("rolling100_win_rate")
        if r100_val is None:
            r100_val = fe.get("rolling100_win_rate")
        records.append({
            "scenario": scenario,
            "regime": regime,
            "method": method,
            "seed": seed,
            "is_legacy": scenario in LEGACY_MM6,
            "train_episodes": int(rep.get("train_episodes", 0) or 0),
            "target_episodes": int(rep.get("target_episodes", 0) or 0),
            "train_steps": int(rep.get("train_steps", 0) or 0),
            "updates": int(rep.get("updates", 0) or 0),
            "win_rate": float(wr) if wr is not None else float("nan"),
            "algos8_win_rate": float(fe["algos8_win_rate"]) if fe.get("algos8_win_rate") is not None else None,
            "worst3_win_rate": float(fe["worst3_algos_win_rate"]) if fe.get("worst3_algos_win_rate") is not None else None,
            "bot_win_rate": float(fe["bot_win_rate"]) if fe.get("bot_win_rate") is not None else None,
            "rolling100_win_rate": float(r100_val) if r100_val is not None else float("nan"),
            "draw_rate": float(fe.get("draw_rate", 0.0) or 0.0),
            "stalemate_rate": float(fe.get("stalemate_rate", 0.0) or 0.0),
            "timeout_rate": float(fe.get("timeout_rate", 0.0) or 0.0),
            "mean_hp_margin": float(fe.get("mean_hp_margin", 0.0) or 0.0),
            "active_prototypes": int(fe.get("active_prototypes", cb.get("active_prototypes", 0)) or 0),
            "usage_entropy": float(cb.get("usage_entropy", 0.0) or 0.0),
            "mean_td_std": float(cb.get("mean_td_std", 0.0) or 0.0),
            "mean_ret_std": float(cb.get("mean_ret_std", 0.0) or 0.0),
            "mean_spread": float(cb.get("mean_spread", 0.0) or 0.0),
            "total_splits": int(cb.get("total_splits", 0) or 0),
            "total_merges": int(cb.get("total_merges", 0) or 0),
            "total_prunes": int(cb.get("total_prunes", 0) or 0),
            "mean_clusters": float(fe.get("mean_clusters", 0.0) or 0.0),
            "encode_ms_p50": float(fe.get("encode_ms_p50", 0.0) or 0.0),
            "opp_wr_std": opp_wr_std,
            "per_opponent": opp_wrs,
            "has_codebook_jsonl": (rep_path.parent / "codebook_evolution.jsonl").exists(),
            "arm_dir": str(rep_path.parent),
        })
    return records


def analyze_codebook_corpus(arms_root: Path, batch_name: str) -> dict:
    """Parse ALL codebook_evolution.jsonl files in a batch (zero subsampling)."""
    jsonl_files = sorted(arms_root.rglob("codebook_evolution.jsonl"))
    print(f"[{batch_name}] Parsing {len(jsonl_files)} codebook_evolution.jsonl files...")

    grid = np.linspace(0.0, 1.0, 51)
    runs_summary = []
    # For dyim-v3 main trajectories grouped by (scenario, regime)
    traj_store: Dict[Tuple[str, str], Dict[str, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

    # Event-level accumulators (for dyim-v3 main runs)
    event_progress = {"split": [], "merge": [], "prune": []}
    event_pre30_count = Counter()
    event_post30_count = Counter()
    split_scores = []
    split_td_norms = []
    split_ret_norms = []
    split_spreads = []
    # Event-triggered window deltas (window W=5 updates before vs after event)
    # Specifically for dyim-v3 runs
    et_deltas = {
        "split": {"d_td_std": [], "d_ret_std": [], "d_spread": [], "d_entropy": [], "d_k": []},
        "merge": {"d_td_std": [], "d_ret_std": [], "d_spread": [], "d_entropy": [], "d_k": []},
        "prune": {"d_td_std": [], "d_ret_std": [], "d_spread": [], "d_entropy": [], "d_k": []},
    }
    # Post-cap (k_before >= 46) turnover events
    post_cap_events = Counter()
    # Detailed timeline for spotlight scenarios (1c3s5z, 3s5z_vs_3s6z, MMM, MM4, MM8m)
    spotlight_scenarios = {"1c3s5z", "3s5z_vs_3s6z", "MMM", "2s3z", "MM4", "MM8m"}
    spotlight_runs: Dict[str, dict] = {}

    total_rows = 0
    total_events_all_runs = Counter()

    for jf in jsonl_files:
        rel = jf.relative_to(arms_root).parts
        if len(rel) != 5:
            continue
        scenario, regime, method, seed_dir, _ = rel
        seed = int(seed_dir.replace("seed_", ""))

        # Read target_episodes from report.json if available
        rep_path = jf.parent / "report.json"
        target_ep = None
        if rep_path.exists():
            rep = load_json(rep_path)
            target_ep = rep.get("target_episodes") or rep.get("train_episodes")

        rows = []
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        if not rows:
            continue
        # Deduplicate cleanly by episode count (later entries overwrite aborted earlier restarts
        # while preserving continuous 0%->100% history across mid-run checkpoint resumes!)
        by_ep = {}
        for r in rows:
            ep_key = int(r.get("episodes", 0))
            by_ep[ep_key] = r
        rows = [by_ep[k] for k in sorted(by_ep.keys())]
        total_rows += len(rows)

        eps = np.array([float(r.get("episodes", 0)) for r in rows], dtype=float)
        ep_min, ep_max = float(eps[0]), float(eps[-1])
        denom = float(target_ep) if (target_ep and target_ep > 0) else max(ep_max, 1.0)
        if batch_name == "v14":
            prog = np.clip(eps / denom, 0.0, 1.0)
        else:
            # v15 is continuation tail: map relative tail progress 0..1
            span = max(ep_max - ep_min, 1.0)
            prog = np.clip((eps - ep_min) / span, 0.0, 1.0)

        ks = np.array([float(r.get("active_prototypes", 0)) for r in rows], dtype=float)
        ents = np.array([float(r.get("usage_entropy", 0.0)) for r in rows], dtype=float)
        td_stds = np.array([float(r.get("mean_td_std", 0.0)) for r in rows], dtype=float)
        ret_stds = np.array([float(r.get("mean_ret_std", 0.0)) for r in rows], dtype=float)
        spreads = np.array([float(r.get("mean_spread", 0.0)) for r in rows], dtype=float)
        splits = np.array([float(r.get("total_splits", 0)) for r in rows], dtype=float)
        merges = np.array([float(r.get("total_merges", 0)) for r in rows], dtype=float)
        prunes = np.array([float(r.get("total_prunes", 0)) for r in rows], dtype=float)
        r100 = np.array([float(r.get("rolling100_win_rate", 0.0)) for r in rows], dtype=float)

        # Count events
        ev_counter = Counter()
        for idx, r in enumerate(rows):
            evs = r.get("split_merge_events") or []
            p_cur = float(prog[idx])
            for ev in evs:
                etype = str(ev.get("event", ""))
                if etype not in ("split", "merge", "prune"):
                    continue
                ev_counter[etype] += 1
                total_events_all_runs[etype] += 1
                if method == "dyim-v3":
                    event_progress[etype].append(p_cur)
                    if batch_name == "v14":
                        if p_cur < 0.30 - 1e-6:
                            event_pre30_count[etype] += 1
                        else:
                            event_post30_count[etype] += 1
                    if etype == "split":
                        if "score" in ev:
                            split_scores.append(float(ev["score"]))
                        if "td_norm" in ev:
                            split_td_norms.append(float(ev["td_norm"]))
                        if "ret_norm" in ev:
                            split_ret_norms.append(float(ev["ret_norm"]))
                        if "spread" in ev:
                            split_spreads.append(float(ev["spread"]))
                    if idx > 0 and ks[idx - 1] >= 46:
                        post_cap_events[etype] += 1
                    # Local event-triggered window (W=5 updates)
                    w = 5
                    if idx >= w and idx + w < len(rows):
                        et_deltas[etype]["d_td_std"].append(float(np.mean(td_stds[idx + 1:idx + 1 + w]) - np.mean(td_stds[idx - w:idx])))
                        et_deltas[etype]["d_ret_std"].append(float(np.mean(ret_stds[idx + 1:idx + 1 + w]) - np.mean(ret_stds[idx - w:idx])))
                        et_deltas[etype]["d_spread"].append(float(np.mean(spreads[idx + 1:idx + 1 + w]) - np.mean(spreads[idx - w:idx])))
                        et_deltas[etype]["d_entropy"].append(float(np.mean(ents[idx + 1:idx + 1 + w]) - np.mean(ents[idx - w:idx])))
                        et_deltas[etype]["d_k"].append(float(ks[idx] - ks[idx - 1]))

        final_k = int(ks[-1])
        peak_k = int(np.max(ks))
        norm_ent = float(ents[-1] / math.log(final_k)) if final_k > 1 else 0.0
        at_cap_frac = float(np.mean(ks >= 48))
        # First progress reaching >= 45
        hit45_idx = np.where(ks >= 45)[0]
        hit45_prog = float(prog[hit45_idx[0]]) if len(hit45_idx) > 0 else None

        runs_summary.append({
            "scenario": scenario,
            "regime": regime,
            "method": method,
            "seed": seed,
            "n_updates": len(rows),
            "final_k": final_k,
            "peak_k": peak_k,
            "final_entropy": float(ents[-1]),
            "final_norm_entropy": norm_ent,
            "final_td_std": float(td_stds[-1]),
            "final_ret_std": float(ret_stds[-1]),
            "final_spread": float(spreads[-1]),
            "total_splits": int(splits[-1]),
            "total_merges": int(merges[-1]),
            "total_prunes": int(prunes[-1]),
            "turnover": int(merges[-1] + prunes[-1]),
            "at_cap_frac": at_cap_frac,
            "hit45_prog": hit45_prog,
            "events_logged": dict(ev_counter),
        })

        if method == "dyim-v3":
            # Interpolate onto 51-point normalized progress grid
            # Ensure monotonic x for np.interp
            key = (scenario, regime)
            traj_store[key]["k"].append(np.interp(grid, prog, ks))
            traj_store[key]["ent"].append(np.interp(grid, prog, ents))
            traj_store[key]["norm_ent"].append(np.interp(grid, prog, ents / np.maximum(np.log(np.maximum(ks, 2.0)), 1e-6)))
            traj_store[key]["td_std"].append(np.interp(grid, prog, td_stds))
            traj_store[key]["ret_std"].append(np.interp(grid, prog, ret_stds))
            traj_store[key]["spread"].append(np.interp(grid, prog, spreads))
            traj_store[key]["splits"].append(np.interp(grid, prog, splits))
            traj_store[key]["merges"].append(np.interp(grid, prog, merges))
            traj_store[key]["prunes"].append(np.interp(grid, prog, prunes))
            traj_store[key]["r100"].append(np.interp(grid, prog, r100))

            # Store full resolution seed_101 for spotlight scenarios
            if seed == 101 and scenario in spotlight_scenarios and (
                (scenario in LEGACY_MM6 and regime == "fixed-bot")
                or (scenario not in LEGACY_MM6 and regime == "pool-all9")
            ):
                ev_points = []
                for idx, r in enumerate(rows):
                    for ev in (r.get("split_merge_events") or []):
                        ev_points.append({
                            "prog": float(prog[idx]),
                            "update": int(r.get("update", idx)),
                            "event": str(ev.get("event", "")),
                            "k_after": int(ev.get("k_after", ks[idx])),
                        })
                # Downsample dense timeline only for JSON export? No! ~1300 floats is tiny (<100KB), keep ALL points!
                spotlight_runs[f"{scenario}__{regime}"] = {
                    "scenario": scenario,
                    "regime": regime,
                    "seed": seed,
                    "prog": [round(float(x), 5) for x in prog],
                    "k": [int(x) for x in ks],
                    "entropy": [round(float(x), 4) for x in ents],
                    "td_std": [round(float(x), 4) for x in td_stds],
                    "ret_std": [round(float(x), 4) for x in ret_stds],
                    "spread": [round(float(x), 4) for x in spreads],
                    "splits": [int(x) for x in splits],
                    "merges": [int(x) for x in merges],
                    "prunes": [int(x) for x in prunes],
                    "r100": [round(float(x), 4) for x in r100],
                    "events": ev_points,
                }

    # Aggregate dyim-v3 trajectories by (scenario, regime)
    agg_traj = {}
    for (sc, rg), mdict in traj_store.items():
        entry = {"scenario": sc, "regime": rg, "n_seeds": len(mdict["k"])}
        for mname, arrs in mdict.items():
            mat = np.stack(arrs, axis=0)
            entry[f"{mname}_mean"] = [round(float(x), 4) for x in mat.mean(axis=0)]
            entry[f"{mname}_sd"] = [round(float(x), 4) for x in (mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros(mat.shape[1]))]
        agg_traj[f"{sc}__{rg}"] = entry

    # Aggregate dyim-v3 summary by (scenario, regime)
    by_sc_rg: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in runs_summary:
        if r["method"] == "dyim-v3":
            by_sc_rg[(r["scenario"], r["regime"])].append(r)
    scenario_summary = {}
    for (sc, rg), items in sorted(by_sc_rg.items()):
        def ms(field):
            vals = [x[field] for x in items]
            return {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals,
            }
        scenario_summary[f"{sc}__{rg}"] = {
            "scenario": sc,
            "regime": rg,
            "is_legacy": sc in LEGACY_MM6,
            "n_seeds": len(items),
            "final_k": ms("final_k"),
            "peak_k": ms("peak_k"),
            "final_entropy": ms("final_entropy"),
            "final_norm_entropy": ms("final_norm_entropy"),
            "total_splits": ms("total_splits"),
            "total_merges": ms("total_merges"),
            "total_prunes": ms("total_prunes"),
            "turnover": ms("turnover"),
            "at_cap_frac": ms("at_cap_frac"),
            "final_td_std": ms("final_td_std"),
            "final_ret_std": ms("final_ret_std"),
            "final_spread": ms("final_spread"),
        }

    # Event-triggered stats summary
    et_summary = {}
    for etype, dmap in et_deltas.items():
        et_summary[etype] = {"n_events": len(dmap["d_td_std"])}
        for k, vals in dmap.items():
            arr = np.asarray(vals, dtype=float)
            if len(arr) >= 5:
                t_s, t_p = stats.ttest_1samp(arr, 0.0)
                w_s, w_p = stats.wilcoxon(arr) if np.any(np.abs(arr) > 1e-12) else (0.0, 1.0)
                et_summary[etype][k] = {
                    "mean": float(np.mean(arr)),
                    "sd": float(np.std(arr, ddof=1)),
                    "median": float(np.median(arr)),
                    "t_p": float(t_p),
                    "wilcoxon_p": float(w_p),
                }
            else:
                et_summary[etype][k] = {"mean": float(np.mean(arr)) if len(arr) else 0.0, "n": len(arr)}

    # Histogram of event timing in 20 bins [0, 1]
    bins = np.linspace(0.0, 1.0, 21)
    timing_hist = {}
    for etype, plist in event_progress.items():
        hist, _ = np.histogram(plist, bins=bins)
        timing_hist[etype] = {
            "total": len(plist),
            "counts_20bins": [int(x) for x in hist],
            "mean_prog": float(np.mean(plist)) if plist else None,
            "median_prog": float(np.median(plist)) if plist else None,
            "min_prog": float(np.min(plist)) if plist else None,
        }

    return {
        "n_files": len(jsonl_files),
        "total_update_rows": total_rows,
        "total_events_all_runs": dict(total_events_all_runs),
        "dyim_v3_pre30_events": dict(event_pre30_count),
        "dyim_v3_post30_events": dict(event_post30_count),
        "dyim_v3_post_cap_events": dict(post_cap_events),
        "dyim_v3_timing_hist": timing_hist,
        "split_trigger_stats": {
            "n": len(split_scores),
            "score_mean": float(np.mean(split_scores)) if split_scores else None,
            "score_median": float(np.median(split_scores)) if split_scores else None,
            "td_norm_mean": float(np.mean(split_td_norms)) if split_td_norms else None,
            "ret_norm_mean": float(np.mean(split_ret_norms)) if split_ret_norms else None,
            "spread_mean": float(np.mean(split_spreads)) if split_spreads else None,
        },
        "event_triggered_deltas_w5": et_summary,
        "progress_grid": [round(float(x), 4) for x in grid],
        "scenario_summary": scenario_summary,
        "trajectories": agg_traj,
        "spotlight_runs": spotlight_runs,
    }


def analyze_ablations_and_sensitivity(records: List[dict], batch_name: str) -> dict:
    """Compute paired statistics for all structural ablations and IM kernel sensitivities."""
    by_key = {}
    for r in records:
        by_key[(r["scenario"], r["regime"], r["method"], r["seed"])] = r

    # Identify all (scenario, regime, seed) where each ablation exists
    ablation_out = {}
    ab_arm_count = 0
    for m in ABLATION_METHODS:
        m_recs = [r for r in records if r["method"] == m]
        ab_arm_count += len(m_recs)
        groups = {
            "all": [],
            "sc2ba_core5_pool": [],
            "sc2ba_all_pool": [],
            "legacy_mm6_bot": [],
        }
        per_scenario = defaultdict(list)
        for r in m_recs:
            base = by_key.get((r["scenario"], r["regime"], "dyim-v3", r["seed"]))
            if base is None:
                continue
            pair = (r, base)
            groups["all"].append(pair)
            per_scenario[f"{r['scenario']}__{r['regime']}"].append(pair)
            if r["scenario"] in SC2BA_CORE5 and r["regime"] == "pool-all9":
                groups["sc2ba_core5_pool"].append(pair)
            if (not r["is_legacy"]) and r["regime"] == "pool-all9":
                groups["sc2ba_all_pool"].append(pair)
            if r["is_legacy"] and r["regime"] == "fixed-bot":
                groups["legacy_mm6_bot"].append(pair)

        g_stats = {}
        for gname, pairs in groups.items():
            if not pairs:
                continue
            wr_a = [p[0]["win_rate"] for p in pairs]
            wr_b = [p[1]["win_rate"] for p in pairs]
            r100_a = [p[0]["rolling100_win_rate"] for p in pairs]
            r100_b = [p[1]["rolling100_win_rate"] for p in pairs]
            hp_a = [p[0]["mean_hp_margin"] for p in pairs]
            hp_b = [p[1]["mean_hp_margin"] for p in pairs]
            st_a = [p[0]["stalemate_rate"] for p in pairs]
            st_b = [p[1]["stalemate_rate"] for p in pairs]
            g_stats[gname] = {
                "win_rate": paired_stats(wr_a, wr_b),
                "rolling100_win_rate": paired_stats(r100_a, r100_b),
                "mean_hp_margin": paired_stats(hp_a, hp_b),
                "stalemate_rate": paired_stats(st_a, st_b),
                "seed_diffs_wr": [
                    {
                        "scenario": p[0]["scenario"],
                        "regime": p[0]["regime"],
                        "seed": p[0]["seed"],
                        "ab_wr": p[0]["win_rate"],
                        "base_wr": p[1]["win_rate"],
                        "diff_wr": p[0]["win_rate"] - p[1]["win_rate"],
                    }
                    for p in pairs
                ],
            }
        sc_stats = {}
        for sc_key, pairs in sorted(per_scenario.items()):
            wr_a = [p[0]["win_rate"] for p in pairs]
            wr_b = [p[1]["win_rate"] for p in pairs]
            sc_stats[sc_key] = paired_stats(wr_a, wr_b)
        ablation_out[m] = {
            "n_arms": len(m_recs),
            "groups": g_stats,
            "per_scenario": sc_stats,
        }

    # Sensitivity analysis
    sens_out = {}
    sens_arm_count = 0
    for m in SENS_METHODS:
        m_recs = [r for r in records if r["method"] == m]
        sens_arm_count += len(m_recs)
        pairs = []
        per_sc = defaultdict(list)
        for r in m_recs:
            base = by_key.get((r["scenario"], r["regime"], "dyim-v3", r["seed"]))
            if base is None:
                continue
            pairs.append((r, base))
            per_sc[r["scenario"]].append((r, base))
        wr_a = [p[0]["win_rate"] for p in pairs]
        wr_b = [p[1]["win_rate"] for p in pairs]
        r100_a = [p[0]["rolling100_win_rate"] for p in pairs]
        r100_b = [p[1]["rolling100_win_rate"] for p in pairs]
        hp_a = [p[0]["mean_hp_margin"] for p in pairs]
        hp_b = [p[1]["mean_hp_margin"] for p in pairs]
        sc_stats = {}
        for sc, spairs in sorted(per_sc.items()):
            sc_stats[sc] = paired_stats([p[0]["win_rate"] for p in spairs], [p[1]["win_rate"] for p in spairs])
            sc_stats[sc]["values_a"] = [p[0]["win_rate"] for p in spairs]
            sc_stats[sc]["values_b"] = [p[1]["win_rate"] for p in spairs]
        sens_out[m] = {
            "n_arms": len(m_recs),
            "overall_win_rate": paired_stats(wr_a, wr_b),
            "overall_rolling100": paired_stats(r100_a, r100_b),
            "overall_hp_margin": paired_stats(hp_a, hp_b),
            "per_scenario": sc_stats,
            "seed_pairs": [
                {
                    "scenario": p[0]["scenario"],
                    "seed": p[0]["seed"],
                    "sens_wr": p[0]["win_rate"],
                    "base_wr": p[1]["win_rate"],
                    "diff_wr": p[0]["win_rate"] - p[1]["win_rate"],
                }
                for p in pairs
            ],
        }

    # Also store dyim-v3 baseline values for SENS_SCENARIOS
    sens_base = {}
    for sc in SENS_SCENARIOS:
        vals = [by_key[(sc, "pool-all9", "dyim-v3", s)]["win_rate"] for s in (101, 202, 303) if (sc, "pool-all9", "dyim-v3", s) in by_key]
        sens_base[sc] = {
            "mean": float(np.mean(vals)) if vals else float("nan"),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": vals,
        }

    return {
        "batch": batch_name,
        "total_reports": len(records),
        "ablation_arm_count": ab_arm_count,
        "sensitivity_arm_count": sens_arm_count,
        "ablations": ablation_out,
        "sensitivity": sens_out,
        "sensitivity_baseline_dyim_v3": sens_base,
    }


def analyze_v14_vs_v15_anneal(recs_v14: List[dict], recs_v15: List[dict]) -> dict:
    """Compare v14 vs v15 on matching (scenario, regime, method, seed) for over-annealing diagnosis."""
    m14 = {(r["scenario"], r["regime"], r["method"], r["seed"]): r for r in recs_v14}
    m15 = {(r["scenario"], r["regime"], r["method"], r["seed"]): r for r in recs_v15}
    out = {}
    for method in ("dyim-v3", "dyim-v3-curr", "onpolicy-mappo", "pymarl-qmix"):
        for subset_name, cond in [
            ("sc2ba_core5_pool", lambda k: k[0] in SC2BA_CORE5 and k[1] == "pool-all9"),
            ("sc2ba_core5_bot", lambda k: k[0] in SC2BA_CORE5 and k[1] == "fixed-bot"),
            ("legacy_mm6_bot", lambda k: k[0] in LEGACY_MM6 and k[1] == "fixed-bot"),
        ]:
            keys = sorted([k for k in m14 if k[2] == method and cond(k) and k in m15])
            if not keys:
                continue
            wr15 = [m15[k]["win_rate"] for k in keys]
            wr14 = [m14[k]["win_rate"] for k in keys]
            r15 = [m15[k]["rolling100_win_rate"] for k in keys]
            r14 = [m14[k]["rolling100_win_rate"] for k in keys]
            st15 = [m15[k]["stalemate_rate"] for k in keys]
            st14 = [m14[k]["stalemate_rate"] for k in keys]
            std15 = [m15[k]["opp_wr_std"] for k in keys]
            std14 = [m14[k]["opp_wr_std"] for k in keys]
            out[f"{method}__{subset_name}"] = {
                "n": len(keys),
                "frozen_wr": paired_stats(wr15, wr14),
                "rolling100_wr": paired_stats(r15, r14),
                "stalemate_rate": paired_stats(st15, st14),
                "opp_wr_dispersion": paired_stats(std15, std14),
            }
    return out


def main():
    summary = {"batches": {}}
    recs_by_batch = {}
    for bname, root in BATCHES.items():
        recs = scan_batch_reports(root)
        recs_by_batch[bname] = recs
        ab_sens = analyze_ablations_and_sensitivity(recs, bname)
        cb = analyze_codebook_corpus(root, bname)
        summary["batches"][bname] = {
            "ablation_and_sensitivity": ab_sens,
            "codebook": cb,
        }

    summary["v14_vs_v15_anneal"] = analyze_v14_vs_v15_anneal(recs_by_batch["v14"], recs_by_batch["v15"])

    out_path = OUT_DIR / "mechanistic_stats_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved full corpus stats -> {out_path}")

    # Print crisp console digest
    for bname in ("v14", "v15"):
        b = summary["batches"][bname]
        cb = b["codebook"]
        ab = b["ablation_and_sensitivity"]
        print(f"\n================ {bname.upper()} DIGEST ================")
        print(f"Reports: {ab['total_reports']} | Ablation arms: {ab['ablation_arm_count']} | Sens arms: {ab['sensitivity_arm_count']}")
        print(f"Codebook JSONLs: {cb['n_files']} | Total update rows: {cb['total_update_rows']} | All events: {cb['total_events_all_runs']}")
        if bname == "v14":
            print(f"dyim-v3 pre-30% events: {cb['dyim_v3_pre30_events']} | post-30% events: {cb['dyim_v3_post30_events']}")
            print(f"dyim-v3 post-cap (K>=46) events: {cb['dyim_v3_post_cap_events']}")
            print(f"Split trigger stats: {cb['split_trigger_stats']}")
            print("Event-triggered deltas (W=5 updates):")
            for et, evd in cb["event_triggered_deltas_w5"].items():
                print(f"  {et:5s} (n={evd['n_events']:4d}): d_td={evd['d_td_std']['mean']:+.4f} (p={evd['d_td_std'].get('wilcoxon_p', 1):.2e}), "
                      f"d_ret={evd['d_ret_std']['mean']:+.4f} (p={evd['d_ret_std'].get('wilcoxon_p', 1):.2e}), "
                      f"d_spread={evd['d_spread']['mean']:+.4f} (p={evd['d_spread'].get('wilcoxon_p', 1):.2e}), "
                      f"d_H={evd['d_entropy']['mean']:+.4f}")
        def fmt_p(p):
            return f"{p:.4g}" if p is not None else "n/a"
        print("SC2BA Core-5 (pool-all9) Ablations vs dyim-v3:")
        for m in ABLATION_METHODS:
            g = ab["ablations"][m]["groups"].get("sc2ba_core5_pool")
            if g:
                s = g["win_rate"]
                print(f"  {m:18s}: {s['mean_a']*100:5.2f}% vs {s['mean_b']*100:5.2f}% (diff={s['mean_diff']*100:+6.2f} pp, n={s['n']}, W-p={fmt_p(s['wilcoxon_p'])}, t-p={fmt_p(s['t_p'])})")
        print("SC2BA All Pool Ablations vs dyim-v3:")
        for m in ABLATION_METHODS:
            g = ab["ablations"][m]["groups"].get("sc2ba_all_pool")
            if g:
                s = g["win_rate"]
                print(f"  {m:18s}: {s['mean_a']*100:5.2f}% vs {s['mean_b']*100:5.2f}% (diff={s['mean_diff']*100:+6.2f} pp, n={s['n']}, W-p={fmt_p(s['wilcoxon_p'])})")
        print("Legacy MM-6 (fixed-bot) Ablations vs dyim-v3:")
        for m in ABLATION_METHODS:
            g = ab["ablations"][m]["groups"].get("legacy_mm6_bot")
            if g:
                s = g["win_rate"]
                print(f"  {m:18s}: {s['mean_a']*100:5.2f}% vs {s['mean_b']*100:5.2f}% (diff={s['mean_diff']*100:+6.2f} pp, n={s['n']}, W-p={fmt_p(s['wilcoxon_p'])})")
        print("IM Kernel Sensitivity (4 maps x 3 seeds = 12 paired):")
        for m in SENS_METHODS:
            s = ab["sensitivity"][m]["overall_win_rate"]
            print(f"  {m:15s}: {s['mean_a']*100:5.2f}% vs {s['mean_b']*100:5.2f}% (diff={s['mean_diff']*100:+6.2f} pp, n={s['n']}, W-p={fmt_p(s['wilcoxon_p'])})")

    print("\n================ v14 -> v15 ANNEAL DIAGNOSTIC ================")
    for k, v in summary["v14_vs_v15_anneal"].items():
        fw = v["frozen_wr"]
        rw = v["rolling100_wr"]
        print(f"  {k:32s} (n={v['n']:2d}): Frozen {fw['mean_b']*100:5.2f}%->{fw['mean_a']*100:5.2f}% ({fw['mean_diff']*100:+6.2f} pp) | "
              f"R100 {rw['mean_b']*100:5.2f}%->{rw['mean_a']*100:5.2f}% ({rw['mean_diff']*100:+6.2f} pp)")


if __name__ == "__main__":
    main()
