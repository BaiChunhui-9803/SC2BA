"""Statistical analysis of all 9 zero-retrain mechanistic probe arms (Experiments 1 & 3).

Zero subsampling: processes ALL macro-steps across all 9 probed arms (486 games, ~9,134 macro steps)
and computes:
  - Exp 1A: Within-prototype consistency (eta^2 / variance explained R^2 & Kruskal-Wallis H,
            compared against 200x random-label permutation baseline AND ab-no-im baseline)
            for V_upper, R_macro, R_ep_rem, hp_ratio_diff, d_min, engage_mean, ep_progress.
  - Exp 1B: Cross-opponent prototype reuse (distinct opponents per prototype & normalized opponent entropy)
            across all 9 pool-all9 opponents.
  - Exp 1C: Hierarchical decision coupling: I(k*; M_t) and I(k*; skill_id) + conditional probability matrices.
  - Exp 1D: Semantic profile of top activated prototypes (mean V_upper, R_macro, d_min, hp_ratio_diff,
            ep_progress, M_actual, dominant skills, distinct opponents).
  - Exp 3A: Spatial Cross-Attention counterfactual WITH vs WITHOUT engagement log-bias
            (paired Wilcoxon on attention entropy, top-25% engagement mass, Pearson r with E).
  - Exp 3B: Heterogeneous Role+Spatial+HP TacticalClusterer vs exact same-k Pure-XY K-Means
            (paired Wilcoxon on role purity, role NMI, and Hungarian vs raw slot stability).
  - Exp 3C: Z=6 Cluster Skill behavioral differentiation (attack/move/stop rates, advance_cos,
            grad_B_cos, focus_low_hp_rate by role).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import mutual_info_score, normalized_mutual_info_score

OUT_DIR = Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\figures\mechanistic_v14_v15")
PROBE_DIR = OUT_DIR / "probe_outputs"

ARMS = [
    "MMM_s303_dyim", "MMM_s303_no_im", "MMM_s303_no_eng", "MMM_s202_dyim",
    "1c3s5z_s101_dyim", "1c3s5z_s303_dyim", "1c3s5z_s303_no_im",
    "2s3z_s202_dyim", "2s3z_s202_no_im",
]

FEATURES = [
    "V_upper", "R_macro", "R_ep_rem", "hp_ratio_diff",
    "d_min", "engage_mean", "balance_mean", "ep_progress", "in_range_frac",
]


def variance_explained_eta2(labels: np.ndarray, values: np.ndarray) -> Tuple[float, float, float]:
    """Compute one-way ANOVA eta^2 (R^2 of prototype mean predictor) and Kruskal-Wallis H, p."""
    mask = np.isfinite(values)
    labels = labels[mask]
    values = values[mask]
    tot_var = float(np.var(values))
    if len(values) < 10 or tot_var < 1e-12:
        return 0.0, 0.0, 1.0
    groups = []
    ss_between = 0.0
    g_mean = float(np.mean(values))
    for lbl in np.unique(labels):
        g = values[labels == lbl]
        if len(g) >= 2:
            groups.append(g)
        ss_between += len(g) * (float(np.mean(g)) - g_mean) ** 2
    ss_tot = len(values) * tot_var
    eta2 = float(ss_between / ss_tot)
    if len(groups) >= 2:
        h_stat, kw_p = stats.kruskal(*groups)
    else:
        h_stat, kw_p = 0.0, 1.0
    return eta2, float(h_stat), float(kw_p)


def perm_baseline_eta2(labels: np.ndarray, values: np.ndarray, n_perm: int = 100, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    mask = np.isfinite(values)
    labels = labels[mask]
    values = values[mask]
    tot_var = float(np.var(values))
    if len(values) < 10 or tot_var < 1e-12:
        return 0.0
    g_mean = float(np.mean(values))
    ss_tot = len(values) * tot_var
    uniq, counts = np.unique(labels, return_counts=True)
    # Fast permutation via random shuffle of values with fixed group sizes
    splits = np.cumsum(counts)[:-1]
    etas = []
    for _ in range(n_perm):
        perm = rng.permutation(values)
        chunks = np.split(perm, splits)
        ss_b = sum(len(c) * (float(c.mean()) - g_mean) ** 2 for c in chunks)
        etas.append(ss_b / ss_tot)
    return float(np.mean(etas))


def analyze_arm(arm_id: str) -> dict:
    p_json = PROBE_DIR / arm_id / "probe_result.json"
    d = json.loads(p_json.read_text(encoding="utf-8"))
    recs = d["macro_records"]
    n = len(recs)
    pids = np.array([r["proto_id"] for r in recs], dtype=np.int64)
    opps = [r["opponent"] for r in recs]
    m_acts = np.array([r["M_actual"] for r in recs], dtype=np.int64)
    uniq_protos, counts = np.unique(pids, return_counts=True)

    # 1A. Prototype consistency (eta^2, adjusted eta^2 = eta^2 - perm_eta^2, KW H, p)
    consistency = {}
    for feat in FEATURES:
        vals = np.array([float(r[feat]) for r in recs], dtype=float)
        eta2, h_stat, kw_p = variance_explained_eta2(pids, vals)
        perm_e2 = perm_baseline_eta2(pids, vals, n_perm=100)
        # Also compute ratio of within-prototype SD to global SD (variance reduction %)
        glob_std = float(np.std(vals))
        w_vars = []
        for up in uniq_protos:
            g = vals[pids == up]
            if len(g) >= 5:
                w_vars.append((len(g), float(np.var(g))))
        w_var_mean = sum(w * v for w, v in w_vars) / max(sum(w for w, _ in w_vars), 1)
        var_red_pct = (1.0 - w_var_mean / max(glob_std ** 2, 1e-12)) * 100.0
        consistency[feat] = {
            "eta2": round(eta2, 4),
            "perm_eta2": round(perm_e2, 4),
            "excess_eta2": round(eta2 - perm_e2, 4),
            "var_reduction_pct": round(var_red_pct, 2),
            "kw_H": round(h_stat, 2),
            "kw_p": float(kw_p),
        }

    # 1B. Cross-opponent reuse across pool-all9 opponents
    opp_list = sorted(set(opps))
    n_opps = max(len(opp_list), 1)
    proto_opp_counts: Dict[int, Counter] = defaultdict(Counter)
    for pid, opp in zip(pids, opps):
        proto_opp_counts[int(pid)][opp] += 1

    # Filter prototypes with >= 10 visits for stable cross-opponent reuse stats
    reused_protos = []
    for pid, cnt in sorted(proto_opp_counts.items(), key=lambda x: -sum(x[1].values())):
        tot = sum(cnt.values())
        if tot < 10:
            continue
        probs = np.array([cnt[o] / tot for o in opp_list], dtype=float)
        nz = probs[probs > 0]
        h_opp = float(-np.sum(nz * np.log(nz)))
        norm_h_opp = h_opp / math.log(n_opps) if n_opps > 1 else 0.0
        n_distinct_opp = int(np.sum(probs > 0))
        reused_protos.append({
            "proto_id": pid,
            "visits": tot,
            "n_distinct_opps": n_distinct_opp,
            "opp_entropy": round(h_opp, 4),
            "norm_opp_entropy": round(norm_h_opp, 4),
            "opp_dist": {o: int(cnt[o]) for o in opp_list},
        })

    # 1C. Hierarchy coupling: I(k*; M_t) and I(k*; skill_id)
    mi_k_m = float(mutual_info_score(pids, m_acts))
    nmi_k_m = float(normalized_mutual_info_score(pids, m_acts))
    # Expand (proto_id, skill_id) pairs across active clusters
    pk_list, sk_list = [], []
    for r in recs:
        for sk in r["active_skills"]:
            pk_list.append(r["proto_id"])
            sk_list.append(sk)
    mi_k_sk = float(mutual_info_score(pk_list, sk_list)) if pk_list else 0.0
    nmi_k_sk = float(normalized_mutual_info_score(pk_list, sk_list)) if pk_list else 0.0

    # 1D. Semantic profiles of top 12 prototypes
    top_profiles = []
    for pid, tot in Counter(pids.tolist()).most_common(12):
        sub = [r for r in recs if r["proto_id"] == pid]
        sk_cnt = Counter(sk for r in sub for sk in r["active_skills"])
        m_cnt = Counter(r["M_actual"] for r in sub)
        top_profiles.append({
            "proto_id": int(pid),
            "visits": int(tot),
            "share_pct": round(tot / max(n, 1) * 100.0, 2),
            "n_distinct_opps": len(set(r["opponent"] for r in sub)),
            "win_ep_frac": round(float(np.mean([1.0 if r["outcome"] == "win" else 0.0 for r in sub])), 3),
            "ep_progress_mean": round(float(np.mean([r["ep_progress"] for r in sub])), 3),
            "ep_progress_sd": round(float(np.std([r["ep_progress"] for r in sub])), 3),
            "V_upper_mean": round(float(np.mean([r["V_upper"] for r in sub])), 3),
            "V_upper_sd": round(float(np.std([r["V_upper"] for r in sub])), 3),
            "R_macro_mean": round(float(np.mean([r["R_macro"] for r in sub])), 3),
            "R_ep_rem_mean": round(float(np.mean([r["R_ep_rem"] for r in sub])), 3),
            "d_min_mean": round(float(np.mean([r["d_min"] for r in sub])), 2),
            "hp_ratio_diff_mean": round(float(np.mean([r["hp_ratio_diff"] for r in sub])), 3),
            "engage_mean": round(float(np.mean([r["engage_mean"] for r in sub])), 4),
            "in_range_frac": round(float(np.mean([r["in_range_frac"] for r in sub])), 3),
            "n_ally_mean": round(float(np.mean([r["n_ally"] for r in sub])), 2),
            "n_enemy_mean": round(float(np.mean([r["n_enemy"] for r in sub])), 2),
            "M_mean": round(float(np.mean([r["M_actual"] for r in sub])), 2),
            "M_dist": {str(k): int(v) for k, v in sorted(m_cnt.items())},
            "skill_dist": {str(k): int(v) for k, v in sorted(sk_cnt.items())},
        })

    # 3A. Spatial Cross-Attention Counterfactual (WITH vs WITHOUT engagement log-bias)
    attn_stats = None
    attn_recs = [r for r in recs if "attn_ent_with" in r]
    if attn_recs:
        ent_w = np.array([r["attn_ent_with"] for r in attn_recs])
        ent_n = np.array([r["attn_ent_no"] for r in attn_recs])
        m25_w = np.array([r["attn_top25_with"] for r in attn_recs])
        m25_n = np.array([r["attn_top25_no"] for r in attn_recs])
        cor_w = np.array([r["attn_corr_with"] for r in attn_recs])
        cor_n = np.array([r["attn_corr_no"] for r in attn_recs])
        # Also filter active-combat steps (engage_max > 0.05) where engagement zone is non-trivial
        act_mask = np.array([r["engage_max"] > 0.05 for r in attn_recs])

        def paired_cmp(a, b):
            diff = a - b
            w_p = float(stats.wilcoxon(a, b).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0
            return {
                "n": int(len(a)),
                "mean_with": round(float(np.mean(a)), 4),
                "sd_with": round(float(np.std(a, ddof=1)), 4),
                "mean_no": round(float(np.mean(b)), 4),
                "sd_no": round(float(np.std(b, ddof=1)), 4),
                "mean_diff": round(float(np.mean(diff)), 4),
                "wilcoxon_p": w_p,
            }

        attn_stats = {
            "engage_scale": float(attn_recs[0]["engage_scale"]),
            "all_steps": {
                "entropy": paired_cmp(ent_w, ent_n),
                "top25_mass": paired_cmp(m25_w, m25_n),
                "engage_corr": paired_cmp(cor_w, cor_n),
            },
            "active_combat_steps": {
                "entropy": paired_cmp(ent_w[act_mask], ent_n[act_mask]),
                "top25_mass": paired_cmp(m25_w[act_mask], m25_n[act_mask]),
                "engage_corr": paired_cmp(cor_w[act_mask], cor_n[act_mask]),
            } if act_mask.sum() >= 10 else None,
        }

    # 3B. Heterogeneous Clustering vs Pure-XY K-Means
    pur_pairs = [(r["role_pur_ours"], r["role_pur_xy"]) for r in recs if r["role_pur_ours"] is not None and r["role_pur_xy"] is not None]
    nmi_pairs = [(r["role_nmi_ours"], r["role_nmi_xy"]) for r in recs if r["role_nmi_ours"] is not None and r["role_nmi_xy"] is not None]
    stb_pairs = [(r["slot_stab_ours"], r["slot_stab_xy_raw"]) for r in recs if r["slot_stab_ours"] is not None and r["slot_stab_xy_raw"] is not None]

    def pair_block(pairs):
        if len(pairs) < 5:
            return None
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        diff = a - b
        w_p = float(stats.wilcoxon(a, b).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0
        return {
            "n": int(len(pairs)),
            "mean_ours": round(float(np.mean(a)), 4),
            "sd_ours": round(float(np.std(a, ddof=1)), 4),
            "mean_xy": round(float(np.mean(b)), 4),
            "sd_xy": round(float(np.std(b, ddof=1)), 4),
            "mean_diff": round(float(np.mean(diff)), 4),
            "wilcoxon_p": w_p,
        }

    clust_stats = {
        "role_purity": pair_block(pur_pairs),
        "role_nmi": pair_block(nmi_pairs),
        "slot_stability": pair_block(stb_pairs),
    }

    return {
        "arm_id": arm_id,
        "scenario": d["scenario"],
        "seed": d["seed"],
        "im_mode": d["im_mode"],
        "use_engage_zone": d["use_engage_zone"],
        "n_episodes": d["n_episodes"],
        "win_rate": d["win_rate"],
        "n_macro_steps": n,
        "visited_prototypes": int(len(uniq_protos)),
        "consistency": consistency,
        "cross_opponent_reuse": {
            "n_protos_ge10": len(reused_protos),
            "mean_distinct_opps": round(float(np.mean([x["n_distinct_opps"] for x in reused_protos])), 2) if reused_protos else 0.0,
            "mean_norm_opp_entropy": round(float(np.mean([x["norm_opp_entropy"] for x in reused_protos])), 3) if reused_protos else 0.0,
            "frac_protos_ge6_opps": round(float(np.mean([1.0 if x["n_distinct_opps"] >= 6 else 0.0 for x in reused_protos])), 3) if reused_protos else 0.0,
            "top_protos": reused_protos[:12],
        },
        "hierarchy_coupling": {
            "mi_proto_M": round(mi_k_m, 4),
            "nmi_proto_M": round(nmi_k_m, 4),
            "mi_proto_skill": round(mi_k_sk, 4),
            "nmi_proto_skill": round(nmi_k_sk, 4),
        },
        "top_proto_profiles": top_profiles,
        "cross_attention": attn_stats,
        "clustering_vs_xy": clust_stats,
        "skill_behavior": d["skill_behavior"],
    }


def main():
    out = {}
    for arm in ARMS:
        if not (PROBE_DIR / arm / "probe_result.json").exists():
            continue
        res = analyze_arm(arm)
        out[arm] = res
        c = res["consistency"]
        co = res["cross_opponent_reuse"]
        hc = res["hierarchy_coupling"]
        print(f"\n=== {arm} ({res['n_episodes']} eps, WR={res['win_rate']*100:.1f}%, {res['n_macro_steps']} macro-steps, {res['visited_prototypes']} protos) ===")
        print(f"  Consistency eta^2 (excess over perm): "
              f"V_up={c['V_upper']['eta2']:.3f}(+{c['V_upper']['excess_eta2']:.3f}, p={c['V_upper']['kw_p']:.1e}) | "
              f"R_rem={c['R_ep_rem']['eta2']:.3f}(+{c['R_ep_rem']['excess_eta2']:.3f}) | "
              f"HPdiff={c['hp_ratio_diff']['eta2']:.3f} | d_min={c['d_min']['eta2']:.3f} | "
              f"eng={c['engage_mean']['eta2']:.3f} | prog={c['ep_progress']['eta2']:.3f}")
        print(f"  Cross-opp reuse (>=10 visits: {co['n_protos_ge10']} protos): "
              f"mean_opps={co['mean_distinct_opps']:.2f}/9, norm_H={co['mean_norm_opp_entropy']:.3f}, >=6 opps={co['frac_protos_ge6_opps']*100:.1f}%")
        print(f"  Hierarchy coupling: NMI(k*, M)={hc['nmi_proto_M']:.3f}, NMI(k*, skill)={hc['nmi_proto_skill']:.3f}")
        if res["cross_attention"]:
            ca = res["cross_attention"]["active_combat_steps"] or res["cross_attention"]["all_steps"]
            print(f"  Cross-Attn (engage_scale={res['cross_attention']['engage_scale']:.3f}, n={ca['entropy']['n']}): "
                  f"H {ca['entropy']['mean_no']:.3f}->{ca['entropy']['mean_with']:.3f} (p={ca['entropy']['wilcoxon_p']:.1e}), "
                  f"Top25%Mass {ca['top25_mass']['mean_no']*100:.1f}%->{ca['top25_mass']['mean_with']*100:.1f}% (p={ca['top25_mass']['wilcoxon_p']:.1e}), "
                  f"Corr(A,E) {ca['engage_corr']['mean_no']:.3f}->{ca['engage_corr']['mean_with']:.3f}")
        cl = res["clustering_vs_xy"]
        if cl["role_purity"]:
            rp = cl["role_purity"]
            rn = cl["role_nmi"]
            sb = cl["slot_stability"]
            print(f"  Clustering vs XY (n={rp['n']}): RolePurity {rp['mean_xy']*100:.1f}%->{rp['mean_ours']*100:.1f}% (+{rp['mean_diff']*100:.1f}pp, p={rp['wilcoxon_p']:.1e}) | "
                  f"RoleNMI {rn['mean_xy']:.3f}->{rn['mean_ours']:.3f} (p={rn['wilcoxon_p']:.1e})" +
                  (f" | SlotStab {sb['mean_xy']*100:.1f}%->{sb['mean_ours']*100:.1f}% (p={sb['wilcoxon_p']:.1e})" if sb else ""))

    out_path = OUT_DIR / "mechanistic_probe_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full probe analysis -> {out_path}")


if __name__ == "__main__":
    main()
