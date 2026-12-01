"""Paired run-level analyses for the independent operations, fixed capacities and continuations."""
import argparse
import csv
from collections import Counter
from itertools import product
import json
from math import log
from pathlib import Path
from statistics import mean, median, stdev

from scipy.stats import rankdata
from hrl_v2.platform_evidence import arm_platform, matching_engines

from .codebook_followups import CORE5, OPS, OPS_MAPS, SEEDS, V14, V18, V19, V20, arm_key, read


def export_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def exact_signed_rank(differences):
    # Use integer win-count differences to preserve real ties in the 108-game endpoint.
    nonzero = [x for x in differences if x]
    if not nonzero:
        return 0.0, 1.0, 0
    ranks = rankdata([abs(d) for d in nonzero], method="average")
    total = sum(ranks)
    observed = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    stat = min(observed, total - observed)
    extreme = 0
    for plus in product((0, 1), repeat=len(ranks)):
        t = sum(x * y for x, y in zip(plus, ranks))
        extreme += min(t, total - t) <= stat
    return float(stat), extreme / (2 ** len(nonzero)), len(nonzero)


def holm(pvalues):
    out = [0.0] * len(pvalues)
    highest = 0.0
    for i, idx in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        highest = max(highest, min(1.0, (len(pvalues) - i) * pvalues[idx]))
        out[idx] = highest
    return out


def arm_path(runs, batch, scenario, method, seed):
    path = runs / batch / "arms" / arm_key(scenario, method, seed)
    if not (path / "done.json").is_file():
        raise FileNotFoundError(f"Awaiting final result: {path}")
    return path


def first_observed_cap(path, report):
    """Resolve interleaved attempts against the final checkpoint's counters and diagnostics.

    Parent update, step, completed episode and three cumulative event counts must agree.
    If valid paths disagree about the first capped update, don't publish a turnover rate.
    """
    diag = report["final_eval"]["codebook_diagnostics"]
    count_keys = tuple("total_" + op + "s" for op in OPS)
    target = (report["updates"], report["train_steps"], report["train_episodes"],
              *(diag[key] for key in count_keys))
    paths = {(0, 0, 0, 0, 0, 0): {None}}
    terminal = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            events = Counter(e["event"] for e in row["split_merge_events"])
            previous = (row["update"]-1, row["steps"]-row["lower_samples"],
                        row["episodes"]-row["episodes_finished"],
                        *(row[k]-events[op] for k,op in zip(count_keys, OPS)))
            if previous not in paths:
                continue
            outcomes = paths[previous].copy()
            if row["active_prototypes"] == report["config"]["max_prototypes"] and None in outcomes:
                outcomes.remove(None)
                outcomes.add((row["update"], row["episodes"], row["total_splits"]))
            now = (row["update"], row["steps"], row["episodes"], *(row[k] for k in count_keys))
            paths.setdefault(now, set()).update(outcomes)
            if (now == target and row["active_prototypes"] == diag["active_prototypes"]
                    and row["usage_entropy"] == diag["usage_entropy"]):
                terminal.update(outcomes)
    if len(terminal) != 1:
        raise ValueError(f"Cannot uniquely resolve first cap from the validated endpoint: {path}")
    return terminal.pop()


def load_metrics(runs, path, method):
    report = read(path / "report.json")
    cfg, fe = report["config"], report["final_eval"]
    assert report["regime"] == "pool-all9" and fe["episodes"] == 108
    final = fe["codebook_diagnostics"]
    k_end = final["active_prototypes"]
    at_cap = first_observed_cap(path / "codebook_evolution.jsonl", report)
    splits = final["total_splits"] - at_cap[2] if at_cap else 0
    after_updates = report["updates"] - at_cap[0] if at_cap else 0
    if method.startswith("ab-no-") and method[6:] in OPS:
        op = method[6:]
        assert cfg.get("enable_" + op) is False and final["total_" + op + "s"] == 0
    if method.startswith("ab-fixed-k"):
        assert not cfg["dynamic_codebook"] and k_end == cfg["init_prototypes"]
    return dict(scenario=report["scenario"], seed=report["seed"], method=method,
                source=path.relative_to(runs).as_posix(), **arm_platform(runs,path,report),
                budget=report["train_episodes"], eval_games=fe["episodes"],
                wins=round(fe["all9_win_rate"]*fe["episodes"]), all9_pct=100*fe["all9_win_rate"],
                near_pct=100*fe["by_layout_win_rate"]["near"], hp_margin=fe["mean_hp_margin"],
                k_final=k_end, entropy_nats=final["usage_entropy"], entropy_util=final["usage_entropy"]/log(k_end),
                total_splits=final["total_splits"], total_merges=final["total_merges"], total_prunes=final["total_prunes"],
                ever_at_cap=int(at_cap is not None), first_cap_episode=at_cap[1] if at_cap else "",
                post_cap_updates=after_updates, post_cap_splits=splits,
                splits_per_100_postcap_updates=100*splits/after_updates if after_updates else None)


def operations(runs, dest):
    rows, paired, tests, anchors = [], [], [], []
    for scenario in OPS_MAPS:
        for seed in SEEDS:
            ref = load_metrics(runs, arm_path(runs, V14, scenario, "dyim-v3", seed), "dyim-v3")
            rows.append(ref)
            for method in [*("ab-no-" + o for o in OPS), "ab-fixed-k"]:
                batch = V14 if method == "ab-fixed-k" and scenario != "3s5z_vs_3s6z" else V18
                r = load_metrics(runs, arm_path(runs, batch, scenario, method, seed), method)
                assert r["budget"] == ref["budget"]
                rows.append(r)
                same_engine = matching_engines(ref,r)
                same_device = ref["device"] == r["device"] and ref["device"] not in ("unknown","auto")
                paired.append(dict(scenario=scenario, seed=seed, method=method,
                    full_source=ref["source"], comparison_source=r["source"],
                    full_host_os=ref["host_os"], full_device=ref["device"], full_sc2_version=ref["sc2_version"],
                    full_base_build=ref["base_build"], comparison_host_os=r["host_os"], comparison_device=r["device"],
                    comparison_sc2_version=r["sc2_version"], comparison_base_build=r["base_build"],
                    same_engine=same_engine, same_device=same_device, primary_pair=same_engine and same_device,
                    delta_wins=ref["wins"]-r["wins"], delta_all9_pp=ref["all9_pct"]-r["all9_pct"],
                    delta_k=ref["k_final"]-r["k_final"], delta_entropy_util=ref["entropy_util"]-r["entropy_util"]))
                wdir=runs/V19/"arms"/arm_key(scenario,"dyim-v3-win-anchor",seed)
                if r["host_os"]=="Windows" and (wdir/"done.json").exists():
                    anchor=load_metrics(runs,wdir,"dyim-v3-win-anchor")
                    if matching_engines(anchor,r) and anchor["device"]==r["device"] and anchor["budget"]==r["budget"]:
                        anchors.append(dict(scenario=scenario,seed=seed,method=method,host_os=r["host_os"],
                            device=r["device"],sc2_version=r["sc2_version"],full_source=anchor["source"],
                            comparison_source=r["source"],delta_all9_pp=anchor["all9_pct"]-r["all9_pct"]))
    for op in OPS:
        all_pairs = [r for r in paired if r["method"] == "ab-no-"+op]
        subset = [r for r in all_pairs if r["primary_pair"]]
        wr = [r["delta_all9_pp"] for r in subset]
        w, p, nonzero = exact_signed_rank([r["delta_wins"] for r in subset])
        tests.append(dict(operation=op, n_all=len(all_pairs), n_pairs=len(wr), n_nonzero=nonzero,
                          n_cross_or_unknown=len(all_pairs)-len(subset),
                          mean_full_minus_ablated_pp=mean(wr) if wr else None,
                          sd_pp=stdev(wr) if len(wr)>1 else None,
                          median_pp=median(wr) if wr else None, W=w, p_exact=p if wr else None))
    # Reserve all three comparisons in the Holm family even when one is not estimable.
    for t, adjusted in zip(tests, holm([t["p_exact"] if t["p_exact"] is not None else 1.0 for t in tests])):
        t["p_holm"] = adjusted if t["p_exact"] is not None else None
    export_csv(dest / "arms.csv", rows)
    export_csv(dest / "paired_effects.csv", paired)
    export_csv(dest / "wilcoxon_holm.csv", tests)
    if anchors:export_csv(dest/"windows_same_engine_ablation_pairs.csv",anchors)
    return rows, tests


def capacity(runs, dest):
    rows = []
    for scenario in OPS_MAPS[:2]:
        for seed in SEEDS:
            for method in ("ab-fixed-k","ab-fixed-k16","ab-fixed-k32","ab-fixed-k48","dyim-v3"):
                batch = V14 if method in ("ab-fixed-k","dyim-v3") else V19
                rows.append(load_metrics(runs, arm_path(runs, batch, scenario, method, seed), method))
    export_csv(dest / "capacity_arms.csv", rows)
    anchors = []
    pairs = []
    for sc in OPS_MAPS[:2]:
        for se in SEEDS:
            anchor_dir = runs / V19 / "arms" / arm_key(sc,"dyim-v3-win-anchor",se)
            if not (anchor_dir/"done.json").is_file():
                continue
            a = load_metrics(runs,anchor_dir,"dyim-v3-win-anchor")
            anchors.append(a)
            for r in rows:
                if (r["scenario"],r["seed"]) != (sc,se) or r["method"] not in ("ab-fixed-k16","ab-fixed-k32","ab-fixed-k48"):
                    continue
                if matching_engines(a,r) and a["device"] == r["device"] and a["budget"]==r["budget"]:
                    pairs.append(dict(scenario=sc,seed=se,method=r["method"],host_os=r["host_os"],device=r["device"],
                                      sc2_version=r["sc2_version"],full_source=a["source"],fixed_source=r["source"],
                                      full_minus_fixed_pp=a["all9_pct"]-r["all9_pct"]))
    if anchors: export_csv(dest/"windows_full_anchors.csv",anchors)
    if pairs: export_csv(dest/"windows_same_engine_capacity_pairs.csv",pairs)
    return rows


def annealing(runs, dest):
    rows = []
    for scenario in CORE5:
        for seed in SEEDS:
            ref = arm_path(runs, V14, scenario, "dyim-v3", seed)
            base = read(ref / "report.json")["train_episodes"]
            for label, batch, method in (("base",V14,"dyim-v3"),("aggressive","v15_anneal_eval","dyim-v3"),
                                         ("gentle",V20,"dyim-v3-t040")):
                d = arm_path(runs, batch, scenario, method, seed)
                report = read(d/"report.json")
                platform_fields = arm_platform(runs,d,report)
                points = [("terminal",report["final_eval"],report["train_episodes"])]
                if label != "base":
                    # MAPPO and SC2 can finish a rollout slightly past a nominal boundary.
                    # Use the first scheduled freeze at/after +3000; report its actual offset.
                    with (d/"frozen_eval_500.jsonl").open(encoding="utf-8") as f:
                        freezes = [json.loads(line) for line in f if line.strip()]
                    matched = next((x for x in freezes if x["checkpoint_episodes"] >= base+3000
                                    and x["checkpoint_episodes"] < base+3500),None)
                    if matched is None:
                        raise ValueError(f"Missing +3000 periodic freeze: {d}")
                    points.append(("periodic_3000",matched,matched["checkpoint_episodes"]))
                for point,fe,budget in points:
                    r100 = fe.get("rolling100_win_rate")
                    if r100 is None and point=="terminal":
                        r100=report.get("rolling100_win_rate")
                    rows.append(dict(scenario=scenario,seed=seed,regime="pool-all9",schedule=label,point=point,
                        **platform_fields,
                        source=d.relative_to(runs).as_posix(),additional_episodes=budget-base,games=fe["episodes"],
                        temp=fe.get("anneal_temp",1.0 if label=="base" else report["config"]["anneal_temp_end"]),
                        rolling100_pct=100*r100 if r100 is not None else None,all9_pct=100*fe["all9_win_rate"],
                        near_pct=100*fe["by_layout_win_rate"]["near"]))
    export_csv(dest / "anneal_paired.csv", rows)
    report_lines = ["# 温和尾部退火的配对冻结评估", "",
                    "每个设置包含核心五图与 101、202、303 三个种子，共 15 组配对。v15 与 v20 均从同一个 v14 权重追加 4,000 局，终局冻结各 108 局。v15 使用 Linux B69232，Windows v20 使用 B97425。跨引擎差同时包含采样日程与引擎影响，每臂的平台、设备和实测构建号见 CSV。",
                    "", "| 方案与检查点 | 追加训练局数（范围） | 每次冻结局数 | 训练 Rolling-100 均值 | All-9 冻结均值 | 未见近距布局均值 |",
                    "|---|---:|---:|---:|---:|---:|"]
    labels = {"base":"v14 起点","aggressive":"v15 强退火","gentle":"v20 温和退火"}
    for schedule, point in (("base","terminal"),("aggressive","periodic_3000"),("gentle","periodic_3000"),
                             ("aggressive","terminal"),("gentle","terminal")):
        group = [r for r in rows if (r["schedule"],r["point"]) == (schedule,point)]
        assert len(group)==15
        offsets = [r["additional_episodes"] for r in group]
        games = sorted({r["games"] for r in group})
        r100 = [r["rolling100_pct"] for r in group if r["rolling100_pct"] is not None]
        rlabel = (f"{mean(r100):.2f}% (n={len(r100)})" if r100 else "未记录")
        report_lines.append(f"| {labels[schedule]} · {'周期' if point=='periodic_3000' else '终局'} | "
                            f"{min(offsets)}–{max(offsets)} | {','.join(map(str,games))} | {rlabel} | "
                            f"{mean(r['all9_pct'] for r in group):.2f}% | {mean(r['near_pct'] for r in group):.2f}% |")
    report_lines += ["", "两侧每 500 局执行周期冻结；保留 +3,000 局的实际温度与冻结点。+4,000 局强退火终点 T=0.08、温和终点 T=0.40（熵缩放 0.30），以相同的 108 局评估对齐最终预算。跨引擎对照只作描述。",
                     "", "每局和宏步不作为独立训练样本。每个种子的预算、实际温度、冻结局数、训练胜率和近距布局胜率均可从 anneal_paired.csv 核查。逐图端点差与变化方向如下。",
                     "", "| 场景 | 温和终局 − v14 训练胜率（pp） | 温和终局 − v14 近距冻结（pp） | 温和 − 强退火约 +3k 近距冻结（pp） |","|---|---:|---:|---:|"]
    indexed={(r["scenario"],r["seed"],r["schedule"],r["point"]):r for r in rows}
    terminal_pairs=[]
    for sc in CORE5:
        distances=[]
        for se in SEEDS:
            base=indexed[sc,se,"base","terminal"]; end=indexed[sc,se,"gentle","terminal"]
            mild=indexed[sc,se,"gentle","periodic_3000"]; strong=indexed[sc,se,"aggressive","periodic_3000"]
            prior_end=indexed[sc,se,"aggressive","terminal"]
            assert end["additional_episodes"]==prior_end["additional_episodes"]==4000
            assert end["games"]==prior_end["games"]==108
            terminal_pairs.append(dict(scenario=sc,seed=se,extra_episodes=4000,frozen_games=108,
                v15_host_os=prior_end["host_os"],v15_device=prior_end["device"],v15_sc2_version=prior_end["sc2_version"],
                v20_host_os=end["host_os"],v20_device=end["device"],v20_sc2_version=end["sc2_version"],
                same_engine=matching_engines(prior_end,end),delta_all9_pp=end["all9_pct"]-prior_end["all9_pct"],
                delta_near_pp=end["near_pct"]-prior_end["near_pct"]))
            distances.append((end["rolling100_pct"]-base["rolling100_pct"] if end["rolling100_pct"] is not None
                              and base["rolling100_pct"] is not None else None,
                              end["near_pct"]-base["near_pct"], mild["near_pct"]-strong["near_pct"]))
        delta=[]
        for col in zip(*distances):
            v=[x for x in col if x is not None]
            delta.append(f"{mean(v):+.2f} (n={len(v)})" if v else "未记录")
        report_lines.append("| "+" | ".join([sc,*delta])+" |")
    (dest/"温和退火对照.md").write_text("\n".join(report_lines)+"\n",encoding="utf-8")
    export_csv(dest/"paired_effects.csv",terminal_pairs)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("operations","capacity","annealing"))
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    {"operations":operations,"capacity":capacity,"annealing":annealing}[a.study](a.runs,a.out)
