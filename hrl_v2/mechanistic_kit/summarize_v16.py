"""Generate the two checkpoint comparisons from SHA-verified v16 results and frozen v14/v15."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


CORE = ("dyim-v3", "onpolicy-mappo", "pymarl-qmix")
EXTRA = ("pymarl-vdn", "pymarl-iql", "pymarl-qtran", "pymarl-coma")
MM = ("MM4", "MM4m", "MM4dist", "MM4distm", "MM8", "MM8m")
SC = ("3m", "8m", "25m", "2s3z", "3s5z", "1c3s5z", "MMM", "5m_vs_6m",
      "10m_vs_11m", "MMM2", "3s5z_vs_3s6z", "3z_vs_3s", "5z_vs_3s")


def csv_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build(runs):
    batch = runs / "v16_pymarl_baselines"
    meta = json.loads((batch / "backup_audit/remote_sha256.json").read_bytes())
    dest = batch / "comparison"
    dest.mkdir(exist_ok=True)
    individual, grouped = [], []
    for phase, older in (("基础预算", "v14_dyim_v3"), ("续训终局", "v15_anneal_eval")):
        for regime, maps in (("fixed-bot", MM + SC), ("pool-all9", SC)):
            methods = CORE + (("dyim-v3-curr",) if regime == "pool-all9" else ()) + EXTRA
            for scenario in maps:
                for method in methods:
                    vals, episodes = [], []
                    for seed in (101, 202, 303):
                        key = f"{scenario}/{regime}/{method}/seed_{seed}"
                        extra = method in EXTRA
                        name = "report_v14_milestone.json" if extra and phase == "基础预算" else "report.json"
                        path = (batch if extra else runs / older) / "arms" / key / name
                        if extra:
                            owner = meta["canonical_owner"].get(key)
                            if not owner or key + "/" + name not in meta["nodes"][owner]:
                                continue
                        r = json.loads(path.read_bytes())
                        fe = r["final_eval"]
                        wr = 100 * fe["bot_win_rate" if regime == "fixed-bot" else "all9_win_rate"]
                        budget = r.get("milestone_episodes", r.get("train_episodes"))
                        vals.append(wr)
                        episodes.append(budget)
                        individual.append(dict(phase=phase, regime=regime, scenario=scenario, method=method,
                            seed=seed, win_pct=wr, training_episodes=budget, frozen_games=fe["episodes"],
                            near_pct=100*fe["by_layout_win_rate"]["near"] if "near" in fe.get("by_layout_win_rate", {}) else "",
                            hp_margin=fe.get("mean_hp_margin"), source=path.relative_to(runs).as_posix()))
                    grouped.append(dict(phase=phase, regime=regime, scenario=scenario, method=method,
                        n=len(vals), mean_win_pct=mean(vals) if vals else None,
                        sample_sd_pct=stdev(vals) if len(vals)>1 else None,
                        min_budget=min(episodes) if episodes else None, max_budget=max(episodes) if episodes else None))
    csv_file(dest / "各臂冻结结果.csv", individual)
    csv_file(dest / "场景方法对比.csv", grouped)
    lines = ["# v14、v15 与 v16 基线对比", "", f"远端文件校验快照 {meta['captured_utc']}。逐图明细与实跑局数见「场景方法对比.csv」，每个数值的种子与来源见「各臂冻结结果.csv」。",
             "", "下表按地图等权平均冻结胜率。只有组内每张图均收齐三个种子才给出百分比，否则显示已收齐的臂数。固定对手使用 Bot 胜率，九对手池使用 All-9 胜率。分场景 CSV 的标准差采用种子间样本标准差。",
             "", "| 检查点、场景与对手 | DyIM | R-MAPPO | QMIX | VDN | IQL | QTRAN | COMA |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for phase in ("基础预算","续训终局"):
        for label,regime,maps in (("MM-6 固定对手","fixed-bot",MM), ("标准 13 图固定对手","fixed-bot",SC),
                                  ("标准 13 图九对手池","pool-all9",SC)):
            cells = []
            for method in CORE + EXTRA:
                rows = [r for r in grouped if (r["phase"],r["regime"],r["method"])==(phase, regime, method)
                        and r["scenario"] in maps]
                n = sum(r["n"] for r in rows)
                cells.append(f"{mean(r['mean_win_pct'] for r in rows):.2f}%" if n==3*len(maps) else f"{n}/{3*len(maps)} 臂")
            lines.append("| " + " | ".join([phase+" · "+label,*cells])+" |")
    lines += ["", "同一地图、方法、种子的多节点重复运行只计一次，优先完整 CPU 运行，GPU 候补。异版原件和两节点哈希均在 backup_audit。部分方案在相同名义预算下实际局数不同，逐臂列已保留实跑预算。"]
    (dest / "基线对比.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return len(individual), len(grouped)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    print(build(p.parse_args().runs))
