"""Summarize frozen engine probes using matched weights, opponents, layouts and repeats."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_bytes())


def index_episodes(probe):
    rows = {(e["layout"], e["opponent"], e["repeat"]): e for e in probe["episodes"]}
    if len(rows) != len(probe["episodes"]):
        raise ValueError("Duplicate layout/opponent/repeat observations in the engine probe")
    return rows


def metrics(probe, rows):
    ids = {e["ep_id"] for e in rows}
    wins = sum(e["outcome"] == "win" for e in rows)
    ms = [e["encode_ms"] for e in probe["macro_records"] if e["ep_id"] in ids]
    return {"n": len(rows), "wins": wins, "win_rate_pct": 100 * wins / len(rows),
            "hp_margin": statistics.mean(e["hp_margin"] for e in rows),
            "macro_encode_ms_median": statistics.median(ms), "n_macro_steps": len(ms)}


def summarize(win_dir, linux_dir, dest, historical=False):
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    raw = []
    for win_file in sorted(win_dir.glob("*/probe_result.json")):
        w = load(win_file)
        l = load(linux_dir / w["arm_id"] / "probe_result.json")
        if w["sc2_engine"]["base_build"] != 97425:
            raise ValueError("Unexpected Windows SC2 build")
        wb = w["sc2_engine"]["base_build"]
        lb = l.get("sc2_engine", {}).get("base_build")
        if not historical and lb != 75689:
            raise ValueError("A Linux 4.10 comparison requires engine-reported build 75689")
        if w["fingerprint"] != l["fingerprint"] or w["seed"] != l["seed"]:
            raise ValueError("Different policies")
        wi, li = index_episodes(w), index_episodes(l)
        if len(wi) != 36 or not wi.keys() <= li.keys() or (not historical and wi.keys() != li.keys()):
            raise ValueError("Incomplete matched probe coverage")
        for platform, probe, index, build in (("Windows", w, wi, wb), ("Linux", l, li, lb)):
            matched = [index[k] for k in sorted(wi)]
            records.append({"scenario": w["scenario"], "seed": w["seed"], "platform": platform,
                            "base_build": build or "未记录", "device": probe.get("policy_device", "未记录"),
                            "source_n": len(index), "fingerprint": w["fingerprint"], **metrics(probe, matched)})
            for e in matched:
                raw.append({"scenario": w["scenario"], "seed": w["seed"], "platform": platform,
                            **{k: e[k] for k in ("layout", "opponent", "repeat", "outcome", "hp_margin")}})
    if len(records) != 6:
        raise ValueError("Three weights on both engines are required")
    for name, rows in (("paired_summary.csv", records), ("paired_episodes.csv", raw)):
        with (dest / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    title = "Windows 5.0.16 与历史 Linux 冻结探针对照" if historical else "Windows 5.0.16 与 Linux 4.10 实机对照"
    lines = ["# " + title, "", "每行对应一个冻结权重。每端每个权重 36 局，覆盖 2 种布局、9 种对手、2 次重复。两端策略权重指纹逐一相同。",
             "", "| 场景（种子） | 平台与构建 | 推理设备 | 胜场 / 局数 | 胜率 | 终局平均净血差 HP | 宏步编码中位数 ms |",
             "|---|---|---|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"| {r['scenario']} ({r['seed']}) | {r['platform']} / {r['base_build']} | {r['device']} | "
                     f"{r['wins']}/{r['n']} | {r['win_rate_pct']:.1f}% | {r['hp_margin']:+.2f} | {r['macro_encode_ms_median']:.2f} |")
    lines += ["", "胜率按每局是否获胜计算。血差为终局友方减敌方的存活血量。延迟是这些对局全部宏步的中位数，包含原探针的诊断计算，受到主机与推理设备影响。"]
    if historical:
        lines += ["", "历史 Linux 探针每个权重有 54 局，取与 Windows 相同的重复编号 0、1，共使用 36 局，另 18 局保留在原始数据中。历史文件没有引擎构建元数据。v14 训练日志实测为 B69232，此历史表不能代作 Linux 4.10 的引擎验证。"]
    lines += ["", "逐局数据见 paired_episodes.csv，权重指纹、原始局数与宏步样本数见 paired_summary.csv。"]
    (dest / "引擎对拍.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--linux", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--historical", action="store_true")
    a = p.parse_args()
    summarize(a.windows, a.linux, a.out, a.historical)
