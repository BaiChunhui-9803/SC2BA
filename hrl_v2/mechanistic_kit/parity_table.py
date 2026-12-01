"""Summarize frozen engine probes using matched weights, opponents, layouts and repeats."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from hrl_v2.platform_evidence import arm_platform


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


def device_engine_tables(win_dir, cpu_dir, runs, frames_file, dest):
    frame_rows = load(frames_file)["verifications"]
    by_arm = {}
    for row in frame_rows:
        assert row["fingerprint_match"] and all(row[m]==1 for m in
            ("proto_match_rate","gran_match_rate","skill_match_rate","action_match_rate"))
        by_arm[row["arm_id"]] = row["n_frames"]
    lines=["", "## 固定引擎，比较 CPU 与 CUDA", "",
           f"离线回放覆盖 {len(by_arm)} 个不同权重、{sum(by_arm.values())} 个不同帧。CPU 与 CUDA 的原型、粒度、技能和原子动作均与历史参考 100% 匹配。同一帧在两个设备上回放只计一帧。",
           "", "| Windows 场景 | 胜负一致 / 配对局数 | CPU / CUDA 胜场 | 终局血差平均绝对差 HP | CPU / CUDA 宏步中位数 ms |",
           "|---|---:|---:|---:|---:|"]
    engine_rows=[]
    for wf in sorted(win_dir.glob("*/probe_result.json")):
        w=load(wf);c=load(cpu_dir/w["arm_id"]/"probe_result.json")
        assert w["fingerprint"]==c["fingerprint"] and w["sc2_engine"]["base_build"]==c["sc2_engine"]["base_build"]==97425
        wi,ci=index_episodes(w),index_episodes(c)
        assert wi.keys()==ci.keys() and len(wi)==36
        win,cpu=metrics(w,list(wi.values())),metrics(c,list(ci.values()))
        matches=sum(wi[k]["outcome"]==ci[k]["outcome"] for k in wi)
        h=statistics.mean(abs(wi[k]["hp_margin"]-ci[k]["hp_margin"]) for k in wi)
        lines.append(f"| {w['scenario']} ({w['seed']}) | {matches}/36 | {cpu['wins']} / {win['wins']} | {h:.2f} | "
                     f"{cpu['macro_encode_ms_median']:.2f} / {win['macro_encode_ms_median']:.2f} |")
        d=runs/"v14_dyim_v3/arms"/w["scenario"]/"pool-all9/dyim-v3"/f"seed_{w['seed']}"
        report=load(d/"report.json"); meta=arm_platform(runs,d,report)
        if (meta["host_os"],meta["base_build"])!=("Linux",69232):raise ValueError(f"Unverified v14 engine: {d}")
        # All 108 records must reproduce the v14 report before selecting the shared layout.
        raw=[json.loads(l) for l in (d/"final_eval_episodes.jsonl").read_bytes().splitlines() if l]
        if len(raw)!=108 or abs(sum(e["outcome"]=="win" for e in raw)/108-report["final_eval"]["all9_win_rate"])>1e-9:
            raise ValueError("Historical frozen-game file disagrees with its report")
        li={(e["layout"],e["opponent"],e["repeat"]):e for e in raw if e["layout"]=="near" and e["repeat"] in (0,1)}
        device=meta["device"]; wi=ci if device=="cpu" else wi
        near={k:e for k,e in wi.items() if k[0]=="near"}
        if len(li)!=18 or near.keys()!=li.keys():raise ValueError("Expected 18 matched near games")
        engine_rows.append({"scenario":w["scenario"],"seed":w["seed"],"device":device,"n_per_platform":18,
            "linux_version":"4.6.2 / B69232","windows_version":"5.0.16.97425 / B97425",
            "linux_wins":sum(e["outcome"]=="win" for e in li.values()),"windows_wins":sum(e["outcome"]=="win" for e in near.values()),
            "linux_mean_hp":statistics.mean(e["hp_margin"] for e in li.values()),
            "windows_mean_hp":statistics.mean(e["hp_margin"] for e in near.values()),"linux_evidence":meta["engine_evidence"]})
    with (dest/"same_layout_engine_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(engine_rows[0]));writer.writeheader();writer.writerows(engine_rows)
    lines+=["","## 同布局、同设备类别，比较两个实测引擎","",
            "Linux 数据来自 v14 原始终局逐局记录及对应启动日志（4.6.2 / B69232），Windows 数据来自实时引擎响应（5.0.16.97425 / B97425）。每个权重只比较共同的 near 布局、相同九对手及重复编号 0、1，两端各 18 局。Linux 的 standard 和 Windows 的 diagonal 不在这张表内。",
            "","| 场景 | 推理设备 | Linux / Windows 胜场（各 18 局） | Linux / Windows 平均净血差 HP |",
            "|---|---|---:|---:|"]
    for row in engine_rows:
        lines.append(f"| {row['scenario']} ({row['seed']}) | {row['device']} | {row['linux_wins']} / {row['windows_wins']} | "
                     f"{row['linux_mean_hp']:+.2f} / {row['windows_mean_hp']:+.2f} |")
    lines+=["","Windows 的 108 对实机胜负可以相同，血差和编码耗时仍可不同。跨系统表控制了权重、推理设备类别与上述对局条件，但更换了操作系统、SC2 构建及评测执行轨迹；仅凭这组数据无法把胜率差全部归因于 SC2 版本。两套程序的编码计时边界也不同，Linux 与 Windows 的时延不作纯引擎效应比较。"]
    return lines


def summarize(win_dir, linux_dir, dest, historical=False, windows_cpu=None, runs=None, frames=None):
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
    if windows_cpu is not None:
        lines += device_engine_tables(win_dir,windows_cpu,runs,frames,dest)
    lines += ["", "逐局数据见 paired_episodes.csv，权重指纹、原始局数与宏步样本数见 paired_summary.csv。"]
    (dest / "引擎对拍.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--linux", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--historical", action="store_true")
    p.add_argument("--windows-cpu",type=Path)
    p.add_argument("--runs",type=Path)
    p.add_argument("--frames",type=Path)
    a = p.parse_args()
    if a.windows_cpu and not (a.runs and a.frames):p.error("--windows-cpu requires --runs and --frames")
    summarize(a.windows, a.linux, a.out, a.historical,a.windows_cpu,a.runs,a.frames)
