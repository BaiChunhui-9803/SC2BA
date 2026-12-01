"""Collect already running remote arms and locally published Windows results. Never launches remote jobs."""
import argparse
import csv
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .codebook_followups import V18,V19,V20,dump,read,validate_arm


def published(runs,batch,arms):
    return {a["key"] for a in arms if (runs/batch/"arms"/a["key"]/"done.json").is_file()
            and validate_arm(runs/batch/"arms"/a["key"],a)}


def refresh(root, operators, sync=True):
    runs=root/"hrl_v2/runs"; top=runs/V18
    def invoke(args):
        subprocess.run([sys.executable,"-B",*map(str,args)],cwd=root,check=True)
    invoke([operators/"status_report.py"])
    remote=read(top/"remote_status.json")
    plan=read(top/"windows_night_plan.json");win_path=top/"windows_night_status.json"
    win=read(win_path) if win_path.exists() else {"running":[],"completed":[],"failures":{}}
    if sync:
        backup=top/"backup_audit/backup_status.json"
        if remote["summary"][V18]["completed"] > (read(backup)["verified_complete"] if backup.exists() else 0):
            invoke([operators/"sync_runs.py",V18])
    rows=[]; summary={}; now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    local_running={(r["batch"],r["key"]):r for r in win["running"]}
    linux_running={k:{**j,"node":n} for n,bs in remote["nodes"].items() for entry in bs[V18].values()
                   for k,j in entry.get("running",{}).items() if k in plan["linux_v18"]}
    evidence=read(top/"reproducibility/remote_engine_observations.json")
    for b in (V18,V20,V19):
        manifest=read(runs/b/"manifest.json"); direct=manifest["arms"];optional=manifest.get("optional_anchors",[])
        full=published(runs,b,[*direct,*optional])
        summary[b]={"windows_assigned":len(plan["windows"][b]),"linux_retained":len(plan["linux_v18"]) if b==V18 else 0,
                    "required":len(direct),"done":sum(a["key"] in full for a in direct),
                    "optional_done":sum(a["key"] in full for a in optional),"optional_total":len(optional),
                    "windows_running":sum((b,a["key"]) in local_running for a in direct),
                    "linux_running":len(linux_running) if b==V18 else 0}
        for a in [*direct,*optional]:
            k=a["key"];is_linux=b==V18 and k in plan["linux_v18"]
            live=linux_running.get(k,{}) if is_linux else local_running.get((b,k),{})
            eng=evidence.get(k,{}) if is_linux else {}
            end_engine=runs/b/"arms"/k/"engine.json"
            if end_engine.is_file():eng=read(end_engine)
            build=eng.get("base_build") or live.get("base_build")
            rows.append(dict(batch=b,key=k,optional=a in optional,host_os="Linux" if is_linux else "Windows",
                 device=live.get("device",a["config"]["device"]),base_build_observed=build or "",
                 sc2_version_observed=eng.get("sc2_version") or ("5.0.16.97425" if build==97425 else ""),
                 state="done" if k in full else "running" if live else "failed" if b+"/"+k in win["failures"] else "waiting",
                 pid=live.get("pid",""),sc2_pids=",".join(map(str,live.get("sc2_pids",[]))),episodes=live.get("episodes",""),
                 budget=a["config"]["train_episodes"]))
    tmp=top/"night_allocation.csv.tmp"
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,top/"night_allocation.csv")
    result={"captured":now,"batches":summary,"windows":win,"remote_captured":remote["captured_utc"]}
    dump(top/"night_hybrid_status.json",result)
    git=read(top/"reproducibility/code_versions.json")
    lines=["# Windows 夜间训练与远端收尾","",f"北京时间 {now[:19].replace('T',' ')}。Windows 新臂在 20:00–08:00 启动，最多 6 并发，已启动的臂自然收尾。远端只保留迁移时已经训练的 v18 臂。",
           "","| 批次 | 必做 | Linux 保留 / 在跑 | Windows 分配 / 在跑 | 已验证终局 |","|---|---:|---:|---:|---:|"]
    for b,s in summary.items():
        lines.append(f"| {b.split('_')[0]} | {s['required']} | {s['linux_retained']} / {s['linux_running']} | "
                     f"{s['windows_assigned']} / {s['windows_running']} | {s['done']} |")
    lines+=["",f"Windows 实机预检通过：{win.get('preflight',False)}。本机已占用 {len(win['running'])} 个训练槽位。v18 与 v20 通常各占 4、2 个；有空位时可互补。v19 在两项本机优先任务完成后执行，最多再补 6 个 Windows 动态码本锚点。",
            "", "v20 全部 15 臂均从对应 v14 权重追加 4,000 局，总追加 60,000 局。保留 +3,000 周期点、每 500 局冻结及 108 局终局。v15 和 v20 的终局预算相同，跨引擎差单列。",
            "",f"代码提交：{git['feature_branch_commit']}。逐臂归属、实测构建、Python / SC2 PID 和训练局数见 night_allocation.csv；等待项的实测构建留空。"]
    parity=root/"hrl_v2/figures/mechanistic_v14_v15/win_live_sc2_parity/historical_comparison/引擎对拍.md"
    lines += ["",f"[设备与引擎对拍](<{parity.as_posix()}>) · [逐臂分配](<{(top/'night_allocation.csv').as_posix()}>)"]
    (top/"进度.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--operators",type=Path,required=True);p.add_argument("--watch",action="store_true")
    a=p.parse_args();root=a.root.resolve();runs=root/"hrl_v2/runs";ops=a.operators.resolve()
    last_backup=0
    while True:
        try:
            state=refresh(root,ops)
            if not a.watch:
                print(json.dumps(state));return
            if time.time()-last_backup>=360:
                v16=runs/"v16_pymarl_baselines/backup_audit/backup_status.json"
                if not v16.is_file() or read(v16)["verified_complete"]<384:
                    subprocess.run([sys.executable,"-B",str(ops/"sync_runs.py"),"v16_pymarl_baselines"],cwd=root,check=True)
                    subprocess.run([sys.executable,"-B","-m","hrl_v2.mechanistic_kit.summarize_v16","--runs",str(runs)],cwd=root,check=True)
                last_backup=time.time()
            sys.path.insert(0,str(ops))
            from finish_pipeline import finalize
            for b,study in ((V18,"operations"),(V20,"annealing"),(V19,"capacity")):
                s=state[b];proof=runs/b/"analysis/analysis_verified.json"
                if s["done"]==s["required"] and (not proof.exists() or
                        (b==V19 and read(proof).get("windows_anchors",0)!=s["optional_done"])):
                    finalize(b,study)
                    if b==V19:
                        rec=read(proof);rec["windows_anchors"]=s["optional_done"];dump(proof,rec)
            if (all((runs/b/"analysis/analysis_verified.json").exists() for b in state)
                and state[V19]["optional_done"]==state[V19]["optional_total"]
                and read(runs/"v16_pymarl_baselines/backup_audit/backup_status.json")["verified_complete"]==384):
                return
        except Exception as exc:
            if not a.watch:raise
            print(f"ATTENTION: {exc!r}",flush=True)
        time.sleep(120)


if __name__=="__main__":main()
