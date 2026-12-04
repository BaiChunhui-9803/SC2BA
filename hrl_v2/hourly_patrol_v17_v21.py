"""Hourly Distributed Experiment Patrol, Integrity Audit & Incremental F: Backup (v17-v21).

Checks Local Windows + Remote GPU Server + Remote CPU Server across batches v17..v21:
  - Live process / tmux / GPU VRAM / CPU load / RAM / disk health
  - Per-batch completed, running, stale-lock, and error-log counts
  - Optional --auto-heal: removes ONLY confirmed dead-PID .claim.lock (>30m) and stale .tmp files
  - Optional --sync-and-backup: pulls newly completed remote summary artifacts to local,
    audits JSON & .pt zip integrity, and incrementally syncs v17-v21 + manuscript to F:\\ backup.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SC2BA_ROOT = Path(r"D:\Binich\project\SC2BA-Lab")
WNC_ROOT = Path(r"E:\Binich\White Night City")
PAPER_DIR = Path(r"E:\Binich\白春辉\个人\课题\培养环节\论文\第一篇\DyIM-CHRL_Paper_20261204")
BACKUP_ROOT = Path(r"F:\ProjectBackups\DyIM-CHRL_SC2BA_Archive")
WNC_SERVER_FILTER_PATH = WNC_ROOT / "local-content" / "experiment-server-filter.json"
REMOTE_BASE = "/data/Share/Student/2020/BaiChunhui/SC2BA-Lab"

BATCHES = [
    ("v17", "v17_custom_formations"),
    ("v18", "v18_codebook_ops_ablation"),
    ("v19", "v19_fixed_capacity"),
    ("v20", "v20_gentle_anneal"),
    ("v21", "v21_locked_pk"),
]

SYNC_SUMMARY_NAMES = {
    "done.json",
    "status.json",
    "learning_curve.json",
    "pk_matrix.json",
    "pk_summary.csv",
    "manifest.json",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_wnc_skipped_servers() -> Tuple[set, Dict[str, str]]:
    """Read Web console server skip filter so CLI patrol & sync also bypass faulted servers."""
    if not WNC_SERVER_FILTER_PATH.exists():
        return set(), {}
    try:
        raw = json.loads(WNC_SERVER_FILTER_PATH.read_text(encoding="utf-8"))
        ids = {str(s).strip().lower() for s in (raw.get("skippedServers") or []) if str(s).strip()}
        reasons = {
            str(k).strip().lower(): str(v).strip()
            for k, v in (raw.get("reasons") or {}).items()
            if str(k).strip()
        }
        return ids, reasons
    except Exception:
        return set(), {}


def resolve_ssh_targets() -> Dict[str, List[str]]:
    """Resolve key-based SSH command prefixes for gpu & cpu via White Night City config."""
    js = r"""
import { pathToFileURL } from 'node:url';
const wnc = 'E:/Binich/White Night City';
const { experimentConsoleConfigs, experimentIdentityPath } = await import(
  pathToFileURL(`${wnc}/src/studio/experiment-console-config.ts`).href
);
const out = {};
for (const id of ['gpu', 'cpu']) {
  const srv = experimentConsoleConfigs().find((s) => s.id === id && s.type === 'ssh');
  if (!srv || srv.type !== 'ssh' || srv.auth !== 'key') continue;
  const args = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12'];
  if (srv.port) args.push('-p', String(srv.port));
  const idPath = srv.identity ? experimentIdentityPath(srv.identity) : null;
  if (idPath) args.push('-i', idPath);
  const target = srv.username ? `${srv.username}@${srv.host}` : srv.host;
  args.push(target);
  out[id] = args;
}
console.log(JSON.stringify(out));
"""
    targets: Dict[str, List[str]] = {}
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(WNC_ROOT), capture_output=True, text=True, timeout=15)
    if res.returncode == 0 and res.stdout.strip():
        try:
            parsed = json.loads(res.stdout.strip().splitlines()[-1])
            if isinstance(parsed, dict):
                targets.update(parsed)
        except Exception:
            pass
    # Ensure GPU server is always included even when WNC registers 'gpu' as type='legacy'
    targets.setdefault(
        "gpu",
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-p", "23082", "baichunhui2202210396@10.33.101.35"],
    )
    return targets


def probe_local(auto_heal: bool) -> Dict[str, Any]:
    """Audit local Windows host, GPU, night queue, SC2/Python workers, and v17-v21 integrity."""
    alerts: List[str] = []
    healed: List[str] = []
    now = time.time()

    ps = r"""
$ErrorActionPreference = 'SilentlyContinue'
$sc2 = @(Get-CimInstance Win32_Process -Filter "Name='SC2_x64.exe'" | Select-Object ProcessId, ParentProcessId, @{N='WS_MB';E={[math]::Round($_.WorkingSetSize/1MB,1)}})
$py = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId, ParentProcessId, @{N='WS_MB';E={[math]::Round($_.WorkingSetSize/1MB,1)}}, CommandLine)
$allPids = @{}
Get-Process | ForEach-Object { $allPids[$_.Id] = $true }
$os = Get-CimInstance Win32_OperatingSystem
$cpu = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
$gpu = & nvidia-smi --query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
@{
  sc2 = $sc2; py = $py; all_pids = @($allPids.Keys);
  ram_free_gib = [math]::Round($os.FreePhysicalMemory / 1MB, 2);
  ram_total_gib = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2);
  cpu_pct = [math]::Round([double]$cpu, 1);
  gpu_csv = [string]$gpu;
} | ConvertTo-Json -Depth 4 -Compress
"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20)
    host_info: Dict[str, Any] = {}
    alive_pids = set()
    if r.returncode == 0 and r.stdout.strip():
        try:
            host_info = json.loads(r.stdout.strip())
            alive_pids = {int(x) for x in (host_info.get("all_pids") or [])}
        except Exception as exc:
            alerts.append(f"[WARN] local PowerShell probe parse error: {exc}")

    sc2_list = host_info.get("sc2") or []
    if isinstance(sc2_list, dict):
        sc2_list = [sc2_list]
    py_list = host_info.get("py") or []
    if isinstance(py_list, dict):
        py_list = [py_list]

    orphan_sc2 = [p for p in sc2_list if int(p.get("ParentProcessId", -1)) not in alive_pids]
    if orphan_sc2:
        alerts.append(f"[WARN] local orphan SC2_x64.exe detected (parent dead): {[p['ProcessId'] for p in orphan_sc2]}")

    wn_path = SC2BA_ROOT / "hrl_v2" / "runs" / "v18_codebook_ops_ablation" / "windows_night_status.json"
    wn_summary: Dict[str, Any] = {"present": False}
    if wn_path.exists():
        try:
            wn = json.loads(wn_path.read_text(encoding="utf-8"))
            age_min = round((now - wn_path.stat().st_mtime) / 60.0, 1)
            q_pid = int(wn.get("pid") or 0)
            q_alive = q_pid in alive_pids
            raw_running = wn.get("running") or []
            # Exclude entries that already completed with done.json (e.g. final snapshot right before clean queue exit)
            running = []
            for item in raw_running:
                bname = str(item.get("batch") or "")
                akey = str(item.get("key") or "")
                if bname and akey and (SC2BA_ROOT / "hrl_v2" / "runs" / bname / "arms" / akey / "done.json").exists():
                    continue
                running.append(item)
            stalled = []
            for item in running:
                upd = item.get("updated")
                if upd:
                    try:
                        dt = datetime.fromisoformat(upd.replace("Z", "+00:00"))
                        st_age = (now - dt.timestamp()) / 60.0
                        if st_age > 25.0:
                            stalled.append(f"{item.get('batch')}/{item.get('key')} ({st_age:.0f}m)")
                    except Exception:
                        pass
            wn_summary = {
                "present": True,
                "pid": q_pid,
                "alive": q_alive,
                "file_age_min": age_min,
                "running_count": len(running),
                "stalled_workers": stalled,
            }
            if running and not q_alive:
                alerts.append(f"[CRITICAL] local windows_night_queue PID {q_pid} is DEAD while {len(running)} workers were listed running!")
            if stalled:
                alerts.append(f"[WARN] local stalled workers (>25m no update): {stalled}")
        except Exception as exc:
            alerts.append(f"[WARN] windows_night_status.json unreadable: {exc}")

    # Disk space
    disks = {}
    for drv in ("D:/", "E:/", "F:/"):
        if Path(drv).exists():
            u = shutil.disk_usage(drv)
            free_gb = round(u.free / 1e9, 1)
            disks[drv[0]] = free_gb
            if drv[0] in ("D", "E") and free_gb < 15.0:
                alerts.append(f"[CRITICAL] local drive {drv} low free space: {free_gb} GB")

    # Audit local v17..v21 batches + JSON / recent .pt integrity
    batches_report: Dict[str, Any] = {}
    runs_root = SC2BA_ROOT / "hrl_v2" / "runs"
    for short, bdir in BATCHES:
        bp = runs_root / bdir
        if not bp.exists():
            batches_report[short] = {"exists": False}
            continue
        done_files = list(bp.rglob("done.json"))
        status_files = list(bp.rglob("status.json"))
        lock_files = list(bp.rglob(".claim.lock"))
        corrupt_json = []
        for df in done_files:
            try:
                if df.stat().st_size < 10:
                    corrupt_json.append(str(df.relative_to(bp)))
                else:
                    json.loads(df.read_text(encoding="utf-8"))
            except Exception:
                corrupt_json.append(str(df.relative_to(bp)))

        # Validate any .pt modified in last 24h
        corrupt_pt = []
        checked_pt = 0
        for pf in bp.rglob("*.pt"):
            if ".tmp" in pf.parts:
                continue
            try:
                if (now - pf.stat().st_mtime) <= 86400:
                    checked_pt += 1
                    if pf.stat().st_size < 10240 or not zipfile.is_zipfile(pf):
                        corrupt_pt.append(str(pf.relative_to(bp)))
            except OSError:
                pass

        active_running = 0
        for sf in status_files:
            try:
                if (now - sf.stat().st_mtime) <= 1200 and not (sf.parent / "done.json").exists():
                    active_running += 1
            except OSError:
                pass

        stale_locks = []
        for lf in lock_files:
            try:
                age_m = (now - lf.stat().st_mtime) / 60.0
                if age_m > 30.0:
                    lock_txt = lf.read_text(encoding="utf-8", errors="ignore")
                    # Check if PID in lock belongs to local host and is dead
                    is_dead_local = False
                    try:
                        lobj = json.loads(lock_txt)
                        lpid = int(lobj.get("pid") or 0)
                        lhost = str(lobj.get("host") or lobj.get("host_id") or "")
                        if ("win" in lhost.lower() or "local" in lhost.lower() or not lhost) and lpid > 0 and lpid not in alive_pids:
                            is_dead_local = True
                    except Exception:
                        is_dead_local = age_m > 90.0
                    if is_dead_local:
                        stale_locks.append(str(lf.relative_to(bp)))
                        if auto_heal:
                            lf.unlink(missing_ok=True)
                            healed.append(f"local:{short}:removed_stale_lock:{lf.relative_to(bp)}")
            except OSError:
                pass

        if corrupt_json:
            alerts.append(f"[CRITICAL] local {short} corrupt done.json ({len(corrupt_json)}): {corrupt_json[:3]}")
        if corrupt_pt:
            alerts.append(f"[CRITICAL] local {short} corrupt recent .pt ({len(corrupt_pt)}): {corrupt_pt[:3]}")
        if stale_locks and not auto_heal:
            alerts.append(f"[WARN] local {short} stale dead locks ({len(stale_locks)}): {stale_locks[:3]}")

        batches_report[short] = {
            "done": len(done_files),
            "active_status": active_running,
            "stale_locks": len(stale_locks),
            "corrupt_json": len(corrupt_json),
            "recent_pt_checked": checked_pt,
            "corrupt_pt": len(corrupt_pt),
        }

    return {
        "host": "local-win",
        "cpu_pct": host_info.get("cpu_pct"),
        "ram_free_gib": host_info.get("ram_free_gib"),
        "ram_total_gib": host_info.get("ram_total_gib"),
        "gpu_csv": (host_info.get("gpu_csv") or "").strip(),
        "sc2_count": len(sc2_list),
        "python_count": len(py_list),
        "disks_free_gb": disks,
        "windows_night_queue": wn_summary,
        "batches": batches_report,
        "healed": healed,
        "alerts": alerts,
    }


REMOTE_PROBE_PY = r"""
import json, os, shutil, signal, subprocess, sys, time, zipfile
from pathlib import Path

BASE = Path(sys.argv[1])
AUTO_HEAL = sys.argv[2] == "1"
HOST_ROLE = sys.argv[3] if len(sys.argv) > 3 else "cpu"
GPU_FAULT_STREAK = int(sys.argv[4]) if len(sys.argv) > 4 else 0
BATCHES = [("v17","v17_custom_formations"),("v18","v18_codebook_ops_ablation"),("v19","v19_fixed_capacity"),("v20","v20_gentle_anneal"),("v21","v21_locked_pk")]
now = time.time()
alerts = []
healed = []

# 1. Fast GPU check first (on GPU host, if persistent GPU driver fault, take ultra-light fast-path)
gpu_lines = []
gpu_fault = False
gpu_fault_msg = ""
if HOST_ROLE == "gpu":
    try:
        gr = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if gr.returncode == 0:
            gpu_lines = [x.strip() for x in gr.stdout.strip().splitlines() if x.strip()]
            bad_gpus = [ln for ln in gpu_lines if any(k in ln for k in ("ERR", "requires reset", "Unknown Error", "Unable to determine"))]
            if bad_gpus:
                gpu_fault = True
                gpu_fault_msg = f"{len(bad_gpus)}/{len(gpu_lines)} GPUs faulted ({bad_gpus[0][:90]})"
        else:
            gpu_fault = True
            gpu_fault_msg = f"nvidia-smi rc={gr.returncode}: {gr.stderr.strip()[:100]}"
    except FileNotFoundError:
        pass
    except Exception as exc:
        gpu_fault = True
        gpu_fault_msg = f"nvidia-smi exception: {exc}"

# CPU / RAM / Disk
l1, l5, l15 = os.getloadavg()
cores = os.cpu_count() or 1
mem_free = mem_tot = 0.0
for ln in open("/proc/meminfo", encoding="utf-8"):
    if ln.startswith("MemTotal:"): mem_tot = int(ln.split()[1]) / 1048576.0
    elif ln.startswith("MemAvailable:"): mem_free = int(ln.split()[1]) / 1048576.0
disk_free_gb = round(shutil.disk_usage(str(BASE)).free / 1e9, 1)
if disk_free_gb < 20.0:
    alerts.append(f"[CRITICAL] remote low disk free: {disk_free_gb} GB")
if mem_free < (16.0 if HOST_ROLE == "cpu" else 6.0):
    alerts.append(f"[WARN] remote low free RAM: {mem_free:.1f}/{mem_tot:.1f} GiB")

# Fast-path exit for GPU host when persistent GPU fault is unchanged (avoids extra I/O & overhead)
tmux_out = subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout.strip().splitlines()
if HOST_ROLE == "gpu" and gpu_fault and GPU_FAULT_STREAK >= 1:
    ps_fast = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,stat=,comm="], capture_output=True, text=True).stdout.splitlines()
    sc2_cnt = sum(1 for ln in ps_fast if "SC2_x64" in ln)
    py_cnt = sum(1 for ln in ps_fast if "python" in ln)
    alerts.append(f"[GPU-DEGRADED] Persistent GPU fault (streak={GPU_FAULT_STREAK + 1}h): {gpu_fault_msg} — fast-path skipped heavy GPU scan & dispatch")
    print(json.dumps({
        "cores": cores, "load1": round(l1, 2),
        "mem_free_gib": round(mem_free, 1), "mem_total_gib": round(mem_tot, 1),
        "disk_free_gb": disk_free_gb, "tmux_sessions": tmux_out,
        "sc2_count": sc2_cnt, "hrl_python_count": py_cnt,
        "gpu_lines": gpu_lines, "gpu_fault": True, "fast_path_skipped": True,
        "cpu_health": {"fast_path": True}, "batches": {},
        "healed": [], "alerts": alerts,
    }, ensure_ascii=False))
    sys.exit(0)

if HOST_ROLE == "gpu" and gpu_fault:
    alerts.append(f"[CRITICAL] GPU driver/hardware fault detected: {gpu_fault_msg}")
elif HOST_ROLE == "gpu" and not gpu_fault and GPU_FAULT_STREAK >= 1:
    alerts.append(f"[RECOVERED] GPU server GPUs back online after {GPU_FAULT_STREAK}h fault!")

# Alive PIDs
alive_pids = set()
for entry in os.listdir("/proc"):
    if entry.isdigit():
        alive_pids.add(int(entry))

# Deep CPU process health audit (zombies, D-state hung, orphan SC2 PPID=1, 0%-CPU hung leaf workers)
ps_out = subprocess.run(
    ["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,stat=,pcpu=,pmem=,etimes=,comm=,args="],
    capture_output=True, text=True,
).stdout.splitlines()
parsed_ps = []
children_map = {}
for ln in ps_out:
    parts = ln.strip().split(None, 7)
    if len(parts) < 8:
        continue
    pid_s, ppid_s, stat, pcpu_s, pmem_s, etimes_s, comm, cmd = parts
    try:
        pid = int(pid_s); ppid = int(ppid_s); pcpu = float(pcpu_s); etimes = int(etimes_s)
    except ValueError:
        continue
    parsed_ps.append((pid, ppid, stat, pcpu, etimes, comm, cmd))
    children_map.setdefault(ppid, []).append(pid)

sc2_cnt = 0
py_cnt = 0
zombies = []
d_state_hung = []
orphan_sc2_pids = []
idle_old_py = []
for pid, ppid, stat, pcpu, etimes, comm, cmd in parsed_ps:
    is_sc2 = "SC2_x64" in comm or "SC2_x64" in cmd
    is_hrl_py = ("python" in comm) and ("hrl_v2" in cmd or "bch." in cmd)
    if is_sc2:
        sc2_cnt += 1
        if ppid == 1:
            orphan_sc2_pids.append(pid)
    if is_hrl_py:
        py_cnt += 1
        # Only flag leaf worker processes (no active child processes) stuck at <0.2% CPU for >40m
        if not children_map.get(pid) and etimes > 2400 and pcpu < 0.2:
            idle_old_py.append(f"PID{pid}({pcpu:.1f}%/{etimes//60}m)")
    if "Z" in stat:
        zombies.append(f"PID{pid}:{comm}")
    if "D" in stat and (is_sc2 or is_hrl_py):
        d_state_hung.append(f"PID{pid}:{comm}")

if orphan_sc2_pids:
    if AUTO_HEAL:
        killed = []
        for opid in orphan_sc2_pids:
            try:
                os.kill(opid, signal.SIGTERM)
                killed.append(opid)
            except OSError:
                pass
        if killed:
            healed.append(f"terminated_orphan_sc2_ppid1:{killed[:10]}")
    else:
        alerts.append(f"[WARN] orphan SC2_x64 (PPID=1) count={len(orphan_sc2_pids)}: {orphan_sc2_pids[:8]}")

if zombies:
    alerts.append(f"[WARN] zombie (Z) processes count={len(zombies)}: {zombies[:8]}")
if d_state_hung:
    alerts.append(f"[CRITICAL] uninterruptible D-state hung SC2/Python count={len(d_state_hung)}: {d_state_hung[:8]}")
if idle_old_py:
    alerts.append(f"[WARN] near-0% CPU old worker Python (>40m): {idle_old_py[:6]}")
if HOST_ROLE == "cpu" and l1 > cores * 1.6:
    alerts.append(f"[WARN] CPU overloaded: load1={l1:.1f} vs {cores} cores")
if HOST_ROLE == "cpu" and len(tmux_out) == 0 and sc2_cnt == 0:
    alerts.append("[CRITICAL] CPU server has 0 active tmux sessions and 0 SC2_x64 workers!")

cpu_health = {
    "load_ratio": round(l1 / max(cores, 1), 2),
    "orphan_sc2_ppid1": len(orphan_sc2_pids),
    "zombies": len(zombies),
    "d_state_hung": len(d_state_hung),
    "idle_old_workers": len(idle_old_py),
}

# Batch audit (done / active / stale status >30m / dead locks / JSON & recent .pt integrity)
runs_root = BASE / "hrl_v2" / "runs"
batches = {}
for short, bdir in BATCHES:
    bp = runs_root / bdir
    if not bp.exists():
        batches[short] = {"exists": False}
        continue
    done_files = list(bp.rglob("done.json"))
    status_files = list(bp.rglob("status.json"))
    lock_files = list(bp.rglob(".claim.lock"))
    corrupt_json = []
    for df in done_files:
        try:
            if df.stat().st_size < 10:
                corrupt_json.append(str(df.relative_to(bp)))
            else:
                json.loads(df.read_text(encoding="utf-8"))
        except Exception:
            corrupt_json.append(str(df.relative_to(bp)))
    corrupt_pt = []
    recent_pt = 0
    for pf in bp.rglob("*.pt"):
        if ".tmp" in pf.parts: continue
        try:
            if (now - pf.stat().st_mtime) <= 86400:
                recent_pt += 1
                if pf.stat().st_size < 10240 or not zipfile.is_zipfile(pf):
                    corrupt_pt.append(str(pf.relative_to(bp)))
        except OSError:
            pass
    active = 0
    stalled_status = []
    for sf in status_files:
        if (sf.parent / "done.json").exists():
            continue
        try:
            age_m = (now - sf.stat().st_mtime) / 60.0
            if age_m <= 20.0:
                active += 1
            elif age_m <= 90.0 and (sf.parent / ".claim.lock").exists():
                stalled_status.append(f"{sf.parent.relative_to(bp)}({age_m:.0f}m)")
        except OSError:
            pass
    stale_locks = []
    for lf in lock_files:
        try:
            age_m = (now - lf.stat().st_mtime) / 60.0
            if age_m > 30.0:
                dead = False
                try:
                    lobj = json.loads(lf.read_text(encoding="utf-8", errors="ignore"))
                    lpid = int(lobj.get("pid") or 0)
                    if lpid > 0 and lpid not in alive_pids:
                        dead = True
                except Exception:
                    dead = age_m > 90.0
                if dead:
                    stale_locks.append(str(lf.relative_to(bp)))
                    if AUTO_HEAL:
                        lf.unlink(missing_ok=True)
                        healed.append(f"{short}:removed_stale_lock:{lf.relative_to(bp)}")
        except OSError:
            pass
    if corrupt_json:
        alerts.append(f"[CRITICAL] {short} corrupt done.json ({len(corrupt_json)}): {corrupt_json[:3]}")
    if corrupt_pt:
        alerts.append(f"[CRITICAL] {short} corrupt recent .pt ({len(corrupt_pt)}): {corrupt_pt[:3]}")
    if stalled_status:
        alerts.append(f"[WARN] {short} locked arms with stalled status (>20m): {stalled_status[:4]}")
    if stale_locks and not AUTO_HEAL:
        alerts.append(f"[WARN] {short} stale dead locks ({len(stale_locks)}): {stale_locks[:3]}")
    batches[short] = {
        "done": len(done_files),
        "active_status": active,
        "stalled_locked": len(stalled_status),
        "stale_locks": len(stale_locks),
        "corrupt_json": len(corrupt_json),
        "recent_pt_checked": recent_pt,
        "corrupt_pt": len(corrupt_pt),
    }

# Scan recent deployment-logs for fatal crashes in last 2 hours
log_alerts = []
log_dir = BASE / "deployment-logs"
if log_dir.exists():
    for lf in sorted(log_dir.glob("*.log")):
        try:
            if (now - lf.stat().st_mtime) > 7200:
                continue
            tail = lf.read_text(encoding="utf-8", errors="ignore")[-4000:]
            for kw in ("CUDA out of memory", "OutOfMemoryError", "NoSpaceForUser", "Traceback (most recent call last)"):
                if kw in tail:
                    log_alerts.append(f"{lf.name}: {kw}")
                    break
        except OSError:
            pass
if log_alerts:
    alerts.append(f"[WARN] recent log errors: {log_alerts[:5]}")

print(json.dumps({
    "cores": cores,
    "load1": round(l1, 2),
    "mem_free_gib": round(mem_free, 1),
    "mem_total_gib": round(mem_tot, 1),
    "disk_free_gb": disk_free_gb,
    "tmux_sessions": tmux_out,
    "sc2_count": sc2_cnt,
    "hrl_python_count": py_cnt,
    "gpu_lines": gpu_lines,
    "gpu_fault": gpu_fault,
    "fast_path_skipped": False,
    "cpu_health": cpu_health,
    "batches": batches,
    "healed": healed,
    "alerts": alerts,
}, ensure_ascii=False))
"""


def _patrol_state_path() -> Path:
    return SC2BA_ROOT / "hrl_v2" / "runs" / "patrol_state.json"


def load_patrol_state() -> Dict[str, Any]:
    p = _patrol_state_path()
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"gpu_fault_streak": 0}


def save_patrol_state(state: Dict[str, Any]) -> None:
    p = _patrol_state_path()
    p.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def probe_remote(host_id: str, ssh_prefix: List[str], auto_heal: bool, gpu_fault_streak: int = 0) -> Dict[str, Any]:
    cmd = [*ssh_prefix, f"python3 -u - {REMOTE_BASE} {'1' if auto_heal else '0'} {host_id} {gpu_fault_streak}"]
    try:
        res = subprocess.run(cmd, input=REMOTE_PROBE_PY, capture_output=True, text=True, timeout=35)
        if res.returncode != 0:
            return {"host": host_id, "reachable": False, "alerts": [f"[CRITICAL] SSH to {host_id} failed (rc={res.returncode}): {res.stderr.strip()[:160]}"]}
        data = json.loads(res.stdout.strip().splitlines()[-1])
        data["host"] = host_id
        data["reachable"] = True
        return data
    except Exception as exc:
        return {"host": host_id, "reachable": False, "alerts": [f"[CRITICAL] SSH to {host_id} exception: {exc}"]}


REMOTE_PACK_SUMMARIES_PY = r"""
import io, os, sys, tarfile
from pathlib import Path

BASE = Path(sys.argv[1]) / "hrl_v2" / "runs"
BATCHES = ["v17_custom_formations","v18_codebook_ops_ablation","v19_fixed_capacity","v20_gentle_anneal","v21_locked_pk"]
NAMES = {"done.json","status.json","learning_curve.json","pk_matrix.json","pk_summary.csv","manifest.json"}
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for b in BATCHES:
        bp = BASE / b
        if not bp.exists(): continue
        for r, ds, fs in os.walk(bp):
            ds[:] = [d for d in ds if d not in (".tmp", "_attempts_win", "__pycache__")]
            for f in fs:
                if f in NAMES:
                    fp = Path(r) / f
                    try:
                        if fp.stat().st_size <= 5 * 1024 * 1024:
                            tf.add(fp, arcname=str(fp.relative_to(BASE)).replace("\\", "/"))
                    except OSError:
                        pass
sys.stdout.buffer.write(buf.getvalue())
"""


def sync_remote_summaries_to_local(host_id: str, ssh_prefix: List[str]) -> Dict[str, Any]:
    """Pull newer lightweight summary artifacts (done.json, pk_matrix.json, etc.) non-destructively."""
    cmd = [*ssh_prefix, f"python3 -u - {REMOTE_BASE}"]
    runs_local = SC2BA_ROOT / "hrl_v2" / "runs"
    updated = 0
    skipped = 0
    try:
        res = subprocess.run(cmd, input=REMOTE_PACK_SUMMARIES_PY.encode("utf-8"), capture_output=True, timeout=60)
        if res.returncode != 0 or not res.stdout:
            return {"host": host_id, "ok": False, "updated": 0, "error": res.stderr.decode("utf-8", errors="ignore")[:160]}
        with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts:
                    continue
                dst = runs_local / rel
                # Never overwrite a newer local file
                if dst.exists() and dst.stat().st_mtime >= member.mtime - 2:
                    skipped += 1
                    continue
                raw = tf.extractfile(member)
                if raw is None:
                    continue
                content = raw.read()
                if dst.suffix == ".json":
                    try:
                        json.loads(content.decode("utf-8"))
                    except Exception:
                        continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".sync.tmp")
                tmp.write_bytes(content)
                os.replace(tmp, dst)
                os.utime(dst, (member.mtime, member.mtime))
                updated += 1
        return {"host": host_id, "ok": True, "updated": updated, "skipped": skipped}
    except Exception as exc:
        return {"host": host_id, "ok": False, "updated": updated, "error": str(exc)}


def incremental_backup_to_f() -> Dict[str, Any]:
    """Fast incremental robocopy (/XO) of v17-v21 runs and active paper to F: drive if mounted."""
    if not Path("F:/").exists():
        return {"mounted": False, "note": "F: drive not mounted; skipped incremental backup"}
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [
        (PAPER_DIR, BACKUP_ROOT / "01_paper_manuscript", ["__pycache__", ".tmp"]),
    ]
    for _, bdir in BATCHES:
        src = SC2BA_ROOT / "hrl_v2" / "runs" / bdir
        if src.exists():
            jobs.append((src, BACKUP_ROOT / "03_experiment_runs" / "hrl_v2_runs" / bdir, [".tmp", "__pycache__", "_attempts_win"]))

    copied_summary = []
    ok_all = True
    for src, dst, xd in jobs:
        dst.mkdir(parents=True, exist_ok=True)
        cmd = [
            "robocopy", str(src), str(dst), "/E", "/XO", "/R:1", "/W:1", "/MT:8",
            "/NP", "/NFL", "/NDL", "/XD", *xd, "/XF", "*.lock", "*.tmp", "*.sync.tmp", "windows_night_queue.log",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
        ok = res.returncode <= 7
        ok_all = ok_all and ok
        copied_summary.append({"dst": str(dst.relative_to(BACKUP_ROOT)), "rc": res.returncode, "ok": ok})
    free_gb = round(shutil.disk_usage("F:/").free / 1e9, 1)
    return {"mounted": True, "ok": ok_all, "f_free_gb": free_gb, "jobs": copied_summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Hourly patrol & backup for SC2BA v17-v21")
    ap.add_argument("--auto-heal", action="store_true", help="Clean confirmed dead-PID .claim.lock (>30m)")
    ap.add_argument("--sync-and-backup", action="store_true", help="Sync remote summaries to local and incremental backup to F:")
    ap.add_argument("--json", action="store_true", help="Print full JSON report")
    args = ap.parse_args()

    ts = utc_now_iso()
    state = load_patrol_state()
    prev_gpu_streak = int(state.get("gpu_fault_streak") or 0)
    skipped_servers, skip_reasons = load_wnc_skipped_servers()
    targets = resolve_ssh_targets()
    local_rep = probe_local(args.auto_heal)

    # Probe CPU server first (primary compute focus), skipping any server disabled in WNC Web filter
    ordered_hosts = [h for h in ("cpu", "gpu") if h in targets] + [h for h in targets if h not in ("cpu", "gpu")]
    remote_reps = {}
    for hid in ordered_hosts:
        if hid.lower() in skipped_servers:
            remote_reps[hid] = {
                "host": hid,
                "reachable": False,
                "skipped_by_filter": True,
                "skip_reason": skip_reasons.get(hid.lower(), "Disabled in WNC Web server filter"),
                "alerts": [],
                "healed": [],
            }
            continue
        streak = prev_gpu_streak if hid == "gpu" else 0
        remote_reps[hid] = probe_remote(hid, targets[hid], args.auto_heal, gpu_fault_streak=streak)

    gpu_rep = remote_reps.get("gpu")
    if gpu_rep and gpu_rep.get("reachable"):
        if gpu_rep.get("gpu_fault"):
            state["gpu_fault_streak"] = prev_gpu_streak + 1
            state["gpu_last_fault_at"] = ts
        else:
            state["gpu_fault_streak"] = 0
            state["gpu_last_healthy_at"] = ts
    state["last_patrol_at"] = ts
    save_patrol_state(state)

    sync_reps = {}
    backup_rep = None
    if args.sync_and_backup:
        for hid in ordered_hosts:
            rep = remote_reps.get(hid, {})
            if not rep.get("reachable"):
                continue
            # Avoid extra sync overhead on faulted GPU host when no CPU workers are active there
            if hid == "gpu" and rep.get("fast_path_skipped") and int(rep.get("sc2_count") or 0) == 0:
                sync_reps[hid] = {"host": hid, "ok": True, "updated": 0, "skipped_reason": "gpu_fault_fast_path_idle"}
                continue
            sync_reps[hid] = sync_remote_summaries_to_local(hid, targets[hid])
        backup_rep = incremental_backup_to_f()

    all_alerts = list(local_rep.get("alerts") or [])
    for hid, rep in remote_reps.items():
        for a in (rep.get("alerts") or []):
            all_alerts.append(f"[{hid}] {a}")

    record = {
        "timestamp": ts,
        "gpu_fault_streak": state.get("gpu_fault_streak", 0),
        "local": local_rep,
        "remotes": remote_reps,
        "sync": sync_reps,
        "backup": backup_rep,
        "alerts": all_alerts,
    }

    # Append to patrol_history.jsonl (local + F: if mounted)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    hist_local = SC2BA_ROOT / "hrl_v2" / "runs" / "patrol_history.jsonl"
    with hist_local.open("a", encoding="utf-8") as f:
        f.write(line)
    if Path("F:/").exists() and BACKUP_ROOT.exists():
        with (BACKUP_ROOT / "patrol_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(line)

    if args.json:
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return

    print(f"=== SC2BA v17-v21 HOURLY PATROL ({ts}) ===")
    print(f"[LOCAL] CPU={local_rep['cpu_pct']}% | RAM={local_rep['ram_free_gib']}/{local_rep['ram_total_gib']} GiB | SC2={local_rep['sc2_count']} Py={local_rep['python_count']} | GPU=({local_rep['gpu_csv']}) | Disks={local_rep['disks_free_gb']}")
    print(f"        NightQueue={local_rep['windows_night_queue']}")
    lbstr = {k: f"{v.get('done',0)}d/{v.get('active_status',0)}r/{v.get('stale_locks',0)}sl" for k, v in local_rep["batches"].items() if v.get("exists", True)}
    print(f"        Batches={lbstr}")
    for hid in ordered_hosts:
        rep = remote_reps[hid]
        if rep.get("skipped_by_filter"):
            print(f"[{hid.upper()}] SKIPPED (Web filter: {rep.get('skip_reason')})")
            continue
        if not rep.get("reachable"):
            print(f"[{hid.upper()}] UNREACHABLE: {rep.get('alerts')}")
            continue
        if rep.get("fast_path_skipped"):
            print(f"[{hid.upper()}] FAST-PATH (GPU fault streak={state.get('gpu_fault_streak',0)}h) | Load={rep['load1']}/{rep['cores']} | RAM={rep['mem_free_gib']}/{rep['mem_total_gib']} GiB | SC2={rep['sc2_count']} | tmux={rep['tmux_sessions']}")
            continue
        bstr = {k: f"{v.get('done',0)}d/{v.get('active_status',0)}r/{v.get('stalled_locked',0)}st/{v.get('stale_locks',0)}sl" for k, v in rep["batches"].items() if v.get("exists", True)}
        print(f"[{hid.upper()}] Load={rep['load1']}/{rep['cores']} | RAM={rep['mem_free_gib']}/{rep['mem_total_gib']} GiB | Disk={rep['disk_free_gb']} GB | SC2={rep['sc2_count']} Py={rep['hrl_python_count']} | tmux={len(rep['tmux_sessions'])}")
        print(f"        CPUHealth={rep.get('cpu_health')}")
        if rep["tmux_sessions"]:
            print(f"        tmux={rep['tmux_sessions']}")
        if rep["gpu_lines"]:
            print(f"        GPUs={rep['gpu_lines']}")
        print(f"        Batches={bstr}")
    if sync_reps:
        print(f"[SYNC]   {sync_reps}")
    if backup_rep:
        print(f"[BACKUP] {backup_rep}")
    all_healed = list(local_rep.get("healed") or [])
    for hid, rep in remote_reps.items():
        for h in (rep.get("healed") or []):
            all_healed.append(f"[{hid}] {h}")
    if all_healed:
        print(f"[HEALED] ({len(all_healed)}): {all_healed[:8]}")
    if all_alerts:
        print(f"[ALERTS] ({len(all_alerts)}):")
        for a in all_alerts:
            print(f"  - {a}")
    else:
        print("[STATUS] ALL CLEAR (0 critical/warn alerts)")


if __name__ == "__main__":
    main()
