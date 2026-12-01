"""Isolated Windows workers for the local share of v18, then v20/v19. Uses Windows Job Objects."""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

import psutil

from .codebook_followups import V18, V19, V20, build_manifest, dump, read, run_arm, validate_arm


TZ = timezone(timedelta(hours=8))
SMAC = Path(r"C:\Users\Binich\.conda\envs\smacv2\python.exe")


def night_plan(root):
    runs = root/"hrl_v2/runs"
    receipt = read(runs/V18/"reproducibility/remote_drain_receipt.json")
    v18 = read(runs/V18/"manifest.json")
    all18 = {a["key"] for a in v18["arms"]}
    kept, moved = set(receipt["linux_keep"]), set(receipt["windows_takeover"])
    if (kept & moved) or kept | moved != all18:
        raise ValueError("Overlapping or incomplete v18 placement")
    data = {"linux_v18":sorted(kept), "windows":{V18:sorted(moved)}, "optional_windows":{}}
    for batch in (V20,V19):
        for node in receipt["nodes"].values():
            entry = node[batch]
            if entry["done"] or any(not l["drain"] or l["running"] for l in entry["lanes"].values()):
                raise RuntimeError(f"Remote {batch} is not drained")
        p = runs/batch/"manifest.json"
        new = json.loads(json.dumps(build_manifest(runs,batch)))
        old = read(p) if p.exists() else None
        if old != new:
            if any((runs/batch/"arms").glob("*/*/*/seed_*/done.json")):
                raise RuntimeError(f"Cannot migrate a batch with existing final results: {batch}")
            if old is not None:
                archive = runs/batch/"retired_manifests"
                archive.mkdir(exist_ok=True)
                import hashlib
                name = hashlib.sha256(p.read_bytes()).hexdigest()[:16]+".json"
                if not (archive/name).exists():shutil.copyfile(p,archive/name)
            dump(p,new)
        data["windows"][batch] = [a["key"] for a in new["arms"]]
        if new.get("optional_anchors"):
            data["optional_windows"][batch] = [a["key"] for a in new["optional_anchors"]]
    dump(runs/V18/"windows_night_plan.json",data)
    return data


class BasicLimits(ctypes.Structure):
    _fields_ = [("ProcessTime",ctypes.c_longlong),("JobTime",ctypes.c_longlong),("Flags",wintypes.DWORD),
                ("MinWorkingSet",ctypes.c_size_t),("MaxWorkingSet",ctypes.c_size_t),("Active",wintypes.DWORD),
                ("Affinity",ctypes.c_size_t),("Priority",wintypes.DWORD),("Scheduling",wintypes.DWORD)]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("Basic",BasicLimits),("IoCounters",ctypes.c_ulonglong*6),
                ("ProcessMemory",ctypes.c_size_t),("JobMemory",ctypes.c_size_t),
                ("PeakProcessMemory",ctypes.c_size_t),("PeakJobMemory",ctypes.c_size_t)]


class WorkerJob:
    """The supervisor owns one non-inheritable kill-on-close job per Python/SC2 tree."""
    def __init__(self):
        k = ctypes.WinDLL("kernel32",use_last_error=True)
        for name,args,result in (
            ("CreateJobObjectW",[ctypes.c_void_p,wintypes.LPCWSTR],wintypes.HANDLE),
            ("SetInformationJobObject",[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD],wintypes.BOOL),
            ("AssignProcessToJobObject",[wintypes.HANDLE,wintypes.HANDLE],wintypes.BOOL),
            ("CloseHandle",[wintypes.HANDLE],wintypes.BOOL)):
            fn=getattr(k,name);fn.argtypes=args;fn.restype=result
        self.k = k
        self.handle = k.CreateJobObjectW(None,None)
        if not self.handle:raise ctypes.WinError(ctypes.get_last_error())
        info = ExtendedLimits()
        info.Basic.Flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(self.handle,9,ctypes.byref(info),ctypes.sizeof(info)):
            err=ctypes.get_last_error();self.close();raise ctypes.WinError(err)

    def attach(self, proc):
        if not self.k.AssignProcessToJobObject(self.handle,int(proc._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle);self.handle=None


def read_optional(p):
    try:return read(p)
    except (FileNotFoundError,PermissionError,json.JSONDecodeError):return {}


def start_worker(root, snapshot, commit, batch, arm):
    base=root/"hrl_v2/runs"/batch
    attempt_root=base/"_attempts_win"/arm["key"]
    attempt_root.mkdir(parents=True,exist_ok=True)
    idx=max((int(p.name) for p in attempt_root.iterdir() if p.name.isdigit()),default=0)+1
    attempt=attempt_root/str(idx); attempt.mkdir()
    gate=attempt/"assigned.job"
    import hashlib
    temp=base/"_win_tmp"/(hashlib.sha256((arm["key"]+str(idx)).encode()).hexdigest()[:12])
    temp.mkdir(parents=True,exist_ok=True)
    env={**os.environ,"PYTHONPATH":str(snapshot)+os.pathsep+str(root),"PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8","PYTHONUNBUFFERED":"1","TMP":str(temp),
         "TEMP":str(temp),"TMPDIR":str(temp),"HRL_V2_SOURCE_COMMIT":commit,
         "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"}
    cmd=[sys.executable,"-B","-m","hrl_v2.mechanistic_kit.windows_night_queue","worker","--root",str(root),
         "--batch",batch,"--key",arm["key"],"--attempt",str(attempt)]
    job=WorkerJob();proc=None
    try:
        with (attempt/"worker.log").open("wb",buffering=0) as log:
            proc=subprocess.Popen(cmd,cwd=attempt,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                  stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        job.attach(proc)
        gate.touch(exist_ok=False)  # Child imports/starts SC2 only after Job Object assignment.
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.terminate();proc.wait(timeout=20)
        job.close()
        raise
    return {"proc":proc,"job":job,"attempt":attempt,"started":time.time(),"arm":arm,"batch":batch}


def gpu_free_mib():
    try:
        x=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                                   timeout=6,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        return int(x.splitlines()[0])
    except (OSError,ValueError,subprocess.SubprocessError):
        return 0


def choose_work(pending, active, required_done, preflight, gpu_free):
    # Share the six night slots between the two priorities (normally four v18 and two v20).
    feasible=lambda a: a["config"]["device"]!="cuda" or gpu_free>=2400
    count=lambda b:sum(x["batch"]==b for x in active.values())
    if not preflight:
        order=[V18] if pending[V18] else [V20,V19,"anchors"]
    elif not required_done[V18] or not required_done[V20]:
        order=[V20,V18] if count(V20)<2 and count(V18)>=1 else [V18,V20]
    elif not required_done[V19]:
        order=[V19]
    else:order=["anchors"]
    for b in order:
        pool=[a for a in pending[b] if feasible(a)]
        if pool:
            if not preflight and b==V18:
                pool.sort(key=lambda a:(a["config"]["device"]!="cuda",a["config"]["scenario"]!="MMM",a["key"]))
            return (V19 if b=="anchors" else b),pool[0]
    return None


def inspect_worker(item):
    p=item["attempt"]/"result"
    st=read_optional(p/"status.json");engine=read_optional(p/"engine.json")
    try:
        ids=[x.pid for x in psutil.Process(item["proc"].pid).children(recursive=True)
             if x.name().lower()=="sc2_x64.exe"]
    except (psutil.Error,OSError):ids=[]
    return {"batch":item["batch"],"key":item["arm"]["key"],"pid":item["proc"].pid,"sc2_pids":ids,
            "started":item["started"],"episodes":st.get("episodes",0),"target":item["arm"]["config"]["train_episodes"],
            "device":engine.get("device",item["arm"]["config"]["device"]),"base_build":engine.get("base_build"),
            "updated":st.get("updated_at"),"attempt":str(item["attempt"])}


def run_queue(root,snapshot,commit,workers,start_hour,end_hour):
    import msvcrt
    runs=root/"hrl_v2/runs";top=runs/V18
    lock=(top/"windows_night.lock").open("a+b")
    lock.seek(0,2)
    if lock.tell()==0:lock.write(b"0");lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError("A Windows night supervisor is already active")
    plan=read(top/"windows_night_plan.json")
    lists={}; done=set();fail={};warnings={};active={}; trials={}
    for b in (V18,V20,V19):
        manifest=read(runs/b/"manifest.json")
        chosen=set(plan["windows"][b])
        lists[b]=[a for a in manifest["arms"] if a["key"] in chosen]
        if {a["key"] for a in lists[b]}!=chosen:raise ValueError(f"Invalid night manifest for {b}")
        if b==V19:lists["anchors"]=manifest.get("optional_anchors",[])
    for group,arms in lists.items():
        b=V19 if group=="anchors" else group
        for arm in arms:
            k=(b,arm["key"]); final=runs/b/"arms"/arm["key"]
            if final.exists():
                if not validate_arm(final,arm):raise RuntimeError(f"Incomplete published arm: {k}")
                done.add(k);continue
            previous=runs/b/"_attempts_win"/arm["key"]
            if previous.exists():
                for d in sorted(previous.iterdir(),key=lambda d:d.name,reverse=True):
                    if validate_arm(d/"result",arm):
                        final.parent.mkdir(parents=True,exist_ok=True);(d/"result").rename(final);done.add(k);break
    preflight=False
    try:
        while True:
            for k,item in list(active.items()):
                proc=item["proc"]
                if proc.poll() is None:
                    meta=inspect_worker(item)
                    # v20 may contain copied v14 history; require actual new training as well as the live engine.
                    start_ep=(item["arm"]["config"]["train_episodes"]-4000) if item["batch"]==V20 else 0
                    evo=item["attempt"]/"result/codebook_evolution.jsonl"
                    if meta["base_build"]==97425 and meta["episodes"]>start_ep and evo.exists() and evo.stat().st_size:
                        preflight=True
                    heartbeats=[f.stat().st_mtime for f in (evo,item["attempt"]/"result/status.json",
                                item["attempt"]/"result/engine.json") if f.exists()]
                    if time.time()-max([item["started"],*heartbeats])>1200:
                        (item["attempt"]/"watchdog.txt").write_text("No training or engine heartbeat for 20 minutes.\n")
                        item["job"].close()
                    continue
                item["job"].close()  # Reap only this worker's remaining engine processes.
                del active[k]
                result=item["attempt"]/"result";arm=item["arm"];b=item["batch"]
                if proc.returncode==0 and validate_arm(result,arm):
                    final=runs/b/"arms"/arm["key"]; final.parent.mkdir(parents=True,exist_ok=True)
                    if final.exists():raise RuntimeError(f"Duplicate placement: {k}")
                    result.rename(final);done.add(k);preflight=True
                else:
                    warnings[k]={"exit":proc.returncode,"log":str(item["attempt"]/"worker.log")}
                    if trials[k]>=2:fail[k]=warnings[k]
            pending={};required_done={}
            for g,arms in lists.items():
                b=V19 if g=="anchors" else g
                pending[g]=[a for a in arms if (b,a["key"]) not in active and (b,a["key"]) not in done
                            and (b,a["key"]) not in fail]
                required_done[g]=all((b,a["key"]) in done for a in arms)
            now=datetime.now(TZ);in_night=(now.hour>=start_hour or now.hour<end_hour) if start_hour>end_hour else start_hour<=now.hour<end_hour
            free=psutil.virtual_memory().available/2**30
            live=[inspect_worker(x) for x in active.values()]
            state={"updated":now.isoformat(timespec="seconds"),"pid":os.getpid(),"commit":commit,
                   "night_hours":[start_hour,end_hour],"new_starts_allowed":in_night,"max_workers":workers,
                   "preflight":preflight,"ram_free_gib":round(free,1),"running":live,
                   "completed":[list(k) for k in sorted(done)],"failures":{"/".join(k):v for k,v in fail.items()},
                   "last_errors":{"/".join(k):v for k,v in warnings.items()},
                   "pending":{g:[a["key"] for a in arr] for g,arr in pending.items()}}
            dump(top/"windows_night_status.json",state)
            if all(required_done.values()):return 0
            if not active and fail and (not preflight or not any(pending.values())):return 2
            if not active and fail and not (required_done[V18] and required_done[V20]) and not (pending[V18] or pending[V20]):
                return 2
            limit=workers if preflight else 1
            if in_night and free>=5.0 and len(active)<limit:
                choice=choose_work(pending,active,required_done,preflight,gpu_free_mib())
                if choice:
                    b,arm=choice;k=(b,arm["key"])
                    if arm["method"]=="dyim-v3-win-anchor" and free<12:
                        time.sleep(20);continue
                    trials[k]=trials.get(k,0)+1
                    active[k]=start_worker(root,snapshot,commit,b,arm)
                    print(f"{now.isoformat()} START {b} {arm['key']} PID {active[k]['proc'].pid}",flush=True)
            time.sleep(4 if active or in_night else 30)
    finally:
        for item in active.values():item["job"].close()
        lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("plan","queue","worker"))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--snapshot",type=Path);p.add_argument("--commit")
    p.add_argument("--batch",choices=(V18,V19,V20));p.add_argument("--key");p.add_argument("--attempt",type=Path)
    p.add_argument("--workers",type=int,default=6,choices=range(1,7));p.add_argument("--start-hour",type=int,default=20,choices=range(24))
    p.add_argument("--end-hour",type=int,default=8,choices=range(24));a=p.parse_args()
    root=a.root.resolve()
    if a.action=="plan":return night_plan(root) and 0
    if sys.platform!="win32" or not os.path.samefile(sys.executable,SMAC):
        raise RuntimeError("Windows night runs require the smacv2 interpreter")
    if a.action=="worker":
        deadline=time.monotonic()+45
        while not (a.attempt/"assigned.job").is_file():
            if time.monotonic()>deadline:raise TimeoutError("Supervisor did not attach the Job Object")
            time.sleep(.1)
        run_arm(root,read(root/"hrl_v2/runs"/a.batch/"manifest.json"),a.key,a.attempt/"result")
        return 0
    if not a.commit or not a.snapshot or a.snapshot.resolve()!=Path(__file__).resolve().parents[2]:
        raise ValueError("Launch the queue from the pinned source checkout")
    return run_queue(root,a.snapshot.resolve(),a.commit,a.workers,a.start_hour,a.end_hour)


if __name__=="__main__":
    sys.exit(main())
