"""Run assigned follow-up arms on unused Linux resources, below ordinary CPU priority."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from .codebook_followups import V18, V19, V20, dump, read, validate_arm


def cpu_sample():
    nums = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(nums), nums[3]


def idle_cores():
    before = cpu_sample()
    time.sleep(1)
    after = cpu_sample()
    return len(os.sched_getaffinity(0)) * (after[1] - before[1]) / max(1, after[0] - before[0])


def available_memory_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    return 0


def free_cards(root, reserved):
    # Also respect explicitly blocked cards from both currently operating queues.
    blocked = set(reserved)
    for batch, name in (("v17_custom_formations", "v17"), ("v16_pymarl_baselines", "v16"),
                        ("v15_anneal_eval", "v15")):
        policy_file = root / "hrl_v2/runs" / batch / (name + "_dispatch_policy.json")
        if policy_file.is_file():
            blocked.update(read(policy_file).get("blocked_gpus", []))
    fields = "index,uuid,memory.used,utilization.gpu"
    res = subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                                  text=True, timeout=12)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                    "--format=csv,noheader"], text=True, timeout=12).splitlines()
    free = []
    for line in res.splitlines():
        index, uuid, mem, usage = (val.strip() for val in line.split(","))
        if int(index) not in blocked and uuid not in apps and int(mem) < 500 and int(usage) <= 10:
            free.append(int(index))
    return free


def below_normal_priority():
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def launch(root, out_root, batch, arm, card, attempt):
    out = out_root / "_attempts" / arm["key"] / str(attempt)
    out.mkdir(parents=True, exist_ok=False)
    temp = out / "tmp"
    temp.mkdir()
    env = os.environ.copy()
    env.update(TMPDIR=str(temp), TMP=str(temp), TEMP=str(temp), CUDA_VISIBLE_DEVICES="" if card is None else str(card),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    log = (out / "worker.log").open("ab", buffering=0)
    args = [sys.executable, "-B", "-m", "hrl_v2.mechanistic_kit.codebook_followups", "arm",
            "--root", str(root), "--batch", batch, "--key", arm["key"], "--out", str(out / "result")]
    try:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                env=env, cwd=out, preexec_fn=below_normal_priority)
    finally:
        log.close()
    return proc, out, card


def run(args):
    root = args.root.resolve()
    dest = root / "hrl_v2/runs" / args.batch
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / ("queue_" + args.node + ".lock")).open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Queue already running", flush=True)
        return
    if args.after:
        parent = root / "hrl_v2/runs" / args.after
        previous = read(parent / "manifest.json")
        places = read(parent / "placement.json") if (parent / "placement.json").exists() else {}
        prereqs = [a["key"] for a in previous["arms"] if places.get(a["key"], a["node"]) == args.node]
        while True:
            if (dest / ("drain_" + args.node)).exists():
                dump(dest / ("queue_" + args.node + ".json"), {"node":args.node,"state":"drained"})
                return 0
            finished = sum((parent / "arms" / k / "done.json").is_file() for k in prereqs)
            if finished == len(prereqs):
                break
            dump(dest / ("queue_" + args.node + ".json"), {
                "node": args.node, "state": "waiting", "after": args.after,
                "predecessor_done": finished, "predecessor_assigned": len(prereqs)})
            time.sleep(30)
    manifest = read(dest / "manifest.json")
    placement_file = dest / "placement.json"
    placement = read(placement_file) if placement_file.is_file() else {}
    arms = {a["key"]: a for a in manifest["arms"] if placement.get(a["key"], a["node"]) == args.node}
    processes = {}
    failures = {}
    for key, arm in arms.items():
        out = dest / "arms" / key
        if out.exists() and not validate_arm(out, arm):
            raise RuntimeError(f"Incomplete published result at {key}; inspect before retrying")
    while True:
        for key, (proc, stage, card) in list(processes.items()):
            if proc.poll() is None:
                continue
            del processes[key]
            if proc.returncode == 0 and validate_arm(stage / "result", arms[key]):
                final = dest / "arms" / key
                final.parent.mkdir(parents=True, exist_ok=True)
                (stage / "result").rename(final)
                print(f"DONE {key}", flush=True)
            else:
                failures[key] = {"exit": proc.returncode, "log": str(stage / "worker.log")}
                print(f"FAILED {key} {proc.returncode}", flush=True)
        done = [k for k in arms if (dest / "arms" / k / "done.json").is_file()]
        pending = [k for k in arms if k not in done and k not in failures and k not in processes]
        idle, memory = idle_cores(), available_memory_gib()
        status = {"updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "node": args.node,
                  "assigned": len(arms), "done": len(done), "running": {k: p.pid for k,(p,_,_) in processes.items()},
                  "pending": len(pending), "failures": failures, "idle_cores": round(idle, 1),
                  "available_memory_gib": round(memory, 1)}
        dump(dest / ("queue_" + args.node + ".json"), status)
        drain = (dest / ("drain_" + args.node)).exists()
        if drain and not processes:
            print("Queue drained", flush=True)
            return 0
        if not processes and not pending:
            break
        # Initial single arm must pass preflight before a broken installation can fan out.
        ready = bool(done) or any((stage / "result/status.json").is_file() for _,stage,_ in processes.values())
        capacity = min(args.workers if ready else 1, args.workers) - len(processes)
        slots = min(capacity, max(0, int((idle - 2) / 2)), max(0, int((memory - 12) / 2)))
        if failures and not done and not processes:
            print("Preflight failed; inspect the recorded log before restarting the queue", flush=True)
            return 2
        if pending and slots > 0 and not drain:
            if args.node == "gpu":
                cards = free_cards(root, [c for _,_,c in processes.values()])
            else:
                cards = [None] * slots
            for key, card in zip(pending[:slots], cards):
                attempts = dest / "_attempts" / key
                previous = [int(p.name) for p in attempts.iterdir() if p.name.isdigit()] if attempts.exists() else []
                processes[key] = launch(root, dest, args.batch, arms[key], card, max(previous, default=0) + 1)
                print(f"START {key} card={card}", flush=True)
        time.sleep(15)
    return 1 if failures else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--batch", required=True, choices=(V18, V19, V20))
    p.add_argument("--node", required=True, choices=("cpu", "gpu", "spare-cpu"))
    p.add_argument("--workers", required=True, type=int)
    p.add_argument("--after", choices=(V18, V19), help="Run only after this node's previous batch finishes")
    sys.exit(run(p.parse_args()))
