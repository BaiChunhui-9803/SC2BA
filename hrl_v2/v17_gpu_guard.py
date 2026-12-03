"""Per-physical-GPU admission for v17. Never preempt a running training process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from bch.records import write_json


def allocation_error(message):
    message = str(message).lower()
    return any(marker in message for marker in (
        "cuda out of memory", "cuda error: out of memory", "cublas_status_alloc_failed",
        "cuda-capable device(s) is/are busy or unavailable", "cuda_error_out_of_memory",
    ))


def card_state(root, index):
    path = root / ".gpu_admission" / f"gpu_{index}.json"
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    except (ValueError, OSError):
        return {"retry_at": time.time() + 30}


def eligible(index, policy, probe, now, state):
    if policy.get("mode") in ("paused", "cpu_only") or now < state.get("retry_at", 0):
        return False
    if index not in policy["allowed_gpus"] or index in policy["blocked_gpus"]:
        return False
    card = probe.get("gpus", {}).get(index)
    if not card:
        return False
    reserve = max(0, int(policy["min_gpu_free_mib"]))
    demand = max(1, int(policy["vram_per_worker_mib"]))
    if int(card["free_mib"]) < reserve + demand:
        return False
    if card["self_procs"] >= int(policy["max_workers_per_gpu"]):
        return False
    if card["other_procs"]:
        shared = policy.get("allow_shared_other_user_gpus") or index in policy.get("shared_allow_gpus", [])
        if not shared or card["util_pct"] > policy["max_gpu_util_pct"]:
            return False
    return True


def retry_policy(policy, probe, in_flight, cards):
    """Limit this recovery session to idle cards or its own workers, never CPU fallback."""
    allowed = []
    for idx in cards:
        g = probe.get("gpus", {}).get(idx)
        ours = in_flight.get(idx, 0)
        if not g or idx not in policy["allowed_gpus"] or g["other_procs"] or g["self_procs"] > ours:
            continue
        if not ours and (g["used_mib"] >= 500 or g["util_pct"] > 10):
            continue
        if ours < min(2, int(policy["max_workers_per_gpu"])):
            allowed.append(idx)
    return dict(policy, allowed_gpus=allowed, cpu_fallback_enabled=False, qmix_on_cpu=False,
                mode="paused" if policy["mode"] == "cpu_only" else policy["mode"])


@contextmanager
def _card_lock(root, index):
    import fcntl
    directory = root / ".gpu_admission"
    directory.mkdir(exist_ok=True)
    with (directory / f"gpu_{index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield directory / f"gpu_{index}.json"


def run_guarded(train, cfg, directory):
    """Check again in the child, including children of schedulers started before this fix."""
    if os.name != "posix" or cfg.device != "cuda":
        return train(cfg, directory)
    meta = json.loads(os.environ.get("HRL_V2_STATUS_META") or "{}")
    if meta.get("batch_id") != "v17_custom_formations" or meta.get("gpu") is None:
        return train(cfg, directory)
    from .v17_distributed import load_dispatch_policy, _probe_live_host_resources
    index = int(meta["gpu"])
    root = Path(directory).resolve().parents[4]
    if (root / "arms" / meta["arm_key"]).resolve() != Path(directory).resolve():
        raise ValueError("GPU guard received inconsistent v17 arm metadata")
    while True:
        with _card_lock(root, index) as path:
            policy = load_dispatch_policy(root)
            probe = _probe_live_host_resources()
            now = time.time()
            if eligible(index, policy, probe, now, card_state(root, index)):
                # Keep concurrent launchers from spending the same free-memory sample.
                write_json(path, {"retry_at": now + 12, "reason": "startup spacing", "arm": meta["arm_key"]})
                break
        claim = Path(directory) / ".claim.lock"
        if claim.is_file() and claim.read_text().startswith(f"{meta['host_id']}:{os.getppid()}:"):
            claim.touch(exist_ok=True)
        time.sleep(15)
    try:
        return train(cfg, directory)
    except RuntimeError as error:
        if allocation_error(error):
            with _card_lock(root, index) as path:
                write_json(path, {"retry_at": time.time() + 900, "reason": "CUDA allocation failure",
                                  "arm": meta["arm_key"]})
        raise
