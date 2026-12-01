"""Prepare paired v14 follow-ups or execute one arm in a fresh directory."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import socket
import sys
from time import time


V14 = "v14_dyim_v3"
V18 = "v18_codebook_ops_ablation"
V19 = "v19_fixed_capacity"
V20 = "v20_gentle_anneal"
SEEDS = (101, 202, 303)
OPS_MAPS = ("MMM", "1c3s5z", "3s5z_vs_3s6z")
CORE5 = ("3m", "2s3z", "3s5z", "1c3s5z", "MMM")
OPS = ("split", "merge", "prune")
TAIL_EPISODES = 4000
FILES = ("report.json", "done.json", "codebook_evolution.jsonl", "checkpoint_final.pt")


def read(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def arm_key(scenario, method, seed):
    return f"{scenario}/pool-all9/{method}/seed_{seed}"


def build_manifest(runs, batch):
    maps = {V18: OPS_MAPS, V19: OPS_MAPS[:2], V20: CORE5}[batch]
    arms = []
    for scenario in maps:
        for seed in SEEDS:
            ref = Path(V14) / "arms" / arm_key(scenario, "dyim-v3", seed)
            report = read(runs / ref / "report.json")
            cfg0 = report["config"]
            assert cfg0["seed"] == seed and cfg0["scenario"] == scenario
            assert cfg0["regime"] == "pool-all9" and cfg0["dynamic_codebook"]
            assert report["train_episodes"] == cfg0["train_episodes"]
            assert report["final_eval"]["episodes"] == 108
            if batch == V18:
                variants = [(f"ab-no-{op}", {"enable_" + op: False}) for op in OPS]
                fixed = runs / V14 / "arms" / arm_key(scenario, "ab-fixed-k", seed)
                if not (fixed / "done.json").exists():
                    variants.append(("ab-fixed-k", {"dynamic_codebook": False}))
            elif batch == V19:
                variants = [(f"ab-fixed-k{k}", {"dynamic_codebook": False, "init_prototypes": k})
                            for k in (16, 32, 48)]
            else:
                variants = [("dyim-v3-t040", {
                    "anneal_tail_episodes": TAIL_EPISODES, "anneal_temp_end": 0.40,
                    "anneal_entropy_end_frac": 0.30, "val_use_test_layouts": True,
                    "train_episodes": report["train_episodes"] + TAIL_EPISODES, "eval_every_episodes": 500,
                })]
            for method, changes in variants:
                config = deepcopy(cfg0)
                # The historical v14 trainer had no validation-selected checkpoint.
                config.update(save_best_checkpoint=False, adaptive_anneal=False, im_engage_gate=False)
                config.update(changes)
                arm = {"key": arm_key(scenario, method, seed), "config": config,
                       "reference": ref.as_posix(), "method": method,
                       "node": "gpu" if cfg0["device"] == "cuda" else "cpu"}
                if batch == V20:
                    source = runs / ref / "checkpoint_final.pt"
                    arm["resume_sha256"] = sha256(source.read_bytes()).hexdigest()
                arms.append(arm)
    result = {"batch": batch, "baseline": V14, "seeds": SEEDS,
              "expected_eval_episodes": 108, "arms": arms}
    if batch == V19:
        result["optional_anchors"] = []
        for arm in arms:
            if arm["method"] == "ab-fixed-k16":
                anchor = deepcopy(arm)
                sc, seed = anchor["config"]["scenario"], anchor["config"]["seed"]
                anchor.update(key=arm_key(sc, "dyim-v3-win-anchor", seed), method="dyim-v3-win-anchor")
                anchor["config"].update(dynamic_codebook=True, init_prototypes=8)
                result["optional_anchors"].append(anchor)
    return result


def validate_arm(path, arm):
    if not all((path / name).is_file() and (path / name).stat().st_size for name in FILES):
        return False
    from hrl_v2.config import HRLv2Config
    report, done = read(path / "report.json"), read(path / "done.json")
    expected = HRLv2Config.from_dict(arm["config"]).to_dict()
    config = report["config"]
    prov_path = path / "provenance.json"
    if prov_path.exists() and read(prov_path).get("host_os") == "Windows":
        engine = path / "engine.json"
        if not engine.exists() or read(engine).get("base_build") != 97425:
            return False
    skip = {"resume_from", "plan_path", "legacy_map_root"}
    if any(config.get(k) != v for k, v in expected.items() if k not in skip):
        return False
    return (report.get("backend") == "sc2ba"
            and report["train_episodes"] == done["train_episodes"] == expected["train_episodes"]
            and report["final_eval"]["episodes"] == 108
            and done["all9_win_rate"] == report["final_eval"]["all9_win_rate"])


def run_arm(root, manifest, key, out):
    from hrl_v2.config import HRLv2Config
    from hrl_v2.run_experiment import run_single
    matches = [a for a in manifest["arms"] + manifest.get("optional_anchors", []) if a["key"] == key]
    if len(matches) != 1:
        raise ValueError(f"Unknown or duplicate arm: {key}")
    arm = matches[0]
    batch_dir = (root / "hrl_v2" / "runs" / manifest["batch"]).resolve()
    if manifest["batch"] not in (V18, V19, V20) or not out.resolve().is_relative_to(batch_dir):
        raise ValueError("Output is outside the follow-up batch")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"An arm requires a fresh attempt directory: {out}")
    cfg = HRLv2Config.from_dict(arm["config"])
    cfg.plan_path = str(root / "bch/configs/v10_all13.json")
    if "resume_sha256" in arm:
        candidates = [batch_dir / "_inputs", root / "hrl_v2/runs"]
        source = next((p for base in candidates
                       if (p := base / arm["reference"] / "checkpoint_final.pt").is_file()
                       and sha256(p.read_bytes()).hexdigest() == arm["resume_sha256"]), None)
        if source is None:
            raise ValueError("Starting checkpoint does not match the frozen reference")
        cfg.resume_from = str(source)
    os.environ["HRL_V2_STATUS_META"] = json.dumps({
        "batch_id": manifest["batch"], "arm_key": key, "method": arm["method"],
        "host_id": socket.gethostname(), "direction": "forward",
    })
    dump(out / "provenance.json", {"key": key, "reference": arm["reference"], "host_os": platform.system(),
         "git_commit":os.environ.get("HRL_V2_SOURCE_COMMIT"), "device":cfg.device,
         "manifest_case": arm, "python": sys.version, "node": socket.gethostname(),
         "source_dir": str(Path(__file__).resolve().parents[2]),
         "sc2_path": os.environ.get("SC2PATH"), "started": time()})
    if sys.platform == "win32":
        from hrl_v2.trainer import resolve_device
        os.environ["HRL_V2_POLICY_DEVICE"] = str(resolve_device(cfg.device))
        os.environ["HRL_V2_ENGINE_AUDIT"] = str(out / "engine.json")
        os.environ["HRL_V2_EXPECT_BASE_BUILD"] = "97425"
    run_single(cfg, out)
    if not validate_arm(out, arm):
        raise RuntimeError(f"Post-run validation failed: {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "arm"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch", choices=(V18, V19, V20), required=True)
    parser.add_argument("--key")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    runs = root / "hrl_v2/runs"
    manifest = runs / args.batch / "manifest.json"
    if args.action == "prepare":
        result = build_manifest(runs, args.batch)
        if manifest.exists() and read(manifest)["arms"] != result["arms"]:
            raise RuntimeError(f"Existing manifest differs: {manifest}")
        if not manifest.exists():
            dump(manifest, result)
        print(f"{args.batch}: {len(result['arms'])} arms")
    else:
        if not args.key or not args.out:
            parser.error("arm requires --key and --out")
        run_arm(root, read(manifest), args.key, args.out)


if __name__ == "__main__":
    main()
