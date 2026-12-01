"""Record the engine's actual build and recover provenance for historical training arms."""
import json
import os
from pathlib import Path
import platform
import re


KNOWN_BUILDS = {69232: "4.6.2", 75689: "4.10.0", 97425: "5.0.16.97425"}


def record_engine(controller, destination, expected):
    ping = controller.ping()
    build = int(ping.base_build)
    if expected and build != int(expected):
        raise RuntimeError(f"Expected live SC2 build {expected}, got {ping.game_version} / B{build}")
    path = Path(destination)
    item = {"host_os":platform.system(), "sc2_version":ping.game_version, "base_build":build,
            "data_build":int(ping.data_build), "data_version":ping.data_version,
            "device":os.environ.get("HRL_V2_POLICY_DEVICE","unknown"), "evidence":"SC2 ResponsePing"}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return item


def arm_platform(runs, arm_dir, report):
    config_device = report["config"]["device"]
    engine = arm_dir / "engine.json"
    if engine.exists():
        doc = json.loads(engine.read_bytes())
    else:
        doc = {}
        log = arm_dir / "worker.log"
        if log.is_file():
            with log.open("rb") as f:
                prefix = f.read(48000).decode("utf-8","replace")
            version = re.search(r"Version:\s*B(\d+)",prefix)
            if version:
                build = int(version.group(1))
                os_name = "Linux" if "/bin/python" in prefix or "/SC2_x64\"" in prefix else "unknown"
                doc = {"host_os":os_name, "base_build":build, "sc2_version":KNOWN_BUILDS.get(build,"unknown"),
                       "evidence":str(log.relative_to(runs))}
        if not doc and arm_dir.is_relative_to(runs/"v18_codebook_ops_ablation"/"arms"):
            path = runs/"v18_codebook_ops_ablation/reproducibility/remote_engine_observations.json"
            if path.is_file():
                key = arm_dir.relative_to(runs/"v18_codebook_ops_ablation"/"arms").as_posix()
                doc = json.loads(path.read_bytes()).get(key,{})
        if not doc:
            catalog = runs/"v18_codebook_ops_ablation/reproducibility/historical_engine_observations.json"
            if catalog.is_file():
                doc = json.loads(catalog.read_bytes()).get(arm_dir.relative_to(runs).as_posix(),{})
    return {"host_os":doc.get("host_os","unknown"),"device":doc.get("device",config_device),
            "sc2_version":doc.get("sc2_version","unknown"), "base_build":doc.get("base_build"),
            "engine_evidence":doc.get("evidence","unverified")}


def matching_engines(left, right):
    return (left["host_os"] not in ("","unknown",None) and left["host_os"] == right["host_os"]
            and bool(left["base_build"]) and left["base_build"] == right["base_build"])
