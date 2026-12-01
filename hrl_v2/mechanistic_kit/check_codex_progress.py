"""Strictly read-only local progress inspector for Codex sessions and hrl_v2 experiment runs.

Zero network calls, zero proxy, zero model/API invocations.
Reads ONLY local Codex session JSONL files under ~/.codex/sessions/ and local run directories
under D:/Binich/project/SC2BA-Lab/hrl_v2/.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path

CODEX_DIR = Path.home() / ".codex"
SESSIONS_DIR = CODEX_DIR / "sessions"
HRL_ROOT = Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2")


def inspect_codex_sessions(top_n: int = 6) -> None:
    print("=== 1. CODEX LOCAL SESSIONS (READ-ONLY) ===")
    idx_map = {}
    idx_path = CODEX_DIR / "session_index.jsonl"
    if idx_path.exists():
        for line in idx_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                sid = obj.get("id") or obj.get("session_id")
                if sid:
                    idx_map[sid] = obj.get("thread_name") or obj.get("title") or ""
            except Exception:
                pass

    files = sorted(SESSIONS_DIR.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:top_n]
    now_ts = datetime.now().timestamp()
    for p in files:
        st = p.stat()
        mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        age_s = int(now_ts - st.st_mtime)
        # Parse user prompts & latest assistant/tool events
        first_user = ""
        last_user = ""
        last_assistant = ""
        last_tools = []
        sid = ""
        cwd = ""
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    rtype = rec.get("type", "")
                    payload = rec.get("payload") or {}
                    if rtype == "session_meta":
                        sid = payload.get("id", sid)
                        cwd = payload.get("cwd", cwd)
                    elif rtype == "event_msg":
                        et = payload.get("type", "")
                        if et == "user_message":
                            msg = str(payload.get("message", "")).strip()
                            if msg:
                                if not first_user:
                                    first_user = msg
                                last_user = msg
                        elif et == "agent_message":
                            msg = str(payload.get("message", "")).strip()
                            if msg:
                                last_assistant = msg
                    elif rtype == "response_item":
                        pt = payload.get("type", "")
                        role = payload.get("role", "")
                        if pt == "message" and role in ("user", "assistant"):
                            content = payload.get("content") or []
                            texts = []
                            for c in content:
                                if isinstance(c, dict) and c.get("text"):
                                    texts.append(str(c["text"]).strip())
                            joined = " ".join(texts).strip()
                            if joined:
                                if role == "user" and not joined.startswith("# AGENTS.md") and not joined.startswith("<environment_context>"):
                                    if not first_user:
                                        first_user = joined
                                    last_user = joined
                                elif role == "assistant":
                                    last_assistant = joined
                        elif pt in ("function_call", "custom_tool_call"):
                            tname = payload.get("name", pt)
                            args = str(payload.get("arguments", payload.get("input", "")))[:100].replace("\n", " ")
                            last_tools.append(f"{tname}({args})")
        except Exception as exc:
            print(f"  [WARN] failed reading {p.name}: {exc}")
            continue

        title = idx_map.get(sid, "")
        active_tag = "ACTIVE" if age_s <= 120 else f"idle {age_s // 60}m"
        print(f"\n[{active_tag}] {p.name}")
        print(f"  mtime={mtime} | size={st.st_size/1024:.1f} KB | cwd={cwd} | title={title}")
        if first_user:
            print(f"  first_user: {first_user[:160].replace(chr(10), ' ')}")
        if last_user and last_user != first_user:
            print(f"  last_user : {last_user[:160].replace(chr(10), ' ')}")
        if last_tools:
            print(f"  recent_tools ({len(last_tools)} total): {' -> '.join(last_tools[-3:])}")
        if last_assistant:
            print(f"  last_reply: {last_assistant[:500].replace(chr(10), ' ')}")
        # Check whether the very last event is task_complete (waiting for user) vs still running
        tail_events = []
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()[-15:]:
                rec = json.loads(line)
                rt = rec.get("type", "")
                pl = rec.get("payload") or {}
                if rt == "event_msg":
                    tail_events.append(pl.get("type", ""))
                elif rt == "response_item":
                    tail_events.append(f"{pl.get('type','')}:{pl.get('role','')}")
        except Exception:
            pass
        if tail_events:
            print(f"  tail_state: {' -> '.join(tail_events[-5:])}")


def inspect_run_batch(batch_dir: Path) -> None:
    if not batch_dir.exists():
        return
    arms_dir = batch_dir / "arms"
    done_files = list(arms_dir.rglob("done.json")) if arms_dir.exists() else []
    status_files = list(arms_dir.rglob("status.json")) if arms_dir.exists() else []
    states = Counter()
    recent_running = []
    now_ts = datetime.now().timestamp()
    for sf in status_files:
        try:
            d = json.loads(sf.read_text(encoding="utf-8"))
            st_name = d.get("state", "unknown")
            states[st_name] += 1
            if st_name == "running":
                age = int(now_ts - sf.stat().st_mtime)
                recent_running.append((age, sf.parent.relative_to(arms_dir).as_posix(), d.get("episodes"), d.get("target_episodes")))
        except Exception:
            pass
    # Also check manifest total if present
    manifest_total = None
    for mf in batch_dir.glob("*manifest*.json"):
        try:
            md = json.loads(mf.read_text(encoding="utf-8"))
            if isinstance(md, dict):
                if "arms" in md:
                    manifest_total = len(md["arms"])
                elif "groups" in md:
                    manifest_total = sum(len(g.get("arms", [])) for g in md["groups"])
        except Exception:
            pass
    print(f"  {batch_dir.name:28s} | done={len(done_files):4d}" +
          (f"/{manifest_total}" if manifest_total else "") +
          f" | status={dict(states)}")
    if recent_running:
        recent_running.sort(key=lambda x: x[0])
        for age, rel, ep, tep in recent_running[:5]:
            print(f"    -> running ({age}s ago): {rel} (ep {ep}/{tep})")


def main() -> None:
    inspect_codex_sessions(top_n=6)
    print("\n=== 2. LOCAL HRL_V2 RUN PROGRESS ===")
    runs_root = HRL_ROOT / "runs"
    for name in ("v16_pymarl_baselines", "v17_custom_formations", "v18_codebook_ops_ablation"):
        inspect_run_batch(runs_root / name)
    for d in sorted(runs_root.iterdir()):
        if d.is_dir() and d.name not in ("v16_pymarl_baselines", "v17_custom_formations", "v18_codebook_ops_ablation",
                                         "v14_dyim_v3", "v15_anneal_eval", "v13_dyim_scale", "v12_dyim_v2",
                                         "mvp_2plus2_steps40000_seed101", "pk", "smoke_real"):
            inspect_run_batch(d)
    parity_dir = HRL_ROOT / "figures" / "mechanistic_v14_v15" / "win_live_sc2_parity"
    if parity_dir.exists():
        items = list(parity_dir.rglob("probe_result.json"))
        print(f"  win_live_sc2_parity          | completed probes={len(items)}")


if __name__ == "__main__":
    main()
