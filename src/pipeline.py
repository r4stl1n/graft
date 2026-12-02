"""Runs a plan made by the wizard in tui.py: several jobs one after another (standard library only).

  ./graft pipeline pipelines/<name>.json

The plan file is also the progress record: each step's state is written back into it, so the menu
can show where things stand, and running the same command again continues after the last finished
step. Real jobs (train, merge, quantize) are started through run.sh, so each has its own tmux
session, log and dashboard entry, exactly as if you had started it by hand.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = os.path.join(ROOT, ".venv", "bin", "python")
JOBS = ("train", "merge", "quantize", "abliterate")


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Plan:
    def __init__(self, path):
        self.path = path
        self.data = read_json(path)
        if not self.data:
            sys.exit(f"cannot read plan {path}")

    def save(self, **changes):
        self.data.update(changes, updated=time.time())
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)


def tell(plan, text):
    """Push notification, if notify.py is configured. Never lets a failure there stop the plan."""
    try:
        subprocess.run(["python3", os.path.join(ROOT, "src", "notify.py"), "say", f"Walkthrough {plan.data['name']}", text],
                       timeout=20)
    except Exception:
        pass


def session_alive(name):
    return subprocess.run(["tmux", "has-session", "-t", f"={name}"], capture_output=True).returncode == 0


def run_job(step):
    """Start one job through run.sh and wait for it. Returns (ok, state, note)."""
    name, kind = step["name"], step["kind"]
    run_dir = os.path.join(ROOT, "runs", name)
    st = read_json(os.path.join(run_dir, "status.json")) or {}
    if st.get("state") == "finished" and st.get("kind", "train") == kind:
        return True, "finished", "already done"
    args = list(step.get("args") or [])
    if kind == "train":
        has_ckpt = os.path.isdir(run_dir) and any(d.startswith("checkpoint-") for d in os.listdir(run_dir))
        if has_ckpt:
            args = ["--resume"]
        elif os.path.isdir(run_dir):
            args.append("--overwrite")
    elif os.path.isdir(os.path.join(ROOT, "models", name)) and "--overwrite" not in args:
        args.append("--overwrite")
    cmd = [os.path.join(ROOT, "run.sh"), name] + ([] if kind == "train" else [kind]) + args
    print("$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**os.environ, "NOTIFY_QUIET": "1"})
    if r.returncode:
        return False, "failed", (r.stderr or r.stdout).strip()
    time.sleep(3)
    while session_alive(name):
        time.sleep(2)
    for _ in range(5):   # the session is gone; give the job's last status write a moment
        if (read_json(os.path.join(run_dir, "status.json")) or {}).get("state") not in ("loading", "training", "saving", "running"):
            break
        time.sleep(1)
    st = read_json(os.path.join(run_dir, "status.json")) or {}
    state = st.get("state")
    if state == "finished":
        return True, "finished", ""
    if state == "stopped":
        return False, "stopped", "stopped by hand"
    return False, "failed", (st.get("error") or f"ended in state '{state}'; see logs/{name}.log").strip().splitlines()[0][:300]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    plan = Plan(os.path.abspath(sys.argv[1]))
    child = {"proc": None}

    def stop(signum, frame):
        if child["proc"] and child["proc"].poll() is None:
            child["proc"].terminate()
        for s in plan.data["steps"]:
            if s.get("state") == "running":
                s["state"] = "stopped"
        plan.save(state="stopped")
        sys.exit(130)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, stop)

    for s in plan.data["steps"]:
        if s.get("state") != "finished":
            s["state"], s["note"] = "pending", ""
    plan.save(state="running", pid=os.getpid(), started=plan.data.get("started") or time.time())

    for step in plan.data["steps"]:
        if step.get("state") == "finished":
            continue
        step["state"], step["started"] = "running", time.time()
        plan.save()
        print(f"\n=== {time.strftime('%F %T')}  {step['title']} ===", flush=True)
        kind = step["kind"]
        ok, state, note = True, "finished", ""
        if kind in JOBS:
            ok, state, note = run_job(step)
        elif kind in ("compare", "refusals"):
            child["proc"] = subprocess.Popen([PYTHON, os.path.join(ROOT, "src", f"{kind}.py")] + step["args"], cwd=ROOT)
            if child["proc"].wait() != 0:
                state, note = "skipped", "this check failed; see this pipeline's log"  # nice to have, not fatal
        elif kind == "pause":
            step["state"], step["finished"] = "finished", time.time()
            plan.save(state="paused")
            tell(plan, "training is done and it is waiting for you to try the result")
            print("paused: try the result, then continue from the menu (w)", flush=True)
            return
        elif kind == "delete":
            target = os.path.realpath(os.path.join(ROOT, "models", step["name"]))
            if os.path.dirname(target) == os.path.realpath(os.path.join(ROOT, "models")) and os.path.isdir(target):
                shutil.rmtree(target)
                note = f"removed models/{step['name']}"
        step["state"], step["note"], step["finished"] = state, note, time.time()
        if note:
            print(note, flush=True)
        if not ok:
            plan.save(state=state)
            tell(plan, f"{state} at step: {step['title']}" + (f"\n{note}" if note else ""))
            sys.exit(1)
        plan.save()
    plan.save(state="finished", finished=time.time())
    tell(plan, f"all {len(plan.data['steps'])} steps finished")
    print("\nall steps finished", flush=True)


if __name__ == "__main__":
    main()
