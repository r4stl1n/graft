"""After a reboot, continue what was running when the server went down (standard library only).

  ./graft resume            # what boot.sh runs, before it starts the dashboard
  ./graft resume --dry-run  # only say what would be continued

How it knows: while the dashboard runs it touches logs/.alive every 20 seconds, so that file's time is
when the server was last up. A job counts as interrupted if it was still reporting within five minutes
of that moment and its process is gone. Jobs that had already crashed earlier are left alone, so a job
that runs out of memory is never restarted in a loop.

What happens: an interrupted walkthrough is restarted (it continues at its current step); other jobs go
to the front of the queue, training with --resume from its last checkpoint, an abliteration search with
its own arguments (it continues from its last trial), merge and quantize from scratch.
Turn it off with:  touch .no-resume
"""

import json
import os
import subprocess
import sys
import time

import jobqueue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALIVE = os.path.join(ROOT, "logs", ".alive")
ACTIVE = ("loading", "training", "saving", "running")
SLACK = 300   # a long training step can go this long without a status update


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def args_of(st):
    """The command-line arguments a job was started with, rebuilt from its status file."""
    out = []
    for k, v in (st.get("args") or {}).items():
        if v is None or v is False or k in ("output", "resume", "overwrite", "name"):
            continue
        out += ["--" + k.replace("_", "-")] + ([] if v is True else [str(v)])
    return out


def interrupted(last_up):
    """(walkthroughs, jobs) that were alive when the server was last up and are not running now."""
    pipes, jobs, in_pipe = [], [], set()
    pdir = os.path.join(ROOT, "pipelines")
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        plan = read_json(os.path.join(pdir, f)) or {}
        if plan.get("state") == "running" and not jobqueue.pid_alive(plan.get("pid")) \
                and plan.get("updated", 0) >= last_up - 1800:   # a plan is only rewritten between steps
            pipes.append(plan["name"])
            in_pipe |= {s.get("name") for s in plan.get("steps") or []}
    rdir = os.path.join(ROOT, "runs")
    for name in sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []:
        st = read_json(os.path.join(rdir, name, "status.json")) or {}
        if st.get("state") in ACTIVE and not jobqueue.pid_alive(st.get("pid")) \
                and st.get("updated", 0) >= last_up - SLACK and name not in in_pipe:
            jobs.append((name, st))
    return pipes, jobs


def plan_for(name, st):
    kind = st.get("kind", "train")
    if kind == "train":
        run_dir = os.path.join(ROOT, "runs", name)
        has_ckpt = any(d.startswith("checkpoint-") and os.path.isfile(os.path.join(run_dir, d, "trainer_state.json"))
                       for d in os.listdir(run_dir))
        return kind, ["--resume"] if has_ckpt else args_of(st) + ["--overwrite"]
    if kind == "abliterate":
        return kind, args_of(st)          # the search continues from its last finished trial
    return kind, args_of(st) + ["--overwrite"]


def main():
    dry = "--dry-run" in sys.argv
    if os.path.exists(os.path.join(ROOT, ".no-resume")):
        return print("resume is turned off (.no-resume)")
    try:
        last_up = os.path.getmtime(ALIVE)
    except OSError:
        return print("no record of when the server was last up (the dashboard was not running); nothing resumed")
    pipes, jobs = interrupted(last_up)
    when = time.strftime("%F %T", time.localtime(last_up))
    if not pipes and not jobs:
        return print(f"server was last up at {when}; nothing was running then")
    done = []
    for name in pipes:
        print(f"continuing walkthrough {name}")
        done.append(f"walkthrough {name}")
        if not dry:
            cmd = (f"cd '{ROOT}' && .venv/bin/python src/pipeline.py pipelines/{name}.json 2>&1 "
                   f"| tee -i -a logs/{name}-pipeline.log")
            subprocess.run(["tmux", "new-session", "-d", "-s", f"{name}-pipeline", cmd], capture_output=True)
    if pipes and not dry:
        time.sleep(6)   # let it mark itself as running, so the queue waits for it
    for name, st in reversed(jobs):   # each goes to the front, so reversed keeps their order
        kind, args = plan_for(name, st)
        print(f"continuing {kind} job {name}: {' '.join(args)}")
        done.append(f"{kind} job {name}")
        if not dry:
            jobqueue.remove(name)
            jobqueue.add(name, kind, args, front=True)
    if jobs and not dry:
        jobqueue.ensure_runner()
    if done and not dry:
        subprocess.run(["python3", os.path.join(ROOT, "src", "notify.py"), "say", "Server restarted",
                        "Continuing: " + ", ".join(done)], timeout=20)


if __name__ == "__main__":
    main()
