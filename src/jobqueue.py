"""A waiting line for jobs: each starts when nothing else is running (standard library only).

  ./graft jobqueue add <name> [train|merge|quantize|abliterate] [args...]   # same arguments as run.sh
  ./graft jobqueue list
  ./graft jobqueue remove <name>
  ./graft jobqueue run          # the runner; 'add' starts it in the tmux session "queue" if needed

The line lives in queue.json. The runner starts the first entry through run.sh once no other job or
walkthrough is active, waits for it to end, then takes the next. A job that fails does not hold up
the ones behind it. The runner exits when the line is empty.
"""

import fcntl
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUEUE = os.path.join(ROOT, "queue.json")
KINDS = ("train", "merge", "quantize", "abliterate")
ACTIVE = ("loading", "training", "saving", "running")


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Locked:
    """queue.json, read and rewritten under a lock so the menu and the runner cannot trip over each other."""

    def __enter__(self):
        self.lock = open(QUEUE + ".lock", "w")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        self.items = read_json(QUEUE) or []
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            tmp = QUEUE + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.items, f, indent=1)
            os.replace(tmp, QUEUE)
        self.lock.close()


def items():
    return read_json(QUEUE) or []


def add(name, kind, args, front=False):
    with Locked() as q:
        if any(i["name"] == name for i in q.items):
            return f"'{name}' is already waiting in the queue"
        item = {"name": name, "kind": kind, "args": list(args), "added": time.time()}
        q.items.insert(0, item) if front else q.items.append(item)
    return None


def remove(name):
    with Locked() as q:
        before = len(q.items)
        q.items = [i for i in q.items if i["name"] != name]
        return len(q.items) < before


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def sessions():
    try:
        out = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True, timeout=10)
        return set(out.stdout.split())
    except (OSError, subprocess.SubprocessError):
        return set()


def busy():
    """Something that needs the machine is going on: a job, or a walkthrough between two of its steps."""
    runs = os.path.join(ROOT, "runs")
    for d in os.listdir(runs) if os.path.isdir(runs) else []:
        st = read_json(os.path.join(runs, d, "status.json")) or {}
        if st.get("state") in ACTIVE and pid_alive(st.get("pid")):
            return f"job {d}"
    pipes = os.path.join(ROOT, "pipelines")
    for f in os.listdir(pipes) if os.path.isdir(pipes) else []:
        plan = read_json(os.path.join(pipes, f)) or {}
        if plan.get("state") == "running" and pid_alive(plan.get("pid")):
            return f"walkthrough {plan.get('name')}"
    return None


def ensure_runner():
    if "queue" in sessions():
        return
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    cmd = f"cd '{ROOT}' && python3 src/jobqueue.py run 2>&1 | tee -i -a logs/queue.log"
    subprocess.run(["tmux", "new-session", "-d", "-s", "queue", cmd], capture_output=True)


def run():
    print(f"=== {time.strftime('%F %T')}  queue runner started ===", flush=True)
    while True:
        queue = items()
        if not queue:
            print("queue is empty; runner exits", flush=True)
            return
        why = busy()
        if why:
            time.sleep(5)
            continue
        with Locked() as q:
            if not q.items:
                continue
            job = q.items.pop(0)
        name, kind, args = job["name"], job["kind"], job.get("args") or []
        cmd = [os.path.join(ROOT, "run.sh"), name] + ([] if kind == "train" else [kind]) + args
        print(f"{time.strftime('%T')}  starting {name}: {' '.join(cmd[1:])}", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            print(f"  could not start: {(r.stderr or r.stdout).strip()}", flush=True)
            continue
        time.sleep(3)
        status = os.path.join(ROOT, "runs", name, "status.json")
        while name in sessions() or ((read_json(status) or {}).get("state") in ACTIVE
                                     and pid_alive((read_json(status) or {}).get("pid"))):
            time.sleep(3)
        st = read_json(status) or {}
        print(f"{time.strftime('%T')}  {name} ended: {st.get('state', 'no status written')}", flush=True)
        time.sleep(4)   # let the GPU memory come back before the next one checks it


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("add", "list", "remove", "run"):
        sys.exit(__doc__)
    if a[0] == "run":
        return run()
    if a[0] == "list":
        for i, job in enumerate(items(), 1):
            print(f"{i}. {job['name']}  {job['kind']}  {' '.join(job.get('args') or [])}")
        return
    if len(a) < 2:
        sys.exit(__doc__)
    name, rest = a[1], a[2:]
    if a[0] == "remove":
        sys.exit(0 if remove(name) else f"'{name}' is not in the queue")
    kind = "train"
    if rest and rest[0] in KINDS:
        kind, rest = rest[0], rest[1:]
    err = add(name, kind, rest)
    if err:
        sys.exit(err)
    ensure_runner()
    print(f"queued {name} ({kind}); position {len(items())}")


if __name__ == "__main__":
    main()
