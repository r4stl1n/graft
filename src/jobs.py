"""Shared plumbing for merge.py, quantize.py and abliterate.py (standard library only).

Each job writes runs/<name>/status.json so dashboard.py can show it next to training runs.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_MODEL = "unsloth/Qwen3.8-27B"  # default full-precision model; the -bnb-4bit repo is only for training
NAME_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, TypeError):
        return False
    except PermissionError:
        return True


def full_precision_of(model):
    """The 16-bit model a 4-bit one was made from, or None if that cannot be worked out."""
    if not model:
        return None
    if os.path.isdir(model) or model.startswith(("models/", "/", "./")):
        # a local 4-bit model from quantize.py --bnb4: its job recorded what it was made from
        st = read_json(os.path.join(ROOT, "runs", os.path.basename(os.path.normpath(model)), "status.json")) or {}
        return (st.get("args") or {}).get("model") if st.get("kind") == "quantize" else None
    stripped = re.sub(r"-(unsloth-)?bnb-4bit$", "", model)  # Unsloth's naming: <model>[-unsloth]-bnb-4bit
    return stripped if stripped != model else None


def save_tokenizer(sources, out):
    """Copy the tokenizer / processor (and chat template) from the first source that has one."""
    import transformers
    for src in sources:
        for cls in (transformers.AutoProcessor, transformers.AutoTokenizer):
            try:
                cls.from_pretrained(src).save_pretrained(out)
                return src
            except Exception:
                pass
    raise RuntimeError("could not load a tokenizer from: " + ", ".join(map(str, sources)))


def gpu_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0.0


def require_free_gpu():
    used = gpu_used_mb()
    if used > 3000:
        sys.exit(f"The GPU already has {used / 1024:.1f} GB in use (is a training run or another job active?). "
                 "This step needs the whole card; stop the other job first.")


def check_output(path, overwrite):
    """Refuse to write into a non-empty directory unless told to replace it. Call before Job()."""
    if os.path.isdir(path) and os.listdir(path) and not overwrite:
        sys.exit(f"{path} already exists and is not empty. Pass --overwrite to replace it, "
                 "or choose another --name/--output.")


def prepare_output(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)
    return path


def dir_bytes(path):
    total = 0
    for base, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(base, f))
            except OSError:
                pass
    return total


class Job:
    def __init__(self, name, kind, args):
        if not NAME_RE.fullmatch(name):
            sys.exit("--name may only contain letters, digits, '_', '-' and '.'")
        self.name, self.kind = name, kind
        self.dir = os.path.join(ROOT, "runs", name)
        prev = read_json(os.path.join(self.dir, "status.json")) or {}
        if prev.get("state") in ("loading", "training", "saving", "running") and pid_alive(prev.get("pid")):
            sys.exit(f"'{name}' is in use by a running {prev.get('kind', 'train')} job (pid {prev['pid']})")
        if prev and prev.get("kind", "train") != kind:
            sys.exit(f"'{name}' is already the name of a {prev.get('kind', 'train')} run; pick another --name")
        os.makedirs(self.dir, exist_ok=True)
        self.metrics_path = os.path.join(self.dir, "metrics.jsonl")
        self.status = {
            "kind": kind, "state": "running", "phase": "Starting", "progress": None,
            "started": time.time(), "updated": time.time(), "pid": os.getpid(),
            "args": {k: v for k, v in vars(args).items() if k != "name"}, "error": None,
        }
        self._lock = threading.Lock()
        self.write()
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def write(self, **changes):
        with self._lock:
            self.status.update(changes, updated=time.time())
            tmp = os.path.join(self.dir, "status.json.tmp")
            with open(tmp, "w") as f:
                json.dump(self.status, f)
            os.replace(tmp, os.path.join(self.dir, "status.json"))

    def _heartbeat(self):
        while self.status["state"] == "running":
            time.sleep(10)
            if self.status["state"] == "running":
                self.write()

    def phase(self, text, progress=None):
        print(f"\n== {text}", flush=True)
        self.write(phase=text, progress=progress)

    def reset_metrics(self):
        open(self.metrics_path, "w").close()

    def metric(self, **row):
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps({"time": time.time(), **row}) + "\n")

    def sh(self, cmd, on_line=None, check=True, **kw):
        """Run a command, streaming its output to ours (and to on_line). Returns the exit code."""
        print("$ " + " ".join(str(c) for c in cmd), flush=True)
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, errors="replace", **kw)
        try:
            for line in proc.stdout:
                if on_line and on_line(line) is False:
                    continue  # the callback asked for this line to stay out of the log
                sys.stdout.write(line)
                sys.stdout.flush()
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        code = proc.wait()
        if check and code:
            raise RuntimeError(f"{os.path.basename(str(cmd[0]))} exited with code {code}")
        return code

    def run(self, fn):
        """Run fn(); record finished / stopped / failed like train.py does."""
        def interrupt(signum, frame):
            raise KeyboardInterrupt(signal.Signals(signum).name)
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGHUP, interrupt)
        try:
            fn()
        except KeyboardInterrupt:
            self.write(state="stopped")
            print("\nstopped")
            sys.exit(130)
        except BaseException as e:
            self.write(state="failed", error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
            raise
        self.write(state="finished", finished=time.time(), progress=1.0)
