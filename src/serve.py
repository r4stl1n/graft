"""Serve a GGUF model you made as an OpenAI-compatible API (standard library only; uses llama.cpp).

  ./graft serve start models/my-gguf            # http://127.0.0.1:8081/v1  (reach it through an SSH tunnel)
  ./graft serve start models/my-gguf --lan      # reachable from the network, protected by a generated key
  ./graft serve status
  ./graft serve stop

Any OpenAI client works: base URL http://localhost:8081/v1, model name anything. It runs in the tmux
session "serve" and holds the model in GPU memory until stopped, so stop it before training.
"""

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "serve.json")
BUILD = os.path.join(ROOT, "tools", "llama.cpp", "build-cuda")
SERVER = os.path.join(BUILD, "bin", "llama-server")


def state():
    try:
        with open(STATE) as f:
            st = json.load(f)
    except (OSError, ValueError):
        return None
    alive = subprocess.run(["tmux", "has-session", "-t", "=serve"], capture_output=True).returncode == 0
    if not alive:
        return None
    st["ready"] = healthy(st["port"])
    return st


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def pick_file(target):
    if os.path.isfile(target):
        return target
    files = sorted(f for f in os.listdir(target) if f.endswith(".gguf")) if os.path.isdir(target) else []
    if not files:
        sys.exit(f"no .gguf file in {target}. Make one first: ./run.sh <name> quantize --model <16-bit model> --gguf q4_k_m")
    best = next((f for f in files if "Q4_K_M" in f), min(files, key=lambda f: os.path.getsize(os.path.join(target, f))))
    return os.path.join(target, best)


def ensure_server():
    if os.path.isfile(SERVER):
        return
    if not os.path.isdir(BUILD):
        sys.exit("The GPU build of llama.cpp is missing. Make it once with: ./graft chat_gguf --build-gpu")
    print("building llama-server (one time, a few minutes)…", flush=True)
    cuda = next((d for d in sorted(os.listdir("/usr/local")) if d.startswith("cuda")
                 and os.path.isfile(f"/usr/local/{d}/bin/nvcc")), None)
    env = dict(os.environ, PATH=f"/usr/local/{cuda}/bin:" + os.environ["PATH"]) if cuda else None
    r = subprocess.run(["cmake", "--build", BUILD, "--target", "llama-server", "-j", str(max(1, (os.cpu_count() or 4) - 2))],
                       env=env)
    if r.returncode or not os.path.isfile(SERVER):
        sys.exit("could not build llama-server")


def start(a):
    if state():
        sys.exit("a model is already being served; stop it first: ./graft serve stop")
    file = pick_file(a.model if os.path.isabs(a.model) else os.path.join(ROOT, a.model))
    ensure_server()
    used = 0.0
    try:
        used = float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=10).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    if used > 3000:
        sys.exit(f"The GPU already has {used / 1024:.1f} GB in use. Stop the running job first.")
    key = secrets.token_urlsafe(24) if a.lan else None
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    cmd = [SERVER, "-m", file, "-ngl", "auto", "-c", str(a.context), "--host", host, "--port", str(a.port), "--jinja"]
    if key:
        cmd += ["--api-key", key]
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    line = " ".join(f"'{c}'" for c in cmd) + f" 2>&1 | tee -i '{ROOT}/logs/serve.log'"
    subprocess.run(["tmux", "new-session", "-d", "-s", "serve", line], check=True)
    with open(STATE, "w") as f:
        json.dump({"model": os.path.relpath(file, ROOT), "port": a.port, "host": host, "key": key,
                   "started": time.time(), "context": a.context}, f)
    os.chmod(STATE, 0o600)
    print(f"loading {os.path.relpath(file, ROOT)} …", flush=True)
    for _ in range(180):
        if healthy(a.port):
            break
        if subprocess.run(["tmux", "has-session", "-t", "=serve"], capture_output=True).returncode:
            os.remove(STATE)
            sys.exit("the server stopped while loading; see logs/serve.log")
        time.sleep(1)
    else:
        sys.exit("still loading after 3 minutes; check logs/serve.log")
    print(describe(state()))


def describe(st):
    if not st:
        return "nothing is being served"
    lan = st["host"] != "127.0.0.1"
    where = f"http://<this server>:{st['port']}/v1" if lan else f"http://localhost:{st['port']}/v1"
    out = [f"serving {st['model']}" + ("" if st.get("ready") else "  (still loading)"),
           f"  API base URL   {where}"]
    if lan:
        out.append(f"  API key        {st['key']}")
    else:
        out.append(f"  from your computer, open a tunnel first:  ssh -N -L {st['port']}:localhost:{st['port']} train@<server>")
    auth = f" -H 'Authorization: Bearer {st['key']}'" if st.get("key") else ""
    out.append(f"  try it         curl {where.replace('<this server>', 'SERVER')}/chat/completions{auth} "
               "-H 'Content-Type: application/json' -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'")
    out.append("  stop it        ./graft serve stop   (it holds GPU memory until then)")
    return "\n".join(out)


def stop():
    subprocess.run(["tmux", "kill-session", "-t", "=serve"], capture_output=True)
    if os.path.exists(STATE):
        os.remove(STATE)
    print("stopped")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("start")
    s.add_argument("model", help="a folder in models/ holding a .gguf, or a .gguf file")
    s.add_argument("--port", type=int, default=8081)
    s.add_argument("--context", type=int, default=8192)
    s.add_argument("--lan", action="store_true", help="listen on the network (with an API key) instead of localhost only")
    sub.add_parser("stop")
    sub.add_parser("status")
    a = p.parse_args()
    if a.action == "start":
        start(a)
    elif a.action == "stop":
        stop()
    else:
        print(describe(state()))


if __name__ == "__main__":
    main()
