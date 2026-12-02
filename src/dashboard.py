"""Live dashboard for training runs (train.py) and model jobs (merge.py, quantize.py, abliterate.py).

Run on the training server (no extra dependencies):
  ./graft dashboard                 # http://127.0.0.1:8080, reachable via SSH tunnel
  ./graft dashboard --host 0.0.0.0  # reachable from the LAN (no auth!)

From your laptop:
  ssh -N -L 8080:localhost:8080 train@<server>   then open http://localhost:8080
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"
MODELS = ROOT / "models"
ACTIVE = {"loading", "training", "saving", "running"}
NAME_RE = re.compile(r"[\w-][\w.-]*")  # no leading dot: keeps ".." out of paths


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_status(run_dir):
    try:
        st = json.loads((run_dir / "status.json").read_text())
    except (OSError, ValueError):
        return None
    st["name"] = run_dir.name
    st.setdefault("kind", "train")
    if st.get("state") in ACTIVE and not pid_alive(st.get("pid")):
        st["state"] = "died"  # killed hard (OOM killer, SIGKILL, reboot) before it could report
    st["heartbeat_age"] = time.time() - st.get("updated", 0)
    return st


def list_runs():
    if not RUNS.is_dir():
        return []
    runs = [s for d in RUNS.iterdir() if d.is_dir() and (s := read_status(d))]
    runs.sort(key=lambda s: s.get("updated", 0), reverse=True)
    return [{k: s.get(k) for k in ("name", "kind", "state", "step", "max_steps", "updated")} for s in runs]


def read_metrics(run_dir, offset):
    """Rows appended since byte `offset`. Returns (rows, new_offset, reset)."""
    try:
        with open(run_dir / "metrics.jsonl", "rb") as f:
            size = f.seek(0, 2)
            reset = offset > size  # file was rewritten (run restarted): send everything again
            if reset:
                offset = 0
            f.seek(offset)
            data = f.read()
    except OSError:
        return [], 0, offset > 0
    end = data.rfind(b"\n") + 1  # a partially written last line is picked up next poll
    rows = []
    for line in data[:end].splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows, offset + end, reset


def tail_log(name, max_lines=200):
    path = LOGS / f"{name}.log"
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 256 * 1024))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    # progress bars redraw with \r; keep only the final state of each line
    lines = [ln.rsplit("\r", 1)[-1] for ln in data.split("\n")]
    lines = [re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", ln) for ln in lines]  # colors + cursor moves
    return "\n".join(lines[-max_lines:])


_size_cache = {}


def dir_size(p):
    try:
        mtime = p.stat().st_mtime
    except OSError:
        _size_cache.pop(p, None)
        return 0
    if _size_cache.get(p, (None,))[0] != mtime:
        total = 0
        for f in p.rglob("*"):
            try:
                total += f.stat().st_size if f.is_file() else 0
            except OSError:
                pass  # the trainer deletes old checkpoints while we look
        _size_cache[p] = (mtime, total)
    return _size_cache[p][1]


def system_stats(name):
    disk = shutil.disk_usage(RUNS if RUNS.is_dir() else ROOT)
    mem = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            mem[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    ckpts = []
    run_dir = RUNS / name if name and NAME_RE.fullmatch(name) else None
    if run_dir and run_dir.is_dir():
        for d in run_dir.iterdir():
            if re.fullmatch(r"checkpoint-\d+|lora|merged_16bit|gguf", d.name):
                try:
                    ckpts.append({"name": d.name, "bytes": dir_size(d), "mtime": d.stat().st_mtime})
                except OSError:
                    pass  # rotated away mid-listing
        ckpts.sort(key=lambda c: (not c["name"].startswith("checkpoint-"),
                                  int(c["name"].split("-")[1]) if c["name"].startswith("checkpoint-") else 0))
        out = Path((read_status(run_dir) or {}).get("output") or "")
        if out.is_absolute() and out.is_dir():  # merge/quantize/abliterate jobs write a model elsewhere
            try:
                shown = str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out)
                ckpts.append({"name": shown + "/", "bytes": dir_size_deep(out), "mtime": out.stat().st_mtime})
            except OSError:
                pass
    return {"disk_total": disk.total, "disk_free": disk.free,
            "ram_total": mem.get("MemTotal"), "ram_available": mem.get("MemAvailable"),
            "run_bytes": dir_size_total(run_dir) if run_dir and run_dir.is_dir() else 0,
            "checkpoints": ckpts}


def dir_size_total(p):
    total = 0
    try:
        for e in p.iterdir():
            total += dir_size(e) if e.is_dir() else e.stat().st_size
    except OSError:
        pass
    return total


def dir_size_deep(p):
    """Like dir_size but always fresh for the top level (files are still being written into it)."""
    return dir_size_total(p)


def list_models():
    """Everything in models/: what kind of model it is and how big."""
    out = []
    if not MODELS.is_dir():
        return out
    for m in sorted(MODELS.iterdir(), key=lambda d: d.name):
        if not m.is_dir():
            continue
        try:
            ggufs = sorted(f.name for f in m.glob("*.gguf"))
            try:
                cfg = json.loads((m / "config.json").read_text())
            except (OSError, ValueError):
                cfg = None
            if cfg is not None:
                kind = "4-bit" if "quantization_config" in cfg else "16-bit"
            elif ggufs:
                kind = "GGUF"
            else:
                kind = "incomplete"
            job = read_status(RUNS / m.name) or {}
            out.append({"name": m.name, "type": kind, "files": ggufs, "bytes": dir_size_total(m),
                        "mtime": m.stat().st_mtime, "made_by": job.get("kind"), "state": job.get("state"),
                        "source": (job.get("args") or {}).get("model") or (job.get("args") or {}).get("run")
                        or (job.get("args") or {}).get("adapter")})
        except OSError:
            pass
    return out


DATA = ROOT / "data"
UPLOAD_MAX = 1024 ** 3
FILE_RE = re.compile(r"[\w-][\w. -]*\.(jsonl|json|csv|tsv)")


def list_data():
    out = []
    for p in sorted(DATA.glob("*")) if DATA.is_dir() else []:
        if p.is_file() and p.suffix.lower() in (".jsonl", ".json", ".csv", ".tsv"):
            st = p.stat()
            out.append({"name": p.name, "bytes": st.st_size, "modified": st.st_mtime,
                        "trainable": p.suffix.lower() == ".jsonl"})
    return out


def check_data(name):
    import data_tool
    _, rep = data_tool.analyse(str(DATA / name))
    rep["advice"] = data_tool.advice(rep)
    rep["file"] = f"data/{name}"
    return rep


def save_upload(name, stream, length, overwrite):
    """Store an uploaded file in data/. Anything that is not JSONL is also converted to data/<stem>.jsonl."""
    import data_tool
    DATA.mkdir(exist_ok=True)
    target = DATA / name
    converted = None if target.suffix.lower() == ".jsonl" else DATA / (target.stem + ".jsonl")
    for p in (target, converted):
        if p is not None and p.exists() and not overwrite:
            return 409, {"error": f"data/{p.name} already exists", "exists": p.name}
    tmp = target.with_name(target.name + ".part")
    with open(tmp, "wb") as f:
        left = length
        while left > 0:
            chunk = stream.read(min(left, 1 << 20))
            if not chunk:
                break
            f.write(chunk)
            left -= len(chunk)
    if left:
        tmp.unlink(missing_ok=True)
        return 400, {"error": "the upload was cut off"}
    os.replace(tmp, target)
    try:
        good, rep = data_tool.analyse(str(target))
    except Exception as e:
        return 200, {"saved": f"data/{name}", "error": f"saved, but it could not be read: {e}"}
    rep["advice"] = data_tool.advice(rep)
    rep["file"] = f"data/{name}"
    rep["saved"] = f"data/{name}"
    if converted is not None and good:
        data_tool.write_jsonl(good, str(converted))
        rep["converted"] = f"data/{converted.name}"
    return 200, rep


def compare_runs():
    """One row per training run: its settings, where the loss ended, and its score if it has one."""
    out = []
    for d in sorted(RUNS.iterdir(), key=lambda p: -p.stat().st_mtime) if RUNS.is_dir() else []:
        st = read_status(d) if d.is_dir() else None
        if not st or st.get("kind") != "train":
            continue
        rows, _, _ = read_metrics(d, 0)
        train = [(r["step"], r["loss"]) for r in rows if "loss" in r and "train_loss" not in r]
        evals = [(r["step"], r["eval_loss"]) for r in rows if "eval_loss" in r]
        if len(train) > 400:   # enough for a chart
            k = len(train) / 400
            train = [train[int(i * k)] for i in range(400)] + [train[-1]]
        try:
            score = json.loads((d / "compare.json").read_text()).get("score")
        except (OSError, ValueError):
            score = None
        a = st.get("args") or {}
        tail = [l for _, l in train[-20:]]
        out.append({"name": st["name"], "state": st.get("state"), "model": a.get("model"), "lr": a.get("lr"),
                    "rank": a.get("lora_r"), "batch": f"{a.get('batch_size')}x{a.get('grad_accum')}",
                    "epochs": a.get("epochs"), "step": st.get("step"), "max_steps": st.get("max_steps"),
                    "loss": sum(tail) / len(tail) if tail else None,
                    "eval_loss": min((l for _, l in evals), default=None), "best_step": st.get("best_step"),
                    "seconds": (st.get("finished") or st.get("updated") or 0) - st.get("started", 0),
                    "score": score, "train": train, "eval": evals})
    return out


def read_samples(run_dir):
    rows = []
    try:
        for line in open(run_dir / "samples.jsonl"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return rows


def gpu_stats():
    q = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) != 7:
            continue

        def num(x):
            try:
                return float(x)
            except ValueError:
                return None

        gpus.append({"name": p[0], "util": num(p[1]), "mem_used": num(p[2]), "mem_total": num(p[3]),
                     "temp": num(p[4]), "power": num(p[5]), "power_limit": num(p[6])})
    return gpus


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            self.route()
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser went away
        except Exception as e:  # one bad request must not take a poll cycle down with a traceback
            try:
                self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))
            except OSError:
                pass

    def do_POST(self):
        try:
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path != "/api/upload":
                return self.send(404, '{"error": "not found"}')
            # A custom header cannot be sent cross-site without a preflight we never answer, so a web
            # page you happen to have open cannot push files in through your tunnel.
            if self.headers.get("X-Upload") != "1":
                return self.send(403, '{"error": "uploads must come from the dashboard page"}')
            name = os.path.basename(q.get("name", "")).strip()
            if not FILE_RE.fullmatch(name):
                return self.send(400, json.dumps({"error": "File name must end in .jsonl, .json, .csv or .tsv and "
                                                           "use only letters, digits, spaces, '.', '_' and '-'."}))
            name = name.replace(" ", "_")
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= UPLOAD_MAX:
                return self.send(413, json.dumps({"error": "The file is empty or larger than 1 GB."}))
            code, body = save_upload(name, self.rfile, length, q.get("overwrite") == "1")
            self.send(code, json.dumps(body))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))
            except OSError:
                pass

    def route(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        name = q.get("name", "")
        if url.path == "/":
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if url.path == "/api/runs":
            return self.send(200, json.dumps(list_runs()))
        if url.path == "/api/gpu":
            return self.send(200, json.dumps(gpu_stats()))
        if url.path == "/api/models":
            return self.send(200, json.dumps(list_models()))
        if url.path == "/api/system":
            return self.send(200, json.dumps(system_stats(name)))
        if url.path == "/api/data":
            return self.send(200, json.dumps(list_data()))
        if url.path == "/api/datacheck":
            f = os.path.basename(q.get("file", ""))
            if not FILE_RE.fullmatch(f) or not (DATA / f).is_file():
                return self.send(404, '{"error": "no such data file"}')
            return self.send(200, json.dumps(check_data(f)))
        if url.path == "/api/compare":
            return self.send(200, json.dumps(compare_runs()))
        if url.path == "/api/samples":
            if not NAME_RE.fullmatch(name):
                return self.send(400, '{"error": "bad run name"}')
            try:
                score = json.loads((RUNS / name / "compare.json").read_text())
            except (OSError, ValueError):
                score = None
            try:
                refusals = json.loads((RUNS / name / "refusals.json").read_text())
            except (OSError, ValueError):
                refusals = None
            return self.send(200, json.dumps({"samples": read_samples(RUNS / name), "compare": score,
                                              "refusals": refusals}))
        if url.path in ("/api/run", "/api/log", "/api/dataset", "/api/trials"):
            if not NAME_RE.fullmatch(name):
                return self.send(400, '{"error": "bad run name"}')
            if url.path == "/api/log":
                return self.send(200, json.dumps({"log": tail_log(name)}))
            if url.path in ("/api/dataset", "/api/trials"):
                try:
                    return self.send(200, (RUNS / name / (url.path[5:] + ".json")).read_bytes())
                except OSError:
                    return self.send(200, "null")  # not written yet; the page keeps polling
            st = read_status(RUNS / name)
            if st is None:
                return self.send(404, '{"error": "no such run"}')
            try:
                offset = max(0, int(q.get("offset", "0") or 0))
            except ValueError:
                offset = 0
            rows, offset, reset = read_metrics(RUNS / name, offset)
            return self.send(200, json.dumps({"status": st, "metrics": rows, "offset": offset,
                                              "reset": reset, "now": time.time()}))
        self.send(404, '{"error": "not found"}')


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Graft</title>
<style>
:root {
  color-scheme: light;
  --page: #f4f4f2; --surface-1: #fcfcfb; --border: #e3e2de; --grid: #ebeae6;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #7a7974;
  --series-1: #2a78d6; --series-2: #eb6834;
  --good: #0ca30c; --good-text: #006300; --warning: #fab219; --critical: #d03b3b;
  --track: #e8e7e3;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #121211; --surface-1: #1a1a19; --border: #2e2e2b; --grid: #2a2a27;
    --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #8f8e86;
    --series-1: #3987e5; --series-2: #d95926;
    --good-text: #0ca30c; --track: #2e2e2b;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text-primary);
  font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1280px; margin: 0 auto; padding: 20px 24px 48px; }
header { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 16px; }
h1 { font-size: 18px; font-weight: 600; margin: 0 8px 0 0; }
label.ctl { display: flex; align-items: center; gap: 6px; color: var(--text-secondary); font-size: 13px; }
select { font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; }
.updated { margin-left: auto; color: var(--text-muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 12px; }
.tile .k { color: var(--text-secondary); font-size: 12px; }
.tile .v { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 2px; white-space: nowrap; }
.tile .s { color: var(--text-muted); font-size: 12px; font-variant-numeric: tabular-nums; margin-top: 2px; }
.bar { height: 6px; background: var(--track); border-radius: 3px; margin-top: 8px; overflow: hidden; }
.bar > div { height: 100%; background: var(--series-1); border-radius: 3px; width: 0; transition: width .4s; }
.status { display: inline-flex; align-items: center; gap: 8px; }
.status .icon { font-size: 16px; line-height: 1; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 12px; margin-bottom: 12px; }
.chart h2, .panel h2 { font-size: 14px; font-weight: 600; margin: 0 0 2px; }
.chart .sub { color: var(--text-muted); font-size: 12px; margin-bottom: 6px; min-height: 18px; }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--text-secondary); margin-bottom: 4px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { display: inline-block; width: 14px; height: 0; border-top: 2px solid; }
.plot { position: relative; height: 220px; }
.plot svg { display: block; width: 100%; height: 100%; overflow: visible; }
.plot .empty { position: absolute; inset: 0; display: grid; place-items: center; color: var(--text-muted); font-size: 13px; }
.axis text { fill: var(--text-muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.gridline { stroke: var(--grid); stroke-width: 1; }
.crosshair { stroke: var(--text-muted); stroke-width: 1; stroke-dasharray: 3 3; }
.tip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,.12);
  white-space: nowrap; display: none; z-index: 2; }
.tip .t { color: var(--text-muted); margin-bottom: 4px; }
.tip .row { display: flex; align-items: center; gap: 8px; }
.tip .row b { font-variant-numeric: tabular-nums; }
.tip .row span { color: var(--text-secondary); }
.tip i { display: inline-block; width: 12px; border-top: 2px solid; }
.panel { margin-bottom: 12px; }
pre.log { margin: 8px 0 0; max-height: 340px; overflow: auto; font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
  color: var(--text-secondary); white-space: pre-wrap; word-break: break-all; }
.error { border-color: var(--critical); }
.error pre { color: var(--text-primary); }
details summary { cursor: pointer; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; margin-top: 8px; }
th, td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid); }
th { color: var(--text-secondary); font-weight: 600; position: sticky; top: 0; background: var(--surface-1); }
.tablewrap { max-height: 360px; overflow: auto; }
.muted { color: var(--text-muted); }
.drop { display: block; border: 1.5px dashed var(--border); border-radius: 10px; padding: 22px; text-align: center;
  color: var(--text-secondary); cursor: pointer; margin: 10px 0 6px; }
.drop.over, .drop:hover { border-color: var(--series-1); color: var(--text-primary); }
.pick { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 8px 0; }
.pick label { display: inline-flex; gap: 6px; align-items: center; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; margin: 4px 0; color: var(--text-secondary); font-size: 13px; }
.legend i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
#files tr.pickable { cursor: pointer; } #files tr.on td { background: var(--grid); }
#files td:first-child, #files th:first-child, #cmpTable td:first-child, #cmpTable th:first-child { text-align: left; }
.qa { border-top: 1px solid var(--border); padding: 8px 0; }
.qa .q { font-weight: 600; margin-bottom: 4px; }
.qa dl { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px; margin: 0; }
.qa dt { color: var(--text-muted); } .qa dd { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
.histrow { display: grid; grid-template-columns: 90px 1fr 60px; gap: 8px; align-items: center; font-size: 13px; }
.histrow .bar { height: 10px; }
.note { margin: 6px 0; } .note::before { content: "! "; color: var(--warning); font-weight: 700; }
.stale { opacity: .55; transition: opacity .2s; }
h3 { font-size: 13px; font-weight: 600; margin: 0 0 2px; }
.tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); margin-bottom: 16px; }
.tabs button { font: inherit; font-weight: 500; color: var(--text-secondary); background: none; border: none;
  padding: 8px 14px; margin-bottom: -1px; border-bottom: 2px solid transparent; cursor: pointer;
  display: inline-flex; align-items: center; gap: 6px; border-radius: 6px 6px 0 0; }
.tabs button:hover { color: var(--text-primary); background: var(--surface-1); }
.tabs button[aria-selected="true"] { color: var(--text-primary); border-bottom-color: var(--series-1); }
.tabs button:focus-visible { outline: 2px solid var(--series-1); outline-offset: -2px; }
.badge { font-size: 11px; font-weight: 600; line-height: 1; padding: 3px 6px; border-radius: 999px;
  color: #1a1a19; background: var(--warning); }
.tabpanel[hidden], label.ctl[hidden] { display: none; }
.sub { color: var(--text-muted); font-size: 12px; }
.dstats { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 16px 20px; margin: 12px 0 16px; }
.dstat .k { color: var(--text-secondary); font-size: 12px; }
.dstat .v { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
.dstat .s { color: var(--text-muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.flag { display: inline-flex; gap: 6px; align-items: baseline; }
.flag .icon { font-weight: 700; }
.samples pre { background: var(--page); border: 1px solid var(--border); border-radius: 8px; padding: 10px;
  max-height: 320px; overflow: auto; font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
  white-space: pre-wrap; word-break: break-word; color: var(--text-primary); }
.twocol { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; margin-bottom: 12px; }
.twocol .panel { margin: 0; }
dl.kv { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; margin: 8px 0 0; font-size: 13px; }
dl.kv dt { color: var(--text-secondary); }
dl.kv dd { margin: 0; font-variant-numeric: tabular-nums; word-break: break-all; }
#ckpts td:first-child, #ckpts th:first-child { text-align: left; }
#models td, #models th, #trials td:last-child, #trials th:last-child { text-align: left; }
#models td:nth-child(3), #models th:nth-child(3) { text-align: right; }
#models td.use { color: var(--text-secondary); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
[data-kind][hidden], .tabs button[hidden] { display: none; }
.hist-limit { stroke: var(--text-secondary); stroke-width: 1.5; stroke-dasharray: 4 3; }
.hist-cut { fill: var(--grid); opacity: .6; }
.hist-label { fill: var(--text-secondary); font-size: 11px; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Graft</h1>
    <label class="ctl">Run <select id="run"></select></label>
    <label class="ctl">Loss smoothing
      <select id="smooth">
        <option value="0">Off</option><option value="0.6">0.6</option>
        <option value="0.9" selected>0.9</option><option value="0.97">0.97</option>
      </select>
    </label>
    <span class="updated" id="updated"></span>
  </header>

  <div id="errorBox" class="card panel error" hidden>
    <h2>Run failed</h2><pre class="log" id="errorText"></pre>
  </div>

  <nav class="tabs" role="tablist" aria-label="Dashboard sections">
    <button role="tab" id="tabbtn-overview" aria-controls="tab-overview" data-tab="overview">Overview</button>
    <button role="tab" id="tabbtn-data" aria-controls="tab-data" data-tab="data">Data <span class="badge" id="dataBadge" hidden></span></button>
    <button role="tab" id="tabbtn-run" aria-controls="tab-run" data-tab="run">Run &amp; checkpoints</button>
    <button role="tab" id="tabbtn-log" aria-controls="tab-log" data-tab="log">Log</button>
    <button role="tab" id="tabbtn-models" aria-controls="tab-models" data-tab="models">Models</button>
    <button role="tab" id="tabbtn-compare" aria-controls="tab-compare" data-tab="compare">Compare runs</button>
    <button role="tab" id="tabbtn-files" aria-controls="tab-files" data-tab="files">Data files</button>
  </nav>

  <div class="tabpanel" id="tab-overview" role="tabpanel" aria-labelledby="tabbtn-overview">
  <section class="tiles" id="tiles">
    <div class="card tile"><div class="k">Status</div><div class="v status" id="tStatus">-</div><div class="s" id="tStatusSub"></div></div>
    <div class="card tile"><div class="k">Progress</div><div class="v" id="tStep">-</div><div class="bar"><div id="tBar"></div></div><div class="s" id="tStepSub"></div></div>
    <div class="card tile"><div class="k" id="tEtaK">Time remaining</div><div class="v" id="tEta">-</div><div class="s" id="tEtaSub"></div></div>
    <div class="card tile" data-kind="train"><div class="k">Training loss (smoothed)</div><div class="v" id="tLoss">-</div><div class="s" id="tLossSub"></div></div>
    <div class="card tile" data-kind="train"><div class="k">Throughput</div><div class="v" id="tSpeed">-</div><div class="s" id="tSpeedSub"></div></div>
    <div class="card tile"><div class="k">GPU</div><div class="v" id="tGpu">-</div><div class="s" id="tGpuSub"></div></div>
    <div class="card tile"><div class="k">Disk free</div><div class="v" id="tDisk">-</div><div class="s" id="tDiskSub"></div></div>
  </section>

  <section class="charts" data-kind="train">
    <div class="card chart"><h2>Loss</h2><div class="sub" id="lossSub"></div><div class="legend" id="lossLegend"></div><div class="plot" id="cLoss"></div></div>
    <div class="card chart"><h2>Learning rate</h2><div class="sub">per optimizer step</div><div class="plot" id="cLr"></div></div>
    <div class="card chart"><h2>Gradient norm</h2><div class="sub">spikes often precede loss blow-ups</div><div class="plot" id="cGrad"></div></div>
    <div class="card chart"><h2>GPU memory reserved by training (GB)</h2><div class="sub" id="memSub"></div><div class="plot" id="cMem"></div></div>
  </section>

  <section data-kind="abliterate" hidden>
    <div class="charts">
      <div class="card chart"><h2>Refusals per trial</h2><div class="sub" id="refSub"></div><div class="plot" id="cRef"></div></div>
      <div class="card chart"><h2>KL divergence per trial</h2><div class="sub">how far harmless answers drift from the original model · lower is better</div><div class="plot" id="cKl"></div></div>
    </div>
    <div class="card panel"><h2>Best trade-offs</h2><div class="sub" id="trialSub">Listed when the search finishes.</div>
      <div class="tablewrap"><table id="trials"></table></div></div>
  </section>

  <section class="card panel" data-kind="merge quantize" hidden>
    <h2 id="jobTitle"></h2><div class="sub" id="jobSub"></div>
  </section>

  </div>

  <div class="tabpanel" id="tab-data" role="tabpanel" aria-labelledby="tabbtn-data" hidden>
  <section class="card panel" id="dataPanel">
    <h2>Training data <span class="muted" style="font-weight:400" id="dataPath"></span></h2>
    <div class="sub" id="dataNote">Stats appear once the dataset is tokenized (just before step 1).</div>
    <div class="dstats" id="dstats"></div>
    <h3>Example length (tokens, after the chat template)</h3>
    <div class="sub" id="histSub"></div>
    <div class="plot" id="cHist"></div>
    <details class="samples" style="margin-top:12px"><summary>Random examples exactly as the model sees them</summary><div id="samples"></div></details>
  </section>

  </div>

  <div class="tabpanel" id="tab-run" role="tabpanel" aria-labelledby="tabbtn-run" hidden>
  <section class="twocol">
    <div class="card panel"><h2>Run config</h2><dl class="kv" id="config"></dl></div>
    <div class="card panel"><h2>Checkpoints &amp; outputs</h2><div class="sub" id="ckptSub"></div>
      <div class="tablewrap"><table id="ckpts"></table></div></div>
  </section>
  <section class="card panel" data-kind="train">
    <h2>Answers</h2><div class="sub" id="answersSub"></div>
    <div id="scoreLine"></div>
    <div id="answers"></div>
  </section>

  </div>

  <div class="tabpanel" id="tab-log" role="tabpanel" aria-labelledby="tabbtn-log" hidden>
  <section class="card panel">
    <h2>Log <span class="muted" style="font-weight:400" id="logPath"></span></h2>
    <pre class="log" id="log"></pre>
  </section>

  <section class="card panel">
    <details id="tableDetails" open><summary>Metrics table (latest 200 logged steps)</summary>
      <div class="tablewrap"><table id="table"></table></div>
    </details>
  </section>
  </div>

  <div class="tabpanel" id="tab-models" role="tabpanel" aria-labelledby="tabbtn-models" hidden>
  <section class="card panel">
    <h2>Models <span class="muted" style="font-weight:400">models/</span></h2>
    <div class="sub" id="modelsSub"></div>
    <div class="tablewrap" style="max-height:none"><table id="models"></table></div>
  </section>
  </div>

  <div class="tabpanel" id="tab-compare" role="tabpanel" aria-labelledby="tabbtn-compare" hidden>
  <section class="card panel">
    <h2>Training loss, side by side</h2>
    <div class="sub">Tick up to four training runs. Lower is better only when eval loss and the scores agree.</div>
    <div id="cmpPick" class="pick"></div>
    <div id="cmpLegend" class="legend"></div>
    <div class="chart" id="cmpChart" style="height:280px"></div>
  </section>
  <section class="card panel">
    <h2>Runs</h2>
    <div class="tablewrap" style="max-height:none"><table id="cmpTable"></table></div>
  </section>
  </div>

  <div class="tabpanel" id="tab-files" role="tabpanel" aria-labelledby="tabbtn-files" hidden>
  <section class="card panel">
    <h2>Add a data file</h2>
    <div class="sub">JSONL is used as it is. CSV, TSV and JSON are also converted to JSONL (one question column and one answer column are enough). Files go to <code>data/</code> on the server.</div>
    <label class="drop" id="drop"><input type="file" id="file" accept=".jsonl,.json,.csv,.tsv" hidden>
      <span id="dropText">Choose a file, or drop one here</span></label>
    <div id="uploadMsg" class="sub" role="status"></div>
  </section>
  <section class="twocol">
    <div class="card panel"><h2>Files in data/</h2>
      <div class="tablewrap"><table id="files"></table></div></div>
    <div class="card panel"><h2 id="reportTitle">Check</h2>
      <div class="sub" id="reportSub">Pick a file to see how many usable examples it has and what is wrong with the rest.</div>
      <div id="report"></div></div>
  </section>
  </div>
</main>

<script>
const $ = id => document.getElementById(id);
const POLL_MS = 5000;
let current = null, metrics = [], metricsOffset = 0, status = null, dataset = null, serverSkew = 0, lastRender = 0;

// ---------- formatting ----------
const fmtNum = (v, d = 4) => v == null || !isFinite(v) ? '-' : (+v).toFixed(d);
const fmtSci = v => v == null || !isFinite(v) ? '-' : (v === 0 ? '0' : (+v).toExponential(2));
function fmtDur(s) {
  if (s == null || !isFinite(s) || s < 0) return '-';
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), sec = s % 60;
  return h ? `${h}h ${String(m).padStart(2, '0')}m` : m ? `${m}m ${String(sec).padStart(2, '0')}s` : `${sec}s`;
}
const fmtInt = v => v == null || !isFinite(v) ? '-' : Math.round(v).toLocaleString('en-US');
function fmtCompact(v) {
  if (v == null || !isFinite(v)) return '-';
  const a = Math.abs(v);
  return a >= 1e9 ? (v / 1e9).toFixed(2) + 'B' : a >= 1e6 ? (v / 1e6).toFixed(2) + 'M' : a >= 1e4 ? (v / 1e3).toFixed(1) + 'k' : fmtInt(v);
}
function fmtAgo(s) { return s < 60 ? `${Math.round(s)}s ago` : s < 3600 ? `${Math.round(s / 60)}m ago` : `${(s / 3600).toFixed(1)}h ago`; }
function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }

function ema(points, a) {
  if (!a) return points.slice();
  let s = null, out = [], n = 0;
  for (const [x, y] of points) {           // debiased EMA (same as TensorBoard)
    s = s == null ? y * (1 - a) : s * a + y * (1 - a); n++;
    out.push([x, s / (1 - Math.pow(a, n))]);
  }
  return out;
}

// ---------- chart ----------
function niceTicks(lo, hi, count = 5) {
  if (lo === hi) { const d = Math.abs(lo) * 0.1 || 1; lo -= d; hi += d; }
  const step0 = (hi - lo) / count, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(+t.toPrecision(12));
  return { lo: Math.min(lo, ticks[0]), hi: Math.max(hi, ticks[ticks.length - 1]), ticks };
}
const SVGNS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

// Long runs log tens of thousands of steps. Draw at most a min and a max per pixel column:
// the line looks identical and every spike survives.
function thin(pts, px) {
  if (pts.length <= px * 2) return pts;
  const x0 = pts[0][0], span = pts[pts.length - 1][0] - x0 || 1, out = [];
  let col = -1, lo = null, hi = null;
  const flush = () => { if (lo) { if (lo === hi) out.push(lo); else if (lo[0] < hi[0]) out.push(lo, hi); else out.push(hi, lo); } };
  for (const p of pts) {
    const c = Math.floor((p[0] - x0) / span * (px - 1));
    if (c !== col) { flush(); col = c; lo = hi = p; }
    else { if (p[1] < lo[1]) lo = p; if (p[1] > hi[1]) hi = p; }
  }
  flush();
  return out;
}

// series: [{name, color, points:[[x,y]], width, opacity, markers}]
function lineChart(container, series, { yFmt = v => fmtNum(v, 4), axisFmt = null, yZero = false } = {}) {
  if (!container.clientWidth) return;   // on a hidden tab; drawn when the tab opens
  const state = container._state || (container._state = { hoverX: null });
  container.querySelectorAll('svg, .empty, .tip').forEach(n => n.remove());
  const all = series.flatMap(s => s.points).filter(p => isFinite(p[1]));
  if (!all.length) {
    const d = document.createElement('div'); d.className = 'empty'; d.textContent = 'No data yet';
    container.appendChild(d); return;
  }
  const W = container.clientWidth, H = container.clientHeight, m = { l: 56, r: 12, t: 8, b: 24 };
  let xLo = Infinity, xHi = -Infinity, yLo = Infinity, yHi = -Infinity;
  for (const p of all) {
    if (p[0] < xLo) xLo = p[0]; if (p[0] > xHi) xHi = p[0];
    if (p[1] < yLo) yLo = p[1]; if (p[1] > yHi) yHi = p[1];
  }
  if (xLo === xHi) xHi = xLo + 1;
  if (yZero) yLo = Math.min(0, yLo);
  const pad = (yHi - yLo) * 0.06; if (!yZero) yLo -= pad; yHi += pad;
  const yt = niceTicks(yLo, yHi, 4), xt = niceTicks(xLo, xHi, 6);
  const X = v => m.l + (v - xLo) / (xHi - xLo) * (W - m.l - m.r);
  const Y = v => m.t + (1 - (v - yt.lo) / (yt.hi - yt.lo)) * (H - m.t - m.b);

  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, container);
  const ax = el('g', { class: 'axis' }, svg);
  const tickStep = yt.ticks.length > 1 ? yt.ticks[1] - yt.ticks[0] : 1;
  const aFmt = axisFmt || (v => v.toFixed(Math.max(0, Math.min(6, -Math.floor(Math.log10(tickStep) + 1e-9)))));
  for (const t of yt.ticks) {
    el('line', { class: 'gridline', x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, ax);
    const tx = el('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end' }, ax); tx.textContent = aFmt(t);
  }
  for (const t of xt.ticks) {
    if (t < xLo || t > xHi || t % 1) continue;
    const tx = el('text', { x: X(t), y: H - 6, 'text-anchor': 'middle' }, ax); tx.textContent = t;
  }
  for (const s of series) {
    const pts = s.points.filter(p => isFinite(p[1]));
    if (!pts.length) continue;
    if (pts.length > 1 || !s.markers) {
      el('path', { d: thin(pts, W - m.l - m.r).map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join(''),
        fill: 'none', stroke: s.color, 'stroke-width': s.width || 2, 'stroke-opacity': s.opacity ?? 1,
        'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
    }
    if (s.markers) for (const p of pts)
      el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: cssVar('--surface-1'), 'stroke-width': 2 }, svg);
  }

  // hover: crosshair snaps to nearest logged step, tooltip lists every series there
  const hair = el('line', { class: 'crosshair', y1: m.t, y2: H - m.b, visibility: 'hidden' }, svg);
  const dots = series.map(s => el('circle', { r: 4, fill: s.color, stroke: cssVar('--surface-1'), 'stroke-width': 2, visibility: 'hidden' }, svg));
  const tip = document.createElement('div'); tip.className = 'tip'; container.appendChild(tip);
  const hit = el('rect', { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: 'transparent' }, svg);
  const nearest = (pts, x) => {
    let best = null, bd = Infinity;
    for (const p of pts) { const d = Math.abs(p[0] - x); if (d < bd && isFinite(p[1])) { bd = d; best = p; } }
    return best;
  };
  function show(xVal) {
    const ref = nearest(all, xVal); if (!ref) return;
    const sx = ref[0], px = X(sx);
    hair.setAttribute('x1', px); hair.setAttribute('x2', px); hair.setAttribute('visibility', 'visible');
    tip.replaceChildren();
    const t = document.createElement('div'); t.className = 't'; t.textContent = `step ${sx}`; tip.appendChild(t);
    series.forEach((s, i) => {
      const p = nearest(s.points, sx);
      const tol = s.markers ? 0 : Infinity;
      if (!p || Math.abs(p[0] - sx) > tol) { dots[i].setAttribute('visibility', 'hidden'); return; }
      dots[i].setAttribute('cx', X(p[0])); dots[i].setAttribute('cy', Y(p[1])); dots[i].setAttribute('visibility', 'visible');
      const r = document.createElement('div'); r.className = 'row';
      const key = document.createElement('i'); key.style.borderColor = s.color; key.style.opacity = s.opacity ?? 1;
      const b = document.createElement('b'); b.textContent = yFmt(p[1], true);
      const n = document.createElement('span'); n.textContent = s.name;
      r.append(key, b, n); tip.appendChild(r);
    });
    tip.style.display = 'block';
    const tw = tip.offsetWidth;
    tip.style.left = (px + 12 + tw > W ? px - 12 - tw : px + 12) + 'px';
    tip.style.top = '8px';
  }
  function hide() { hair.setAttribute('visibility', 'hidden'); dots.forEach(d => d.setAttribute('visibility', 'hidden')); tip.style.display = 'none'; }
  const toX = e => { const r = svg.getBoundingClientRect(); return xLo + ((e.clientX - r.left) * W / r.width - m.l) / (W - m.l - m.r) * (xHi - xLo); };
  hit.addEventListener('pointermove', e => { state.hoverX = toX(e); show(state.hoverX); });
  hit.addEventListener('pointerleave', () => { state.hoverX = null; hide(); });
  if (state.hoverX != null) show(state.hoverX);   // keep the readout across live refreshes
}

function legend(container, items) {
  container.replaceChildren(...items.map(it => {
    const s = document.createElement('span'); const i = document.createElement('i');
    i.style.borderColor = it.color; i.style.opacity = it.opacity ?? 1;
    if (it.marker) { i.style.width = '8px'; i.style.height = '8px'; i.style.border = 'none'; i.style.borderRadius = '50%'; i.style.background = it.color; }
    s.append(i, document.createTextNode(it.name)); return s;
  }));
}

// ---------- rendering ----------
const STATES = {
  loading:  { icon: '◌', label: 'Loading model', color: '--text-secondary' },
  training: { icon: '●', label: 'Training', color: '--series-1' },
  running:  { icon: '●', label: 'Running', color: '--series-1' },
  saving:   { icon: '◍', label: 'Saving', color: '--series-1' },
  finished: { icon: '✓', label: 'Finished', color: '--good' },
  stopped:  { icon: '■', label: 'Stopped', color: '--text-secondary' },
  failed:   { icon: '✕', label: 'Failed', color: '--critical' },
  died:     { icon: '✕', label: 'Process died', color: '--critical' },
};

const KIND_LABEL = { train: 'training', merge: 'merge', quantize: 'quantize', abliterate: 'abliterate' };
const kindOf = () => (status && status.kind) || 'train';

// Show only the parts of the page that apply to this kind of job.
function applyKind() {
  const kind = kindOf();
  document.querySelectorAll('[data-kind]').forEach(n => n.hidden = !n.dataset.kind.split(' ').includes(kind));
  $('tabbtn-data').hidden = kind !== 'train';
  $('tEtaK').textContent = kind === 'train' || kind === 'abliterate' ? 'Time remaining' : 'Elapsed';
  $('smooth').closest('label').hidden = activeTab !== 'overview' || kind !== 'train';
  if (kind !== 'train' && activeTab === 'data') showTab('overview');
}

function setStatusTile(st, sub) {
  const icon = document.createElement('span'); icon.className = 'icon'; icon.textContent = st.icon; icon.style.color = cssVar(st.color);
  $('tStatus').replaceChildren(icon, document.createTextNode(st.label));
  $('tStatusSub').textContent = sub;
}

// merge / quantize / abliterate jobs: phase + progress instead of loss curves
function renderJob() {
  const kind = kindOf(), now = Date.now() / 1000 - serverSkew;
  const st = STATES[status.state] || { icon: '?', label: status.state, color: '--text-secondary' };
  const ended = ['stopped', 'failed', 'died', 'finished'].includes(status.state);
  setStatusTile(st, status.state === 'running' ? `last heartbeat ${fmtAgo(status.heartbeat_age)}`
    : status.state === 'finished' ? '' : 'run the same command again' + (kind === 'abliterate' ? ' to continue' : ' with --overwrite'));
  const p = status.progress;
  $('tStep').textContent = p == null ? '-' : `${Math.round(p * 100)}%`;
  $('tBar').style.width = p == null ? '0%' : `${Math.min(100, p * 100)}%`;
  $('tStepSub').textContent = status.state === 'finished' ? 'done' : status.phase || '';
  const elapsed = fmtDur((status.finished || (ended ? status.updated : now)) - status.started);
  const rows = metrics.filter(r => r.refusals != null);
  let eta = null;
  if (kind === 'abliterate' && status.state === 'running' && rows.length >= 2 && status.max_steps) {
    const a = rows[Math.max(0, rows.length - 11)], b = rows[rows.length - 1];
    if (b.step > a.step) eta = (status.max_steps - b.step) * (b.time - a.time) / (b.step - a.step);
  }
  if (kind === 'abliterate') {
    $('tEta').textContent = status.state === 'finished' ? 'Done' : eta != null ? fmtDur(eta) : '-';
    $('tEtaSub').textContent = `elapsed ${elapsed}` + (eta != null ? ' · plus about 15 min to export' : '');
  } else { $('tEta').textContent = elapsed; $('tEtaSub').textContent = ''; }

  const err = status.state === 'failed' && status.error;
  $('errorBox').hidden = !(err || status.state === 'died');
  $('errorText').textContent = err || 'The process exited without reporting (often the Linux OOM killer or a hard kill). Check the Log tab.';

  const a = status.args || {};
  if (kind === 'abliterate') {
    const c1 = cssVar('--series-1'), total = status.refusal_prompts || 100;
    lineChart($('cRef'), [{ name: 'refusals', color: c1, points: rows.map(r => [r.step, r.refusals]) }],
      { yZero: true, yFmt: v => `${fmtNum(v, 0)} of ${total}` });
    lineChart($('cKl'), [{ name: 'KL divergence', color: c1, points: rows.filter(r => r.kl_divergence != null).map(r => [r.step, r.kl_divergence]) }],
      { yZero: true });
    $('refSub').textContent = `out of ${total} harmful test prompts` +
      (status.baseline_refusals != null ? ` · the original model refuses ${fmtNum(status.baseline_refusals, 0)}` : '') + ' · lower is better';
    renderTrials();
  } else {
    $('jobTitle').textContent = kind === 'merge' ? 'Merging a LoRA adapter into the full model' : 'Quantizing a model';
    const src = a.run ? `runs/${a.run}/lora` : a.adapter || a.model || '';
    const what = kind === 'merge' ? `${src} + ${a.base || 'its base model'}` : `${src} → ${a.bnb4 ? '4-bit (bitsandbytes)' : 'GGUF ' + String(a.gguf || '').toUpperCase()}`;
    $('jobSub').textContent = `${what} · result in models/${status.name}/` + (status.state === 'running' ? ` · now: ${status.phase}` : '');
  }
  renderConfig();
  if (activeTab === 'log' && $('tableDetails').open) renderTable();
  lastRender = Date.now();
}

let trials = null;
function renderTrials() {
  const tbl = $('trials'); tbl.replaceChildren();
  if (!trials || !trials.pareto) { $('trialSub').textContent = 'Listed when the search finishes.'; return; }
  $('trialSub').textContent = `${trials.completed} trials run. These are the ones no other trial beats on both scores. ` +
    `Export a different one with: ./run.sh ${status.name} abliterate --model ${(status.args || {}).model} --trial N --overwrite`;
  const hr = tbl.insertRow();
  const prompt = trials.pareto.some(t => (t.shown || {})['Answers promptly']);   // Inkling 2's third score
  const what = trials.pareto.some(t => t.what);
  for (const h of ['Trial', 'Refusals', 'KL divergence'].concat(prompt ? ['Answers promptly'] : [], what ? ['Edit'] : [], [''])) { const th = document.createElement('th'); th.textContent = h; hr.appendChild(th); }
  for (const t of trials.pareto) {
    const tr = tbl.insertRow();
    tr.insertCell().textContent = t.trial;
    tr.insertCell().textContent = (t.shown || {})['Refusals'] || '';
    tr.insertCell().textContent = fmtNum(t.scores['KL divergence'], 4);
    if (prompt) tr.insertCell().textContent = (t.shown || {})['Answers promptly'] || '';
    if (what) tr.insertCell().textContent = t.what || '';
    const c = tr.insertCell();
    if (t.trial === trials.chosen) c.appendChild(flag('✓', '--good', status.state === 'finished' ? 'exported' : 'chosen'));
  }
}

async function refreshModels() {
  const list = await getJSON('/api/models');
  const gb = b => b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(1)} GB` : `${Math.round(b / 1024 ** 2)} MB`;
  const TYPE = { '16-bit': '16-bit, full precision', '4-bit': '4-bit (bitsandbytes)', GGUF: 'GGUF', incomplete: 'incomplete' };
  const use = m => m.type === '16-bit' ? `quantize or abliterate: --model models/${m.name}`
    : m.type === '4-bit' ? `./run.sh <run> --model models/${m.name} --data …  ·  ./graft chat --model models/${m.name}`
    : m.type === 'GGUF' ? m.files.join(', ') : m.state === 'running' ? 'being written' : 'job did not finish';
  $('modelsSub').textContent = list.length ? 'Made by merge, quantize and abliterate jobs. 16-bit models are the source for everything else.'
    : 'Nothing here yet. Merge, quantize and abliterate jobs put their results here.';
  const tbl = $('models'); tbl.replaceChildren();
  if (!list.length) return;
  const hr = tbl.insertRow();
  for (const h of ['Name', 'Type', 'Size', 'Made by', 'From', 'Use it']) { const th = document.createElement('th'); th.textContent = h; hr.appendChild(th); }
  for (const m of list) {
    const tr = tbl.insertRow();
    tr.insertCell().textContent = m.name;
    tr.insertCell().textContent = TYPE[m.type] || m.type;
    tr.insertCell().textContent = gb(m.bytes);
    tr.insertCell().textContent = m.made_by || '';
    tr.insertCell().textContent = m.source || '';
    const u = tr.insertCell(); u.className = 'use'; u.textContent = use(m);
  }
}

function render() {
  if (!status) return;
  applyKind();
  if (kindOf() !== 'train') return renderJob();
  const now = Date.now() / 1000 - serverSkew;
  const train = metrics.filter(r => r.loss != null && r.train_loss == null);
  const evals = metrics.filter(r => r.eval_loss != null);
  const smoothA = +$('smooth').value;
  const lossPts = train.map(r => [r.step, r.loss]);
  const smooth = ema(lossPts, smoothA);

  // status tile
  let st = STATES[status.state] || { icon: '?', label: status.state, color: '--text-secondary' };
  const stalled = status.state === 'training' && status.heartbeat_age > 900;
  if (stalled) st = { icon: '⚠', label: 'No progress', color: '--warning' };
  const resumable = ['stopped', 'failed', 'died'].includes(status.state);
  setStatusTile(st, stalled ? `no step for ${fmtDur(status.heartbeat_age)}`
    : resumable ? `continue: ./run.sh ${status.name} --resume`
    : `last heartbeat ${fmtAgo(status.heartbeat_age)}`);

  // progress
  const max = status.max_steps, step = status.step || 0;
  $('tStep').textContent = max ? `${step} / ${max}` : `${step}`;
  $('tBar').style.width = max ? `${Math.min(100, step / max * 100)}%` : '0%';
  $('tStepSub').textContent = (max ? `${(step / max * 100).toFixed(1)}%` : '') + (status.epoch ? ` · epoch ${(+status.epoch).toFixed(2)}` : '');

  // speed + ETA from recent logged steps (skips the slow first compile step)
  const recent = train.filter(r => r.step > 1).slice(-21);
  let spStep = null;
  if (recent.length >= 2) {
    const a = recent[0], b = recent[recent.length - 1];
    if (b.step > a.step) spStep = (b.time - a.time) / (b.step - a.step);
  }
  const started = status.train_started || status.started;
  const endT = status.finished || (resumable ? status.updated : now);
  if (status.state === 'finished') { $('tEta').textContent = 'Done'; }
  else if (status.state === 'training' && spStep && max) { $('tEta').textContent = fmtDur((max - step) * spStep); }
  else { $('tEta').textContent = '-'; }
  $('tEtaSub').textContent = started ? `elapsed ${fmtDur(endT - started)}` : '';
  const tokRows = recent.filter(r => r.tokens_seen != null);
  let tps = null;
  if (tokRows.length >= 2) {
    const a0 = tokRows[0], b0 = tokRows[tokRows.length - 1];
    if (b0.time > a0.time) tps = (b0.tokens_seen - a0.tokens_seen) / (b0.time - a0.time);
  }
  const lastTok = [...train].reverse().find(r => r.tokens_seen != null);
  $('tSpeed').textContent = tps ? `${fmtInt(tps)} tok/s` : spStep ? `${spStep.toFixed(1)} s/step` : '-';
  $('tSpeedSub').textContent = [spStep && tps ? `${spStep.toFixed(1)} s/step` : '',
    lastTok ? `${fmtCompact(lastTok.tokens_seen)} tokens seen` : ''].filter(Boolean).join(' · ');
  renderConfig();

  // loss tile
  const last = smooth[smooth.length - 1], first = smooth[0];
  $('tLoss').textContent = last ? fmtNum(last[1]) : '-';
  $('tLossSub').textContent = last && first && smooth.length > 1 ? `started at ${fmtNum(first[1])}` +
    (evals.length ? ` · eval ${fmtNum(evals[evals.length - 1].eval_loss)}` : '') : '';

  // error box
  const err = ['failed'].includes(status.state) && status.error;
  $('errorBox').hidden = !(err || status.state === 'died');
  $('errorText').textContent = err || 'The training process exited without reporting (often the Linux OOM killer or a hard kill). Check the Log tab.';

  // charts
  const c1 = cssVar('--series-1'), c2 = cssVar('--series-2');
  const lossSeries = [
    { name: 'loss (raw)', color: c1, opacity: smoothA ? 0.3 : 1, width: smoothA ? 1.5 : 2, points: lossPts },
  ];
  if (smoothA) lossSeries.push({ name: `loss (smoothed ${smoothA})`, color: c1, points: smooth });
  if (evals.length) lossSeries.push({ name: 'eval loss', color: c2, markers: true, points: evals.map(r => [r.step, r.eval_loss]) });
  $('lossSub').replaceChildren(overfitNote(evals, smooth));
  legend($('lossLegend'), lossSeries.length > 1 ? lossSeries.map(s => ({ name: s.name, color: s.color, opacity: s.opacity, marker: s.markers })) : []);
  lineChart($('cLoss'), lossSeries);
  lineChart($('cLr'), [{ name: 'learning rate', color: c1, points: train.filter(r => r.learning_rate != null).map(r => [r.step, r.learning_rate]) }],
    { yFmt: fmtSci, axisFmt: fmtSci, yZero: true });
  lineChart($('cGrad'), [{ name: 'grad norm', color: c1, points: train.filter(r => r.grad_norm != null).map(r => [r.step, r.grad_norm]) }],
    { yZero: true });
  const memPts = train.filter(r => r.gpu_mem_gb != null).map(r => [r.step, r.gpu_mem_gb]);
  lineChart($('cMem'), [{ name: 'reserved', color: c1, points: memPts }], { yFmt: v => fmtNum(v, 2) + ' GB', yZero: true });
  $('memSub').textContent = status.peak_vram_gb ? `peak ${fmtNum(status.peak_vram_gb, 2)} GB` :
    memPts.length ? `max so far ${fmtNum(Math.max(...memPts.map(p => p[1])), 2)} GB` : '';

  renderDataset();
  if (activeTab === 'log' && $('tableDetails').open) renderTable();
  lastRender = Date.now();
}

function flag(icon, colorVar, text) {
  const s = document.createElement('span'); s.className = 'flag';
  const i = document.createElement('span'); i.className = 'icon'; i.textContent = icon; i.style.color = cssVar(colorVar);
  s.append(i, document.createTextNode(text)); return s;
}

// Overfitting signal: eval loss rising on consecutive evaluations while training loss keeps falling.
function overfitNote(evals, smooth) {
  if (!evals.length) return document.createTextNode('Pass --eval-data to track eval loss and overfitting.');
  let best = evals[0];
  for (const e of evals) if (e.eval_loss < best.eval_loss) best = e;
  let rising = 0;
  for (let i = evals.length - 1; i > 0 && evals[i].eval_loss > evals[i - 1].eval_loss; i--) rising++;
  const trainFalling = smooth.length > 2 && smooth[smooth.length - 1][1] < (smooth.find(p => p[0] >= best.step) || smooth[0])[1];
  const bestTxt = `best eval ${fmtNum(best.eval_loss)} at step ${best.step}`;
  if (rising >= 2 && trainFalling)
    return flag('⚠', '--warning', `Possible overfitting: eval loss rose on the last ${rising} evaluations while training loss kept falling · ${bestTxt}`);
  return flag('✓', '--good', `No overfitting signal · ${bestTxt}`);
}

const CONFIG_KEYS = [
  ['data', 'Train data'], ['eval_data', 'Eval data'], ['model', 'Model'], ['max_seq_length', 'Context limit'],
  ['epochs', 'Epochs'], ['max_steps', 'Max steps'], ['lr', 'Learning rate'], ['batch_size', 'Batch size'],
  ['grad_accum', 'Grad accumulation'], ['lora_r', 'LoRA rank'], ['lora_alpha', 'LoRA alpha'],
  ['warmup_steps', 'Warmup steps'], ['save_steps', 'Save every'], ['eval_steps', 'Eval every'],
  ['all_tokens', 'Train on prompts too'],
];
function renderConfig() {
  const a = status.args || {}, dl = $('config'), rows = [];
  if (kindOf() !== 'train') {   // other jobs have few arguments: list the ones that were set
    rows.push(['Job', KIND_LABEL[kindOf()] || kindOf()]);
    for (const k in a) if (a[k] != null && a[k] !== false) rows.push([k.replace(/_/g, ' '), a[k] === true ? 'yes' : String(a[k])]);
    if (status.chosen_trial != null) rows.push(['exported trial', `${status.chosen_trial} · refusals ${(status.chosen_shown || {})['Refusals']} · KL ${(status.chosen_shown || {})['KL divergence']}`]);
  }
  for (const [k, label] of kindOf() === 'train' ? CONFIG_KEYS : []) {
    let v = a[k];
    if (k === 'eval_steps' && a.eval_data) v = v || a.save_steps;
    if (v == null || (k === 'max_steps' && v <= 0)) continue;
    if (k === 'lr') v = fmtSci(v);
    if (typeof v === 'boolean') v = v ? 'yes' : 'no';
    rows.push([label, String(v)]);
  }
  const at = rows.findIndex(r => r[0] === 'Grad accumulation');
  if (a.batch_size && at >= 0) rows.splice(at + 1, 0, ['Effective batch', `${a.batch_size * a.grad_accum} examples/step`]);
  if (status.resumed_from) rows.push(['Resumed from', `step ${status.resumed_from}`]);
  dl.replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = v; return [dt, dd];
  }));
}

function dstat(k, v, s, flagEl) {
  const d = document.createElement('div'); d.className = 'dstat';
  const kk = document.createElement('div'); kk.className = 'k'; kk.textContent = k;
  const vv = document.createElement('div'); vv.className = 'v'; vv.textContent = v;
  const ss = document.createElement('div'); ss.className = 's';
  if (flagEl) ss.appendChild(flagEl); else ss.textContent = s || '';
  d.append(kk, vv, ss); return d;
}

function renderDataset() {
  const ds = dataset && dataset.train;
  if (!ds) return;
  const ev = dataset.eval;
  $('dataPath').textContent = (status && status.args && status.args.data) || '';
  $('dataNote').textContent = ev ? `Eval set: ${(status && status.args && status.args.eval_data) || ''} · ${fmtCompact(ev.total_tokens)} tokens · ${fmtInt(ev.truncated)} over the limit` : 'No eval set.';
  const items = [];
  const dropped = ds.dropped_no_trainable_tokens || 0;
  items.push(dstat('Examples', fmtInt(ds.examples), null,
    dropped ? flag('⚠', '--warning', `${fmtInt(dropped)} dropped: nothing left to train on`) : flag('✓', '--good', 'none dropped')));
  items.push(dstat('Total tokens', fmtCompact(ds.total_tokens), `mean ${fmtInt(ds.mean_tokens)} · max ${fmtInt(ds.max_tokens)}`));
  if (ds.trainable_tokens != null) {
    const base = ds.tokens_after_truncation || ds.total_tokens;
    items.push(dstat('Trained tokens', fmtCompact(ds.trainable_tokens),
      `${(100 * ds.trainable_tokens / base).toFixed(1)}% of tokens · rest is prompt (masked)`));
  }
  items.push(dstat('Over the context limit', `${fmtInt(ds.truncated)}`, null,
    ds.truncated ? flag('⚠', '--warning', `${ds.truncated_pct.toFixed(1)}% get cut · ${fmtCompact(ds.tokens_cut)} tokens lost`)
                 : flag('✓', '--good', `all fit in ${fmtInt(ds.max_seq_length)}`)));
  items.push(dstat('With reasoning', `${ds.reasoning_pct.toFixed(1)}%`,
    `${fmtInt(ds.reasoning_examples)} have a non-empty <think> · keep ≥75% to preserve reasoning`));
  if (ds.format === 'messages')
    items.push(dstat('Conversations', `${ds.mean_turns.toFixed(1)} turns`,
      `${fmtInt(ds.multi_turn)} multi-turn · ${fmtInt(ds.with_system_prompt)} with own system prompt`));
  items.push(dstat('Duplicates', fmtInt(ds.duplicates), null,
    ds.duplicates ? flag('⚠', '--warning', `${(100 * ds.duplicates / ds.examples).toFixed(1)}% exact repeats`) : flag('✓', '--good', 'no exact repeats')));
  const noReply = ds.not_ending_with_assistant || 0, leaked = (ev && ev.also_in_train) || 0;
  if (noReply) items.push(dstat('No reply to learn', fmtInt(noReply), null,
    flag('⚠', '--warning', 'last message is not from the assistant')));
  if (ev) items.push(dstat('Eval set', fmtInt(ev.examples), null,
    leaked ? flag('⚠', '--warning', `${fmtInt(leaked)} also in the training data, so eval loss will look too good`)
           : flag('✓', '--good', 'none appear in the training data')));
  $('dstats').replaceChildren(...items);
  const issues = [dropped, ds.truncated, ds.duplicates, noReply, leaked].filter(Boolean).length;
  $('dataBadge').hidden = !issues;
  $('dataBadge').textContent = `⚠ ${issues}`;
  $('dataBadge').setAttribute('aria-label', `${issues} data warning${issues > 1 ? 's' : ''}`);
  $('histSub').textContent = `median ${fmtInt(ds.p50)} · p90 ${fmtInt(ds.p90)} · p95 ${fmtInt(ds.p95)} · p99 ${fmtInt(ds.p99)} · dashed line = context limit (${fmtInt(ds.max_seq_length)})`;
  histogram($('cHist'), ds.histogram, ds.max_seq_length);
  const box = $('samples');
  if (!box.childElementCount) box.replaceChildren(...(ds.samples || []).map(t => {
    const p = document.createElement('pre'); p.textContent = t; return p;
  }));
}

function histogram(container, bins, limit) {
  if (!container.clientWidth) return;
  container.querySelectorAll('svg, .empty, .tip').forEach(n => n.remove());
  if (!bins || !bins.length) return;
  const W = container.clientWidth, H = container.clientHeight, m = { l: 56, r: 12, t: 18, b: 24 };
  const xHi = Math.max(bins[bins.length - 1].end, limit * 1.02), yHi = Math.max(...bins.map(b => b.count));
  const xt = niceTicks(0, xHi, 6), yt = niceTicks(0, yHi, 4);
  const X = v => m.l + v / xt.hi * (W - m.l - m.r), Y = v => m.t + (1 - v / yt.hi) * (H - m.t - m.b);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, container);
  const ax = el('g', { class: 'axis' }, svg);
  for (const t of yt.ticks) {
    if (t % 1) continue;
    el('line', { class: 'gridline', x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, ax);
    el('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end' }, ax).textContent = fmtInt(t);
  }
  for (const t of xt.ticks) el('text', { x: X(t), y: H - 6, 'text-anchor': 'middle' }, ax).textContent = fmtCompact(t);
  el('rect', { class: 'hist-cut', x: X(limit), y: m.t, width: Math.max(0, W - m.r - X(limit)), height: H - m.t - m.b }, svg);
  const c1 = cssVar('--series-1'), base = Y(0);
  const tip = document.createElement('div'); tip.className = 'tip'; container.appendChild(tip);
  for (const b of bins) {
    if (!b.count) continue;
    const x0 = X(b.start) + 1, x1 = X(b.end) - 1, w = Math.max(1, x1 - x0), y = Y(b.count), r = Math.min(4, w / 2, base - y);
    el('path', { d: `M${x0} ${base}V${y + r}Q${x0} ${y} ${x0 + r} ${y}H${x0 + w - r}Q${x0 + w} ${y} ${x0 + w} ${y + r}V${base}Z`,
      fill: c1, 'fill-opacity': b.start >= limit ? 0.45 : 1 }, svg);
    const hit = el('rect', { x: X(b.start), y: m.t, width: Math.max(4, X(b.end) - X(b.start)), height: H - m.t - m.b, fill: 'transparent' }, svg);
    hit.addEventListener('pointerenter', () => {
      tip.replaceChildren();
      const t = document.createElement('div'); t.className = 't'; t.textContent = `${fmtInt(b.start)}–${fmtInt(b.end)} tokens`;
      const r0 = document.createElement('div'); r0.className = 'row';
      const v = document.createElement('b'); v.textContent = fmtInt(b.count);
      const n = document.createElement('span'); n.textContent = b.start >= limit ? 'examples (cut off)' : 'examples';
      r0.append(v, n); tip.append(t, r0); tip.style.display = 'block';
      const px = X(b.end), tw = tip.offsetWidth;
      tip.style.left = (px + 8 + tw > W ? X(b.start) - 8 - tw : px + 8) + 'px'; tip.style.top = '8px';
    });
    hit.addEventListener('pointerleave', () => tip.style.display = 'none');
  }
  el('line', { class: 'hist-limit', x1: X(limit), x2: X(limit), y1: m.t - 4, y2: base }, svg);
  const lbl = el('text', { class: 'hist-label', x: X(limit) + 6, y: m.t + 2 }, svg);
  lbl.textContent = `limit ${fmtInt(limit)} → cut off`;
  if (X(limit) + 120 > W) { lbl.setAttribute('x', X(limit) - 6); lbl.setAttribute('text-anchor', 'end'); lbl.textContent = `limit ${fmtInt(limit)}`; }
}

function renderSystem(s) {
  const gb = b => (b / 1024 ** 3).toFixed(b >= 100 * 1024 ** 3 ? 0 : 1);
  $('tDisk').textContent = `${gb(s.disk_free)} GB`;
  $('tDiskSub').textContent = `of ${gb(s.disk_total)} GB` + (s.run_bytes ? ` · this run ${gb(s.run_bytes)} GB` : '') +
    (s.ram_total ? ` · RAM ${gb(s.ram_total - s.ram_available)}/${gb(s.ram_total)} GB` : '');
  const tbl = $('ckpts'); tbl.replaceChildren();
  $('ckptSub').textContent = !s.checkpoints.length ? 'Nothing saved yet.'
    : kindOf() === 'train' ? `in runs/${current}/ · the trainer keeps the latest 3 checkpoints` : 'the model this job produced';
  if (!s.checkpoints.length) return;
  const hr = tbl.insertRow();
  for (const h of ['Name', 'Size', 'Saved']) { const th = document.createElement('th'); th.textContent = h; hr.appendChild(th); }
  for (const c of s.checkpoints) {
    const tr = tbl.insertRow();
    tr.insertCell().textContent = c.name;
    tr.insertCell().textContent = c.bytes >= 1024 ** 3 ? `${gb(c.bytes)} GB` : `${Math.round(c.bytes / 1024 ** 2)} MB`;
    tr.insertCell().textContent = new Date(c.mtime * 1000).toLocaleString();
  }
}

function renderTable() {
  const cols = kindOf() === 'abliterate' ? ['step', 'refusals', 'kl_divergence']
    : ['step', 'epoch', 'loss', 'eval_loss', 'learning_rate', 'grad_norm', 'gpu_mem_gb'];
  const rows = metrics.slice(-200).reverse();
  const tbl = $('table'); tbl.replaceChildren();
  const hr = tbl.insertRow(); cols.forEach(c => { const th = document.createElement('th'); th.textContent = c; hr.appendChild(th); });
  for (const r of rows) {
    const tr = tbl.insertRow();
    cols.forEach(c => {
      const v = r[c];
      tr.insertCell().textContent = v == null ? '' : c === 'learning_rate' ? fmtSci(v) : c === 'step' ? v : fmtNum(v, c === 'epoch' ? 2 : 4);
    });
  }
}

function renderGpu(gpus) {
  if (!gpus.length) { $('tGpu').textContent = '-'; $('tGpuSub').textContent = 'nvidia-smi unavailable'; return; }
  const g = gpus[0];
  $('tGpu').textContent = `${Math.round(g.util)}%`;
  $('tGpuSub').textContent = `${(g.mem_used / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(0)} GB · ${Math.round(g.temp)}°C · ${Math.round(g.power)} W`;
}

// ---------- data ----------
async function getJSON(u) { const r = await fetch(u); if (!r.ok) throw new Error(r.status); return r.json(); }

async function refreshRuns() {
  const runs = await getJSON('/api/runs');
  const sel = $('run'), want = current || decodeURIComponent(location.hash.slice(1)) || (runs[0] && runs[0].name);
  sel.replaceChildren(...runs.map(r => {
    const o = document.createElement('option'); o.value = r.name;
    o.textContent = `${r.name} · ${r.kind && r.kind !== 'train' ? r.kind + ' · ' : ''}${(STATES[r.state] || { label: r.state }).label}`; return o;
  }));
  if (!runs.length) { const o = document.createElement('option'); o.textContent = 'no runs yet'; sel.appendChild(o); return; }
  if (runs.some(r => r.name === want)) sel.value = want;
  if (sel.value !== current) selectRun(sel.value);
}

function selectRun(name) {
  current = name; metrics = []; metricsOffset = 0; status = null; dataset = null; trials = null;
  location.hash = encodeURIComponent(name);
  $('samples').replaceChildren(); $('dstats').replaceChildren(); $('histSub').textContent = '';
  $('dataBadge').hidden = true; $('log').textContent = '';
  $('dataNote').textContent = 'Stats appear once the dataset is tokenized (just before step 1).';
  $('cHist').querySelectorAll('svg, .tip').forEach(n => n.remove());
  $('logPath').textContent = `logs/${name}.log`;
  document.querySelectorAll('.plot').forEach(p => p._state = null);
}

async function refreshRun() {
  if (!current) return;
  const name = current;
  const d = await getJSON(`/api/run?name=${encodeURIComponent(name)}&offset=${metricsOffset}`);
  if (name !== current) return;
  if (status && d.status.started !== status.started) {
    // same name, new process (restart or resume): drop what we hold and load it fresh
    selectRun(name);
    return refreshRun();
  }
  serverSkew = Date.now() / 1000 - d.now;
  status = d.status; metrics = d.reset ? d.metrics : metrics.concat(d.metrics); metricsOffset = d.offset;
  if (!dataset && kindOf() === 'train') {
    const r = await fetch(`/api/dataset?name=${encodeURIComponent(name)}`);
    if (r.ok && name === current) dataset = (await r.json()) || null;
  }
  if (kindOf() === 'abliterate' && !(trials && status.state === 'finished' && trials.chosen != null)) {
    const r = await fetch(`/api/trials?name=${encodeURIComponent(name)}`);
    if (r.ok && name === current) trials = (await r.json()) || null;
  }
  render();
  getJSON(`/api/system?name=${encodeURIComponent(name)}`).then(s => name === current && renderSystem(s));
  if (activeTab !== 'log') return;   // the log is the heaviest request; only fetch it when it is on screen
  const l = await getJSON(`/api/log?name=${encodeURIComponent(name)}`);
  const pre = $('log'), atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
  pre.textContent = l.log || '(no log file - runs started without run.sh do not write one)';
  if (atBottom) pre.scrollTop = pre.scrollHeight;
}

// ---------- answers (samples at checkpoints, before/after score) ----------
let answersFor = null, answersAt = 0;
async function refreshAnswers() {
  if (!current || kindOf() !== 'train') return;
  if (answersFor === current && Date.now() - answersAt < 20000) return;
  const name = current, d = await getJSON(`/api/samples?name=${encodeURIComponent(name)}`);
  if (name !== current) return;
  answersFor = name; answersAt = Date.now();
  const box = $('answers'); box.replaceChildren();
  const cut = t => { t = String(t ?? ''); return t.length > 600 ? t.slice(0, 600) + '…' : t; };
  const sc = d.compare && d.compare.score, pc = v => `${Math.round(v * 100)}%`;
  $('scoreLine').textContent = sc ? `Score on ${sc.n} ${d.compare.held_out ? 'held-back' : 'training'} examples: exact match ${pc(sc.base.exact)} before, ${pc(sc.tuned.exact)} after · word overlap ${pc(sc.base.overlap)} before, ${pc(sc.tuned.overlap)} after` : '';
  const jd = sc && sc.judge, rf = d.refusals, extra = [];
  if (jd && jd.base != null && jd.tuned != null) extra.push(`graded by a model ${jd.base.toFixed(1)} of 5 before, ${jd.tuned.toFixed(1)} after`);
  if (rf && rf.base != null) extra.push(`refuses ${rf.base} of ${rf.prompts} test prompts before training, ${rf.tuned} after`);
  if (extra.length) $('scoreLine').textContent += ($('scoreLine').textContent ? ' · ' : '') + extra.join(' · ');
  const steps = d.samples || [];
  $('answersSub').textContent = steps.length ? `The same questions, answered at each checkpoint${status.samples_held_out ? ' (held-back data the model never trained on)' : ' (from the training data, so later answers may be memory)'}.`
    : (d.compare ? 'The untouched model and the trained adapter, asked the same questions.' : 'Nothing yet. Sample answers appear at the first checkpoint.');
  const block = (q, rows) => {
    const div = document.createElement('div'); div.className = 'qa';
    const h = document.createElement('div'); h.className = 'q'; h.textContent = cut(q); div.appendChild(h);
    const dl = document.createElement('dl');
    for (const [k, v] of rows) { const dt = document.createElement('dt'); dt.textContent = k; const dd = document.createElement('dd'); dd.textContent = cut(v); dl.append(dt, dd); }
    div.appendChild(dl); return div;
  };
  if (steps.length) {
    const n = steps[0].items.length;
    for (let i = 0; i < n; i++) {
      const rows = [['wanted', steps[0].items[i].expected]];
      for (const s of steps) if (s.items[i]) rows.push([`step ${s.step}`, s.items[i].answer]);
      box.appendChild(block(steps[0].items[i].prompt, rows));
    }
  } else if (d.compare) {
    for (const it of d.compare.items) box.appendChild(block(it.prompt, [['wanted', it.expected], ['before', it.base], ['after', it.tuned]]));
  }
}

// ---------- compare runs ----------
const SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100'], SERIES_DARK = ['#3987e5', '#d95926', '#199e70', '#c98500'];
let cmpRuns = [], cmpOn = null;
async function refreshCompare() {
  cmpRuns = await getJSON('/api/compare');
  const names = cmpRuns.map(r => r.name);
  if (!cmpOn) cmpOn = names.slice(0, 4);
  cmpOn = cmpOn.filter(n => names.includes(n));
  const pick = $('cmpPick'); pick.replaceChildren();
  for (const r of cmpRuns) {
    const l = document.createElement('label'), c = document.createElement('input');
    c.type = 'checkbox'; c.checked = cmpOn.includes(r.name); c.disabled = !c.checked && cmpOn.length >= 4;
    c.addEventListener('change', () => { cmpOn = c.checked ? [...cmpOn, r.name] : cmpOn.filter(n => n !== r.name); renderCompare(); refreshCompare(); });
    l.append(c, document.createTextNode(r.name)); pick.appendChild(l);
  }
  if (!cmpRuns.length) pick.textContent = 'No training runs yet.';
  renderCompare();
}
function renderCompare() {
  const dark = matchMedia('(prefers-color-scheme: dark)').matches, colors = dark ? SERIES_DARK : SERIES;
  const color = name => colors[cmpOn.indexOf(name)];   // colour follows the tick order, not the row
  const shown = cmpRuns.filter(r => cmpOn.includes(r.name));
  const legend = $('cmpLegend'); legend.replaceChildren();
  for (const r of shown) { const s = document.createElement('span'), i = document.createElement('i'); i.style.background = color(r.name); s.append(i, document.createTextNode(r.name)); legend.appendChild(s); }
  lineChart($('cmpChart'), shown.map(r => ({ name: r.name, color: color(r.name), points: thin(r.train, $('cmpChart').clientWidth || 600), width: 2 })));
  const tbl = $('cmpTable'); tbl.replaceChildren();
  if (!cmpRuns.length) return;
  const hr = tbl.insertRow();
  for (const h of ['Run', 'State', 'Model', 'Learning rate', 'Rank', 'Batch', 'Steps', 'Loss (last 20)', 'Best eval loss', 'Exact match', 'Word overlap', 'Time']) { const th = document.createElement('th'); th.textContent = h; hr.appendChild(th); }
  const pc = v => v == null ? '-' : `${Math.round(v * 100)}%`;
  for (const r of cmpRuns) {
    const tr = tbl.insertRow(), sc = r.score && r.score.tuned;
    const c = tr.insertCell(); if (cmpOn.includes(r.name)) { const i = document.createElement('i'); i.style.cssText = `display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;background:${color(r.name)}`; c.appendChild(i); } c.appendChild(document.createTextNode(r.name));
    for (const v of [r.state, (r.model || '').split('/').pop(), r.lr, r.rank, r.batch, r.max_steps ? `${r.step}/${r.max_steps}` : r.step,
      fmtNum(r.loss, 4), r.eval_loss == null ? '-' : fmtNum(r.eval_loss, 4) + (r.best_step ? ` at ${r.best_step}` : ''), pc(sc && sc.exact), pc(sc && sc.overlap), fmtDur(r.seconds)]) tr.insertCell().textContent = v ?? '-';
  }
}

// ---------- data files ----------
let pickedFile = null;
async function refreshFiles() {
  const list = await getJSON('/api/data'), tbl = $('files'); tbl.replaceChildren();
  if (!list.length) { tbl.insertRow().insertCell().textContent = 'No data files yet.'; return; }
  const hr = tbl.insertRow();
  for (const h of ['File', 'Size', 'Changed']) { const th = document.createElement('th'); th.textContent = h; hr.appendChild(th); }
  for (const f of list) {
    const tr = tbl.insertRow(); tr.className = 'pickable' + (f.name === pickedFile ? ' on' : ''); tr.tabIndex = 0;
    tr.insertCell().textContent = f.name + (f.trainable ? '' : '  (original, not used for training)');
    tr.insertCell().textContent = f.bytes > 1048576 ? `${(f.bytes / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(f.bytes / 1024))} KB`;
    tr.insertCell().textContent = fmtAgo(Date.now() / 1000 - f.modified);
    const open = () => { pickedFile = f.name; refreshFiles(); showReport(f.name); };
    tr.addEventListener('click', open); tr.addEventListener('keydown', e => { if (e.key === 'Enter') open(); });
  }
}
function renderReport(rep) {
  $('reportTitle').textContent = rep.file || 'Check';
  $('reportSub').textContent = rep.error || `${rep.ok} usable examples out of ${rep.rows} rows` + (rep.converted ? ` · converted to ${rep.converted}` : '');
  const box = $('report'); box.replaceChildren();
  if (rep.error && rep.rows == null) return;
  const line = (n, text) => { if (!n) return; const d = document.createElement('div'); d.textContent = `${n} ${text}`; box.appendChild(d); };
  line(rep.unreadable, 'unreadable lines'); line(rep.not_understood, 'rows whose columns were not recognised'); line(rep.duplicates, 'exact duplicates');
  for (const [why, n] of Object.entries(rep.problems || {})) line(n, `rows: ${why}`);
  for (const ex of rep.examples_of_problems || []) { const d = document.createElement('div'); d.className = 'muted'; d.textContent = 'e.g. ' + ex; box.appendChild(d); }
  if (rep.tokens) {
    const h = document.createElement('div'); h.className = 'sub'; h.style.marginTop = '10px';
    h.textContent = `Length in rough tokens: typical ${rep.tokens.p50}, 95% under ${rep.tokens.p95}, longest ${rep.tokens.max}`; box.appendChild(h);
    const top = Math.max(...rep.histogram.map(b => b.count));
    for (const b of rep.histogram) {
      const row = document.createElement('div'); row.className = 'histrow';
      const lab = document.createElement('span'); lab.className = 'muted'; lab.textContent = b.to > 1e8 ? `${b.from}+` : `${b.from}–${b.to}`;
      const bar = document.createElement('div'); bar.className = 'bar'; const fill = document.createElement('div'); fill.style.width = `${Math.max(2, 100 * b.count / top)}%`; bar.appendChild(fill);
      const n = document.createElement('span'); n.textContent = b.count; row.append(lab, bar, n); box.appendChild(row);
    }
  }
  for (const a of rep.advice || []) { const d = document.createElement('div'); d.className = 'note'; d.textContent = a; box.appendChild(d); }
}
async function showReport(name) {
  $('reportTitle').textContent = `data/${name}`; $('reportSub').textContent = 'Checking…'; $('report').replaceChildren();
  try { renderReport(await getJSON(`/api/datacheck?file=${encodeURIComponent(name)}`)); }
  catch (e) { $('reportSub').textContent = 'Could not check this file.'; }
}
async function upload(file, overwrite) {
  const msg = $('uploadMsg'); msg.textContent = `Uploading ${file.name}…`;
  let r, body;
  try {
    r = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}${overwrite ? '&overwrite=1' : ''}`, { method: 'POST', headers: { 'X-Upload': '1' }, body: file });
    body = await r.json();
  } catch (e) { msg.textContent = 'The upload did not reach the server. Is the tunnel still open?'; return; }
  if (r.status === 409) {
    if (confirm(`data/${body.exists} already exists. Replace it?`)) return upload(file, true);
    msg.textContent = 'Upload cancelled; the existing file was kept.'; return;
  }
  if (!r.ok) { msg.textContent = body.error || 'Upload failed.'; return; }
  msg.textContent = `Saved ${body.saved}` + (body.converted ? ` and converted it to ${body.converted}, which is the file to train on.` : '.');
  pickedFile = (body.converted || body.saved || '').replace('data/', '');
  renderReport(body); refreshFiles();
}
$('file').addEventListener('change', e => { if (e.target.files[0]) upload(e.target.files[0]); e.target.value = ''; });
for (const ev of ['dragover', 'dragenter']) $('drop').addEventListener(ev, e => { e.preventDefault(); $('drop').classList.add('over'); });
for (const ev of ['dragleave', 'drop']) $('drop').addEventListener(ev, e => { e.preventDefault(); $('drop').classList.remove('over'); });
$('drop').addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) upload(f); });

let lastOk = null;
async function tick() {
  document.body.classList.remove('stale');
  try {
    await refreshRuns();
    await Promise.all([refreshRun(), getJSON('/api/gpu').then(renderGpu), activeTab === 'models' ? refreshModels() : null,
      activeTab === 'run' ? refreshAnswers() : null, activeTab === 'compare' ? refreshCompare() : null]);
    lastOk = Date.now();
  } catch (e) {
    document.body.classList.add('stale');   // keep the last frame, dimmed, until the server answers again
  }
}
setInterval(() => {
  $('updated').textContent = lastOk ? `updated ${fmtAgo((Date.now() - lastOk) / 1000)} · refreshes every ${POLL_MS / 1000}s` : 'connecting…';
}, 1000);

// ---------- tabs ----------
const TABS = ['overview', 'data', 'run', 'log', 'models', 'compare', 'files'];
let activeTab = TABS.includes(localStorage.getItem('dashTab')) ? localStorage.getItem('dashTab') : 'overview';
function showTab(name, focus) {
  activeTab = name; localStorage.setItem('dashTab', name);
  for (const t of TABS) {
    const btn = $('tabbtn-' + t), on = t === name;
    btn.setAttribute('aria-selected', on); btn.tabIndex = on ? 0 : -1;
    $('tab-' + t).hidden = !on;
    if (on && focus) btn.focus();
  }
  $('smooth').closest('label').hidden = name !== 'overview' || kindOf() !== 'train';
  render();
  if (name === 'log' || name === 'models' || name === 'run' || name === 'compare') tick();
  if (name === 'files') refreshFiles().catch(() => {});
}
document.querySelector('.tabs').addEventListener('click', e => {
  const b = e.target.closest('[data-tab]'); if (b) showTab(b.dataset.tab);
});
document.querySelector('.tabs').addEventListener('keydown', e => {
  const open = TABS.filter(t => !$('tabbtn-' + t).hidden);   // Data is hidden for non-training jobs
  const i = open.indexOf(activeTab), d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (d) { e.preventDefault(); showTab(open[(i + d + open.length) % open.length], true); }
  if (e.key === 'Home') { e.preventDefault(); showTab(open[0], true); }
  if (e.key === 'End') { e.preventDefault(); showTab(open[open.length - 1], true); }
});
showTab(activeTab);

$('run').addEventListener('change', e => { selectRun(e.target.value); tick(); });
$('smooth').addEventListener('change', render);
$('tableDetails').addEventListener('toggle', () => $('tableDetails').open && renderTable());
window.addEventListener('resize', () => { clearTimeout(window._rz); window._rz = setTimeout(render, 150); });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', render);
tick(); setInterval(tick, POLL_MS);
</script>
</body>
</html>
"""


def keep_alive_marker():
    """Touch logs/.alive every 20 s. After a reboot, resume.py reads its time as 'when the server was
    last up' to tell jobs the shutdown interrupted from jobs that had already crashed."""
    import threading

    def loop():
        while True:
            try:
                LOGS.mkdir(exist_ok=True)
                (LOGS / ".alive").touch()
            except OSError:
                pass
            time.sleep(20)
    threading.Thread(target=loop, daemon=True).start()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    a = p.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"dashboard on http://{a.host}:{a.port}  (runs dir: {RUNS})")
    keep_alive_marker()
    srv.serve_forever()


if __name__ == "__main__":
    main()
