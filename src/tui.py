"""Terminal UI for everything in this folder: start, watch and manage training runs and model jobs.

  ./tui                                   # on the server
  ssh -t train@<server> qwen38/tui        # from your machine

It starts jobs through run.sh (so they keep running in tmux after you quit) and reads the same
status files as dashboard.py. Press ? inside for the keys.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
import time

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (Button, Checkbox, ContentSwitcher, DataTable, Footer, Input, Label, OptionList,
                             RadioButton, RadioSet, RichLog, Select, Sparkline, Static, TabbedContent, TabPane)
from textual.widgets.option_list import Option

import dashboard as D
import data_tool
import jobqueue as Q
import modelenv
import abliterate_inkling

ROOT = D.ROOT
PYTHON = ROOT / ".venv" / "bin" / "python"
TRAIN_BASE = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
FULL_BASE = "unsloth/Qwen3.8-27B"
NAME_RE = re.compile(r"[A-Za-z0-9_-]+")   # no dots: tmux renames such sessions
ACTIVE = D.ACTIVE
GPU_KINDS = ("train", "abliterate")  # quantize needs it only for 4-bit
INKLING = modelenv.INKLING_TRAIN


def is_inkling(model):
    return modelenv.family(model) == "inkling"

# Colours for text drawn by hand (the rest comes from the theme, see TrainTUI.on_mount).
INK, MUTED, TRACK = "#1a1b26", "#737aa2", "#2f3549"
ACCENT, CYAN, GREEN, YELLOW, RED = "#7aa2f7", "#7dcfff", "#9ece6a", "#e0af68", "#f7768e"
STATES = {
    "queued": ("⧗", "Queued", YELLOW),
    "starting": ("◌", "Starting", MUTED),
    "loading": ("◌", "Loading", CYAN),
    "training": ("●", "Training", ACCENT),
    "running": ("●", "Running", ACCENT),
    "saving": ("◍", "Saving", ACCENT),
    "finished": ("✓", "Finished", GREEN),
    "stopped": ("■", "Stopped", MUTED),
    "failed": ("✕", "Failed", RED),
    "died": ("✕", "Died", RED),
}
KIND_STYLE = {"train": ACCENT, "merge": CYAN, "quantize": YELLOW, "abliterate": "#bb9af7"}


def meter(frac, width=8, color=ACCENT):
    """A thin progress bar: the filled part in colour, the rest as a dim track."""
    frac = min(max(frac or 0, 0), 1)
    filled = int(round(frac * width))
    t = Text("━" * filled, style=color)
    t.append("━" * (width - filled), style=TRACK)
    return t


def level(frac):
    return RED if frac >= 0.9 else YELLOW if frac >= 0.75 else ACCENT
KIND_TITLE = {"train": "Train", "merge": "Merge", "quantize": "Quantize", "abliterate": "Abliterate"}


# ---------------------------------------------------------------- helpers

def fmt_dur(s):
    if s is None or s < 0:
        return "-"
    s = int(round(s))
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return f"{h}h {m:02d}m" if h else f"{m}m {sec:02d}s" if m else f"{sec}s"


def fmt_bytes(b):
    return f"{b / 1024 ** 3:.1f} GB" if b >= 1024 ** 3 else f"{b / 1024 ** 2:.0f} MB"


def fmt_ago(s):
    return f"{s:.0f}s ago" if s < 60 else f"{s / 60:.0f}m ago" if s < 3600 else f"{s / 3600:.1f}h ago"


def serving():
    """What serve.py is serving right now, or None."""
    import json
    try:
        st = json.loads((ROOT / "serve.json").read_text())
    except (OSError, ValueError):
        return None
    return st if "serve" in tmux_sessions() else None


def tmux_sessions():
    try:
        out = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True, timeout=5)
        return set(out.stdout.split())
    except (OSError, subprocess.SubprocessError):
        return set()


def all_runs():
    runs = []
    if D.RUNS.is_dir():
        for d in D.RUNS.iterdir():
            if d.is_dir():
                st = D.read_status(d)
                if st:
                    runs.append(st)
    # active first, then newest first; stable so rows do not jump around while you read them
    runs.sort(key=lambda s: (s.get("state") not in ACTIVE, -s.get("started", 0)))
    return runs


def data_files():
    base = ROOT / "data"
    files = sorted(str(p.relative_to(ROOT)) for p in base.glob("**/*.jsonl")) if base.is_dir() else []
    return [(f, f) for f in files]


def downloaded_models():
    """Models already in the Hugging Face cache, as (repo id, kind) with kind '4-bit' or '16-bit'.
    Models in another quantized format (which these tools cannot train or convert) are left out."""
    import json
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    out = []
    try:
        entries = sorted(os.listdir(hub))
    except OSError:
        return out
    for e in entries:
        if not e.startswith("models--"):
            continue
        repo = e[len("models--"):].replace("--", "/", 1)
        snaps = os.path.join(hub, e, "snapshots")
        try:
            snap = os.path.join(snaps, sorted(os.listdir(snaps))[-1])
            cfg = json.load(open(os.path.join(snap, "config.json")))
        except (OSError, ValueError, IndexError):
            continue
        if not any(f.endswith(".safetensors") for f in os.listdir(snap)):
            continue  # classifiers etc. that Heretic downloads, or a partial download
        quant = cfg.get("quantization_config") or {}
        if not quant:
            out.append((repo, "16-bit"))
        elif quant.get("load_in_4bit") or quant.get("quant_method") == "bitsandbytes":
            out.append((repo, "4-bit"))
    return out


def train_models():
    cached = [(f"{r}  (downloaded)", r) for r, k in downloaded_models() if k == "4-bit" and r not in (TRAIN_BASE, INKLING)]
    fits = modelenv.inkling_limits()["all"]
    inkling = [(f"Inkling 2 Mini (4-bit; examples up to about {fits // 100 * 100:,} tokens)" if fits
                else "Inkling 2 Mini (needs a larger graphics card)", INKLING)]
    return [("Qwen3.8-27B (4-bit, default)", TRAIN_BASE)] + inkling + cached + [
        (f"models/{m['name']}  (4-bit, yours)", f"models/{m['name']}") for m in D.list_models() if m["type"] == "4-bit"]


def full_models():
    cached = [(f"{r}  (downloaded)", r) for r, k in downloaded_models() if k == "16-bit" and r != FULL_BASE]
    return [("Qwen3.8-27B (16-bit, default)", FULL_BASE)] + cached + [
        (f"models/{m['name']}  (16-bit, from {m.get('made_by') or '?'})", f"models/{m['name']}")
        for m in D.list_models() if m["type"] == "16-bit"]


def inkling_format(name):
    """A model in models/ that is in Inkling 2's published format (what abliterating Inkling produces)."""
    return (D.MODELS / name / abliterate_inkling.WEIGHTS).is_file()


def inkling_models():
    return [(f"models/{m['name']}  (Inkling 2, abliterated)", f"models/{m['name']}") for m in D.list_models()
            if inkling_format(m["name"])]


def abliterate_models():
    """16-bit models go through Heretic; Inkling 2 (stock, or an earlier result of this step) has its own edit."""
    return full_models() + [("Inkling 2 Mini  (attention-only edit, about 1.5 hours)", modelenv.INKLING_FULL)] + inkling_models()


def quantize_models():
    return full_models() + inkling_models()


def abliterate_trials(model, given):
    """How many trials a search will run: what was asked for, else the default for that kind of model."""
    most = len(abliterate_inkling.candidates())
    if is_inkling(model):
        return min(int(given), most) if str(given or "").strip() else most
    return int(given) if str(given or "").strip() else 100


def adapters():
    out = []
    if not D.RUNS.is_dir():
        return out
    for d in sorted(D.RUNS.iterdir(), key=lambda p: -p.stat().st_mtime):
        if (d / "lora" / "adapter_config.json").is_file():
            out.append((f"{d.name}  (final adapter)", f"runs/{d.name}/lora"))
        cks = sorted((c for c in d.glob("checkpoint-*") if (c / "adapter_config.json").is_file()),
                     key=lambda c: -int(c.name.split("-")[1]))
        out += [(f"{d.name}  {c.name}", f"runs/{d.name}/{c.name}") for c in cks]
    return out


def unique_name(base):
    taken = {p.name for p in D.RUNS.iterdir()} if D.RUNS.is_dir() else set()
    taken |= {p.name for p in D.MODELS.iterdir()} if D.MODELS.is_dir() else set()
    if base not in taken:
        return base
    i = 2
    while f"{base}-{i}" in taken:
        i += 1
    return f"{base}-{i}"


# ---------------------------------------------------------------- job forms

class F:
    """One form field. kind: text | int | float | select | bool."""

    def __init__(self, key, label, kind="text", default="", choices=None, help="", required=False,
                 custom=False, prompt="(none)"):
        self.key, self.label, self.kind, self.default = key, label, kind, default
        self.choices, self.help, self.required = choices, help, required
        self.custom = custom  # select only: adds a text box for a value that is not in the list
        self.prompt = prompt  # select only: what an empty choice means
        self.flag = "--" + key.replace("_", "-")


FORMS = {
    "train": [
        F("name", "Run name", help="tmux session and log name", required=True),
        F("data", "Training data", "select", None, data_files, "JSONL files in data/", required=True),
        F("eval_data", "Eval data", "select", None, data_files, "optional; adds eval loss"),
        F("model", "Model to train", "select", TRAIN_BASE, train_models, "a 4-bit model", custom=True),
        F("epochs", "Epochs", "float", 1.0, help="passes over the data"),
        F("max_steps", "Max steps", "int", -1, help="-1 = use epochs"),
        F("lr", "Learning rate", "text", "0.0002", help="a,b,c = one run each"),
        F("max_seq_length", "Context limit", "int", 2048, help="tokens; longer gets cut"),
        F("batch_size", "Batch size", "text", "auto", help="auto = largest that fits"),
        F("grad_accum", "Examples per step", "int", 8, help="in total, per update"),
        F("lora_r", "LoRA rank", "text", "16", help="a,b,c = one run each"),
        F("lora_alpha", "LoRA alpha", "int", 16),
        F("warmup_steps", "Warmup steps", "int", 10),
        F("save_steps", "Save every", "int", 200, help="steps between checkpoints"),
        F("eval_steps", "Eval every", "int", "", help="blank = same as save"),
        F("samples", "Sample answers", "int", 3, help="answers per checkpoint"),
        F("early_stop", "Stop early after", "int", 0, help="evals w/o gain; 0 = off"),
        F("keep_last", "Keep last step", "bool", False, help="default: best by eval loss"),
        F("all_tokens", "Train on prompts too", "bool", False, help="default: assistant replies only"),
        F("attention_only", "Attention layers only", "bool", False, help="less memory: longer examples fit"),
        F("reasoning_effort", "Reasoning effort", "text", "", help="Inkling only; blank = none"),
        F("overwrite", "Overwrite", "bool", False, help="replace a run with this name"),
    ],
    "merge": [
        F("name", "Job name", help="result goes to models/<name>", required=True),
        F("adapter", "Adapter", "select", None, adapters, "final adapter or a checkpoint", required=True),
        F("base", "Merge into", "select", None, full_models, "16-bit model it was trained for", custom=True,
          prompt="(auto: the model it was trained on)"),
        F("overwrite", "Overwrite", "bool", False, help="replace models/<name>"),
    ],
    "quantize": [
        F("name", "Job name", help="result goes to models/<name>", required=True),
        F("model", "Model", "select", FULL_BASE, quantize_models, "a 16-bit model", custom=True),
        F("format", "Format", "select", "gguf",
          lambda: [("GGUF  (llama.cpp, Ollama, LM Studio)", "gguf"), ("4-bit bitsandbytes  (train / chat here)", "bnb4")]),
        F("gguf", "GGUF types", default="q4_k_m", help="e.g. q4_k_m,q5_k_m,q8_0,bf16"),
        F("overwrite", "Overwrite", "bool", False, help="replace models/<name>"),
    ],
    "abliterate": [
        F("name", "Job name", help="result goes to models/<name>", required=True),
        F("model", "Model", "select", FULL_BASE, abliterate_models, "16-bit, or Inkling 2", custom=True),
        F("trials", "Trials", "int", "", help="blank = 100 (Inkling: all %d)" % len(abliterate_inkling.candidates())),
        F("max_kl", "Max KL divergence", "float", "", help="drift allowed; blank = 0.1 (Inkling: %g)" % abliterate_inkling.DEFAULT_MAX_KL),
        F("trial", "Export trial", "int", "", help="blank = pick automatically"),
        F("no_export", "Search only", "bool", False, help="do not export a model yet"),
        F("overwrite", "Overwrite", "bool", False, help="replace models/<name>"),
    ],
}
KIND_HELP = {
    "train": "Fine-tune a LoRA adapter on your data (GPU)",
    "merge": "Merge an adapter into the 16-bit model (CPU)",
    "quantize": "Make a GGUF or a 4-bit model from a 16-bit model",
    "abliterate": "Remove refusals with Heretic (GPU, hours)",
}


def build_args(kind, values):
    """Form values -> command-line arguments for the tool. Values equal to the default are left out."""
    args = []
    for f in FORMS[kind]:
        v = values.get(f.key)
        if f.key == "name" or (kind == "quantize" and f.key in ("format", "gguf")):
            continue
        if f.kind == "bool":
            if v:
                args.append(f.flag)
        elif v in (None, ""):
            continue
        elif not f.required and str(v) == str(f.default):
            continue
        else:
            args += [f.flag, str(v)]
    if kind == "quantize":
        args += ["--bnb4"] if values.get("format") == "bnb4" else ["--gguf", values.get("gguf") or "q4_k_m"]
    return args


def numbers(text):
    """'0.0001, 0.0002' -> ['0.0001', '0.0002']; raises ValueError on anything that is not a number."""
    out = [p.strip() for p in str(text).split(",") if p.strip()]
    for p in out:
        float(p)
    return out


def expand_jobs(kind, v):
    """One job, or for a training form with several learning rates / ranks, one job per combination."""
    if kind != "train":
        return [(v["name"], kind, build_args(kind, v))]
    lrs, ranks = numbers(v["lr"]) or ["0.0002"], numbers(v["lora_r"]) or ["16"]
    if len(lrs) * len(ranks) == 1:
        return [(v["name"], kind, build_args(kind, dict(v, lr=lrs[0], lora_r=ranks[0])))]
    jobs = []
    for lr in lrs:
        for r in ranks:
            vv = dict(v, lr=lr, lora_r=r)
            if len(ranks) > 1:
                vv["lora_alpha"] = r   # alpha follows the rank, as in the defaults
            short = f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e")   # 0.0002 -> 2e-4: no dot in a name
            vv["name"] = v["name"] + (f"-lr{short}" if len(lrs) > 1 else "") + (f"-r{r}" if len(ranks) > 1 else "")
            jobs.append((vv["name"], kind, build_args(kind, vv)))
    return jobs


_stats_cache = {}


def form_estimate(kind, v):
    """One line for a job form: roughly how long this job will take, or '' when that cannot be said."""
    try:
        if kind == "abliterate":
            size = model_size_b(v.get("model"))
            if not size:
                return "No time estimate: this model's name does not say how large it is." if v.get("model") else ""
            ink = is_inkling(v.get("model"))
            if str(v.get("trial") or "").strip():
                return f"Exporting one trial of a finished search: {fmt_est(240 if ink else 300 * size / 27 + 60)}."
            trials = abliterate_trials(v.get("model"), v.get("trials"))
            past = learned_trial(v["model"])
            setup, per, export = abliterate_parts(size, trials, not v.get("no_export"), past, inkling=ink)
            total = fmt_est(setup + per * trials + export)
            return (f"{total[0].upper()}{total[1:]}: {fmt_dur(setup)} to load and score the original, {trials} trials at "
                    f"about {fmt_dur(per)} each" + (f", {fmt_dur(export)} to export" if export else "")
                    + (" (trial time from your last search of this model)." if past else " (rough; expect half to double)."))
        if kind == "merge":
            path = str(v.get("adapter") or "")
            run = path.split("/")[1] if path.startswith("runs/") else None
            base = v.get("base") or ((D.read_status(D.RUNS / run) or {}).get("args") or {}).get("model") if run else v.get("base")
            est = estimate("merge", model_size_b(base), inkling=is_inkling(base))
            return f"{fmt_est(est).capitalize()}." if est else ""
        if kind == "quantize":
            size = model_size_b(v.get("model"))
            est = estimate("bnb4", size) if v.get("format") == "bnb4" else \
                estimate("gguf", size, types=len([x for x in str(v.get("gguf") or "").split(",") if x.strip()]) or 1)
            return f"{fmt_est(est).capitalize()}." if est else ""
        if kind == "train" and v.get("data"):
            size = model_size_b(v.get("model"))
            st = _stats_cache.get(v["data"]) or _stats_cache.setdefault(v["data"], data_stats(v["data"]))
            if not size or not st or not st["n"]:
                return ""
            per_step = int(v.get("grad_accum") or 8) * (int(v["batch_size"]) if str(v.get("batch_size")).isdigit() else 1)
            steps = int(v.get("max_steps") or -1)
            examples = steps * per_step if steps > 0 else st["n"] * float(v.get("epochs") or 1)
            tokens = min(st["avg_chars"] / 4 + 25, int(v.get("max_seq_length") or 2048))
            est = estimate("train", size, examples=examples, tokens=tokens, past=learned(v.get("model")),
                           inkling=is_inkling(v.get("model")))
            runs = max(1, len(numbers(v.get("lr") or "1")) * len(numbers(v.get("lora_r") or "1")))
            return f"{fmt_est(est).capitalize()}" + (f" per run, {runs} runs" if runs > 1 else "") + \
                f" for {st['n']} examples (rough; expect half to double)."
    except (ValueError, TypeError, KeyError):
        pass
    return ""


def run_command(name, kind, args):
    return ["./run.sh", name] + ([] if kind == "train" else [kind]) + list(args)


def args_from_status(st):
    """Rebuild a job's arguments from what it recorded, to run it again."""
    out = []
    for k, v in (st.get("args") or {}).items():
        if v is None or v is False or k in ("output", "resume", "overwrite"):
            continue
        out += ["--" + k.replace("_", "-")] + ([] if v is True else [str(v)])
    return out


# ---------------------------------------------------------------- modal screens

class Confirm(ModalScreen[bool]):
    BINDINGS = [Binding("y", "yes", "Yes"), Binding("n,escape", "no", "No")]

    def __init__(self, title, body="", yes="Yes", danger=False):
        super().__init__()
        self.title_text, self.body, self.yes, self.danger = title, body, yes, danger

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(self.title_text, classes="dialog-title")
            if self.body:
                yield Static(Text(self.body), classes="dialog-body")
            with Horizontal(classes="buttons"):
                yield Button(f"{self.yes} (y)", id="yes", variant="error" if self.danger else "primary")
                yield Button("Cancel (n)", id="no")

    def on_mount(self):
        self.query_one("#no").focus()

    @on(Button.Pressed)
    def pressed(self, event):
        self.dismiss(event.button.id == "yes")

    def action_yes(self):
        self.dismiss(True)

    def action_no(self):
        self.dismiss(False)


class Message(ModalScreen[None]):
    BINDINGS = [Binding("escape,enter,q", "close", "Close")]

    def __init__(self, title, body):
        super().__init__()
        self.title_text, self.body = title, body

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            yield Label(self.title_text, classes="dialog-title")
            with VerticalScroll(classes="dialog-scroll"):
                yield Static(Text(self.body))
            yield Label("Esc to close", classes="hint")

    def action_close(self):
        self.dismiss(None)


class KindPicker(ModalScreen[str]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("New job", classes="dialog-title")
            yield OptionList(*[Option(f"{KIND_TITLE[k]:<11} {KIND_HELP[k]}", id=k) for k in FORMS])
            yield Label("Enter to choose · Esc to cancel", classes="hint")

    @on(OptionList.OptionSelected)
    def chosen(self, event):
        self.dismiss(event.option.id)

    def action_cancel(self):
        self.dismiss(None)


class ChatPicker(ModalScreen[int]):
    """Choose what to chat with; returns the index of the chosen entry."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title, labels):
        super().__init__()
        self.title_text, self.labels = title, labels

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            yield Label(self.title_text, classes="dialog-title")
            yield OptionList(*[Option(label, id=str(i)) for i, label in enumerate(self.labels)])
            yield Label("Enter to choose · Esc to cancel · needs the whole GPU", classes="hint")

    @on(OptionList.OptionSelected)
    def chosen(self, event):
        self.dismiss(int(event.option.id))

    def action_cancel(self):
        self.dismiss(None)


class JobForm(ModalScreen[tuple]):
    """Fill in a job's settings; returns (name, kind, args) or None."""

    BINDINGS = [Binding("escape", "cancel", "Cancel"), Binding("ctrl+s", "start", "Start"),
                Binding("ctrl+e", "enqueue", "Queue")]

    def __init__(self, kind, preset=None):
        super().__init__()
        self.kind, self.preset = kind, preset or {}
        self.fields = FORMS[kind]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog form"):
            yield Label(f"New {self.kind} job  ·  {KIND_HELP[self.kind]}", classes="dialog-title")
            with VerticalScroll(classes="form-body"):
                for f in self.fields:
                    value = self.preset.get(f.key, f.default)
                    with Horizontal(classes="row", id=f"row-{f.key}"):
                        yield Label(f.label, classes="lbl")
                        if f.kind == "bool":
                            yield Checkbox("yes" if value else "no", bool(value), id=f"f-{f.key}", classes="sw", compact=True)
                        elif f.kind == "select":
                            options = f.choices()
                            if value is not None and value not in [v for _, v in options]:
                                options = options + [(str(value), value)]  # keep a preset that is not listed
                            yield Select(options, value=value if value is not None else Select.NULL,
                                         allow_blank=not f.required or value is None,
                                         prompt=f.prompt if not f.required else "choose…", id=f"f-{f.key}",
                                         compact=True)
                        else:
                            yield Input("" if value in (None, "") else str(value), id=f"f-{f.key}",
                                        type={"int": "integer", "float": "number"}.get(f.kind, "text"),
                                        valid_empty=True, compact=True)
                        yield Label(f.help, classes="help")
                    if f.custom:
                        with Horizontal(classes="row"):
                            yield Label("   or another", classes="lbl")
                            yield Input("", id=f"f-{f.key}-custom", compact=True,
                                        placeholder="Hugging Face id or path")
                            yield Label("any model, e.g. unsloth/…", classes="help")
            yield Static("", id="warn")
            yield Static("", id="preview")
            yield Static("", id="est")
            with Horizontal(classes="buttons"):
                yield Button("Start (Ctrl+S)", id="start", variant="primary")
                yield Button("Add to queue (Ctrl+E)", id="enqueue")
                yield Button("Cancel (Esc)", id="cancel")

    def on_mount(self):
        self.query_one("#f-name").focus()
        self.refresh_preview()

    def values(self):
        out = {}
        for f in self.fields:
            w = self.query_one(f"#f-{f.key}")
            if f.kind == "bool":
                out[f.key] = w.value
            elif f.kind == "select":
                out[f.key] = None if w.value is Select.NULL else w.value
                if f.custom and self.query_one(f"#f-{f.key}-custom", Input).value.strip():
                    out[f.key] = self.query_one(f"#f-{f.key}-custom", Input).value.strip()
            else:
                out[f.key] = w.value.strip()
        return out

    def problems(self, v, queue=False):
        """Returns a list of reasons this job cannot start (or be queued)."""
        bad = []
        name = v["name"]
        jobs = []
        if self.kind == "train":
            try:
                if not numbers(v["lr"]) or not numbers(v["lora_r"]):
                    raise ValueError
                [int(r) for r in numbers(v["lora_r"])]
                jobs = expand_jobs(self.kind, v)
                if len(jobs) > 8:
                    bad.append(f"That is {len(jobs)} runs; keep a sweep to 8 or fewer.")
            except ValueError:
                bad.append("Learning rate and LoRA rank: a number, or several separated by commas")
            b = str(v["batch_size"]).strip().lower()
            if b not in ("", "auto") and not (b.isdigit() and int(b) >= 1):
                bad.append("Batch size: 'auto' or a whole number")
        waiting = {j["name"] for j in Q.items()}
        for jn, _, _ in jobs[1:] if len(jobs) > 1 else []:
            if (D.RUNS / jn).exists() or jn in waiting:
                bad.append(f"'{jn}' already exists; choose another name")
        if name in waiting and len(jobs) <= 1:
            bad.append(f"'{name}' is already waiting in the queue")
        if not NAME_RE.fullmatch(name or ""):
            bad.append("Name: letters, digits, '_' and '-' only")
        elif len(jobs) > 1:
            pass   # a sweep: its runs are named <name>-lr… / <name>-r…, checked above
        else:
            st = D.read_status(D.RUNS / name)
            if name in tmux_sessions() or (st and st.get("state") in ACTIVE):
                bad.append(f"'{name}' is running right now")
            elif st and st.get("kind", "train") != self.kind:
                bad.append(f"'{name}' is already a {st.get('kind', 'train')} run; choose another name")
            elif not v.get("overwrite"):
                if self.kind == "train" and any((D.RUNS / name).glob("checkpoint-*")) or (D.RUNS / name / "lora").is_dir():
                    bad.append(f"runs/{name} already has checkpoints; turn on Overwrite or choose another name")
                elif self.kind != "train" and (D.MODELS / name).is_dir() and any((D.MODELS / name).iterdir()) \
                        and not v.get("no_export"):
                    bad.append(f"models/{name} already exists; turn on Overwrite or choose another name")
        for f in self.fields:
            x = v[f.key]
            if f.custom and x and re.search(r"\s", str(x)):
                bad.append(f"{f.label}: a model id or path cannot contain spaces")
            if f.required and x in (None, ""):
                bad.append(f"{f.label} is required")
            if f.kind in ("int", "float") and x != "":
                try:
                    (int if f.kind == "int" else float)(x)
                except ValueError:
                    bad.append(f"{f.label} must be a number")
        if self.kind == "quantize" and v.get("format") == "gguf" and not re.fullmatch(r"[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*", v["gguf"]):
            bad.append("GGUF types: comma-separated, e.g. q4_k_m,q8_0")
        ref = v.get("adapter") if self.kind == "merge" else v.get("model")
        inkling = is_inkling(ref)
        if inkling and self.kind == "abliterate" and ref not in abliterate_inkling.STOCK \
                and not (ROOT / str(ref) / abliterate_inkling.WEIGHTS).is_file():
            bad.append("For Inkling 2 this works on the stock model, or on an earlier result of this step. For a "
                       "fine-tune: abliterate the stock model first, then train your adapter on the result.")
        if inkling and self.kind == "quantize" and v.get("format") == "bnb4":
            bad.append("A 4-bit copy cannot be made from an Inkling 2 model yet. Choose GGUF, or chat with the adapter.")
        if inkling and self.kind == "merge" and v.get("base"):
            bad.append("An Inkling 2 adapter can only be merged into the model it was trained on: leave 'Merge into' on auto.")
        if v.get("reasoning_effort") and self.kind == "train":
            e = str(v["reasoning_effort"]).strip()
            try:
                ok = 0 <= float(e) <= 0.99
            except ValueError:
                ok = e in modelenv.EFFORTS
            if not ok:
                bad.append("Reasoning effort: " + ", ".join(modelenv.EFFORTS) + ", or a number from 0 to 0.99")
            elif not inkling:
                bad.append("Reasoning effort only applies to Inkling 2; leave it blank for this model.")
        needs_gpu = self.kind in GPU_KINDS or (self.kind == "quantize" and v.get("format") == "bnb4") \
            or (self.kind == "merge" and inkling)
        if needs_gpu and not queue and len(jobs) <= 1:
            used = (D.gpu_stats() or [{}])[0].get("mem_used") or 0
            if used > 3000:
                bad.append(f"The GPU is busy ({used / 1024:.1f} GB in use). This job needs the whole card; "
                           + ("stop the model server first (p)." if serving() else "stop the other job first."))
        return bad

    @on(Input.Changed)
    @on(Select.Changed)
    @on(Checkbox.Changed)
    def refresh_preview(self, event=None):
        if not self.is_mounted:
            return
        try:
            v = self.values()
        except Exception:
            return  # widgets still mounting
        for box in self.query(Checkbox):
            box.label = "yes" if box.value else "no"
        if self.kind == "quantize":
            self.query_one("#row-gguf").display = v.get("format") == "gguf"
        try:
            jobs = expand_jobs(self.kind, dict(v, name=v["name"] or "<name>"))
        except ValueError:
            jobs = [(v["name"] or "<name>", self.kind, [])]
        text = "$ " + shlex.join(run_command(*jobs[0]))
        if len(jobs) > 1:
            text += f"\n  + {len(jobs) - 1} more: " + ", ".join(j[0] for j in jobs[1:]) + "   (a sweep: runs go to the queue)"
        self.query_one("#preview", Static).update(Text(text, style=MUTED))
        self.query_one("#est", Static).update(Text(form_estimate(self.kind, v), style=ACCENT))
        self.query_one("#warn", Static).update("")

    def action_start(self, queue=False):
        v = self.values()
        bad = self.problems(v, queue)
        if bad:
            self.query_one("#warn", Static).update(Text("\n".join("✕ " + b for b in bad), style=RED))
            return
        jobs = expand_jobs(self.kind, v)
        self.dismiss(("queue" if queue or len(jobs) > 1 else "start", jobs))

    def action_enqueue(self):
        self.action_start(queue=True)

    def action_cancel(self):
        self.dismiss(None)

    @on(Button.Pressed)
    def pressed(self, event):
        {"start": self.action_start, "enqueue": self.action_enqueue, "cancel": self.action_cancel}[event.button.id]()

    @on(Input.Submitted)
    def submitted(self):
        self.action_start()


class LogScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape,q", "close", "Close"), Binding("f", "follow", "Follow on/off"),
                Binding("g", "top", "Top"), Binding("G", "bottom", "Bottom")]

    def __init__(self, name):
        super().__init__()
        self.run_name, self.last, self.following = name, None, True

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog full"):
            yield Label("", id="log-title", classes="dialog-title")
            yield RichLog(id="full-log", wrap=True, max_lines=5000)
            yield Label("Esc close · f follow on/off · g top · G bottom · arrows/PgUp/PgDn scroll", classes="hint")

    def on_mount(self):
        self.reload()
        self.set_interval(2, self.reload)

    def reload(self):
        text = D.tail_log(self.run_name, 3000) or "(no log file)"
        self.query_one("#log-title", Label).update(
            f"logs/{self.run_name}.log  ·  last {len(text.splitlines())} lines  ·  follow {'on' if self.following else 'off'}")
        if text == self.last or not self.following and self.last is not None:
            return
        self.last = text
        log = self.query_one("#full-log", RichLog)
        log.clear()
        log.write(Text(text))

    def action_follow(self):
        self.following = not self.following
        self.query_one("#full-log", RichLog).auto_scroll = self.following
        self.reload()

    def action_top(self):
        self.following = False
        self.query_one("#full-log", RichLog).auto_scroll = False
        self.query_one("#full-log", RichLog).scroll_home(animate=False)
        self.reload()

    def action_bottom(self):
        self.query_one("#full-log", RichLog).scroll_end(animate=False)

    def action_close(self):
        self.dismiss(None)


# ---------------------------------------------------------------- guided pipeline (wizard)

PIPES = ROOT / "pipelines"
STEP_ICON = {"finished": ("✓", GREEN), "running": ("●", ACCENT), "pending": ("○", MUTED), "failed": ("✕", RED),
             "stopped": ("■", YELLOW), "skipped": ("–", MUTED)}
DEPTHS = {"quick": ("Quick test", "30 steps. Checks that everything works end to end; not a real fine-tune."),
          "standard": ("Standard", "2 passes over your data. The usual starting point."),
          "thorough": ("Thorough", "3 passes. For small datasets, or when Standard has not learned enough.")}


def read_pipeline(path):
    import json
    try:
        plan = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if plan.get("state") == "running":
        try:
            os.kill(plan.get("pid"), 0)
        except (OSError, TypeError):
            plan["state"] = "stopped"   # the runner is gone (killed, reboot)
            for s in plan["steps"]:
                if s.get("state") == "running":
                    s["state"] = "stopped"
    return plan


def latest_pipeline():
    files = sorted(PIPES.glob("*.json"), key=lambda p: -p.stat().st_mtime) if PIPES.is_dir() else []
    return read_pipeline(files[0]) if files else None


def data_stats(path):
    """A quick look at a JSONL file: how many usable examples, and what is wrong with the rest."""
    import json
    n = bad = text_only = no_reply = chars = longest = 0
    try:
        with open(ROOT / path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    ex = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                msgs = ex.get("messages") if isinstance(ex, dict) else None
                if msgs:
                    n += 1
                    size = sum(len(str(m.get("content", ""))) for m in msgs)
                    chars += size
                    longest = max(longest, size)
                    no_reply += msgs[-1].get("role") != "assistant"
                elif isinstance(ex, dict) and "text" in ex:
                    n += 1
                    text_only += 1
                    chars += len(str(ex["text"]))
                    longest = max(longest, len(str(ex["text"])))
                else:
                    bad += 1
    except OSError:
        return None
    return {"n": n, "bad": bad, "text_only": text_only, "no_reply": no_reply, "avg_chars": chars / n if n else 0,
            "longest_tokens": longest // 4 + 25}


def model_size_b(model, depth=0):
    """Billions of parameters, read from the model's name (…-27B, …-7b-…); None if it does not say."""
    if not model or depth > 4:
        return None
    if model.startswith("models/"):   # one of ours: follow what it was made from
        import json
        try:
            a = json.loads((D.RUNS / model.split("/", 1)[1] / "status.json").read_text()).get("args") or {}
        except (OSError, ValueError):
            return None
        src = a.get("model") or (f"run:{a['run']}" if a.get("run") else None)
        if not src and str(a.get("adapter") or "").startswith("runs/"):   # merged from runs/<run>/lora or a checkpoint
            src = "run:" + a["adapter"].split("/")[1]
        if src and src.startswith("run:"):
            try:
                src = (json.loads((D.RUNS / src[4:] / "status.json").read_text()).get("args") or {}).get("model")
            except (OSError, ValueError):
                return None
        return model_size_b(src, depth + 1)
    if "inkling-2-mini" in model.rsplit("/", 1)[-1].lower():
        return 26.4   # its name does not carry the size
    found = re.findall(r"(\d+(?:\.\d+)?)[bB](?![A-Za-z0-9])", model.rsplit("/", 1)[-1])
    size = float(found[0]) if found else None
    return size if size and 0.1 <= size <= 200 else None


_learned = {}


def learned(model):
    """(seconds per example, mean tokens) from the newest finished run of this model on this server, or None.
    Cached for a minute: the wizard asks on every keystroke."""
    import json
    hit = _learned.get(model)
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    found = None
    for st in sorted(all_runs(), key=lambda r: -r.get("started", 0)):
        a = st.get("args") or {}
        if st.get("kind", "train") != "train" or st.get("state") != "finished" or a.get("model") != model:
            continue
        try:
            per_step = int(a["batch_size"]) * int(a["grad_accum"])
            rows = [r for r in D.read_metrics(D.RUNS / st["name"], 0)[0] if "loss" in r and "train_loss" not in r]
            tokens = json.loads((D.RUNS / st["name"] / "dataset.json").read_text())["train"]["mean_tokens"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        rows = [r for r in rows if r["step"] > 1]   # the first step includes one-time compilation
        if len(rows) >= 4 and rows[-1]["step"] > rows[0]["step"] and tokens:
            sec = (rows[-1]["time"] - rows[0]["time"]) / (rows[-1]["step"] - rows[0]["step"]) / per_step
            found = (sec, min(tokens, a.get("max_seq_length") or tokens), st["name"])
            break
    _learned[model] = (time.time(), found)
    return found


INKLING_ABL_SETUP, INKLING_ABL_TRIAL, INKLING_ABL_EXPORT = 300, 290, 360   # seconds


def learned_trial(model):
    """Seconds per abliteration trial, from the newest search of this model on this server, or None."""
    for st in sorted(all_runs(), key=lambda r: -r.get("started", 0)):
        if st.get("kind") != "abliterate" or (st.get("args") or {}).get("model") != model:
            continue
        rows = [r for r in D.read_metrics(D.RUNS / st["name"], 0)[0] if "refusals" in r]
        if len(rows) >= 3 and rows[-1]["step"] > rows[0]["step"]:
            return (rows[-1]["time"] - rows[0]["time"]) / (rows[-1]["step"] - rows[0]["step"])
    return None


def abliterate_parts(size, trials, export=True, per_trial=None, inkling=False):
    """(setup, per trial, export) in seconds. Measured here: on the 27B model about 7 min before the first
    trial (loading 55 GB and scoring the untouched model), 1.5 min per trial, 5 min to export; on a 7B model
    under a minute, about 23 s, and just over a minute."""
    if not size:
        return None
    if inkling:   # its own attention-only edit (abliterate_inkling.py), measured on this card
        return INKLING_ABL_SETUP, per_trial or INKLING_ABL_TRIAL, (INKLING_ABL_EXPORT if export else 0)
    k = size / 27
    return 400 * k ** 1.5, per_trial or 90 * k, (300 * k if export else 0)


def estimate(kind, size, **kw):
    """Rough seconds for a step on this card. Scaled from what was measured here on Qwen3.8-27B
    (10 s per 2,000-token example, 0.4 s per tiny one, merge 1.5 min, Q4_K_M 4 min) by model size."""
    if not size:
        return None
    k = size / 27
    load = 10 + size
    inkling = kw.get("inkling")
    if kind == "train":
        # Inkling 2 Mini, measured here: 0.09 s per tiny example (batch of 8), 1.4 s at 1,024 tokens, 1.9 s at 1,536
        shape = (lambda tok: 0.1 + 0.0013 * tok) if inkling else (lambda tok: 0.4 + 0.0048 * tok)
        past = kw.get("past")   # a real run of this model: keep the curve's shape, use its measured speed
        scale = past[0] / (shape(past[1]) * k) if past else 1.0
        return load + kw["examples"] * shape(kw["tokens"]) * k * scale
    if kind == "abliterate":
        setup, per, export = abliterate_parts(size, kw["trials"], kw.get("export", True), kw.get("per_trial"))
        return setup + per * kw["trials"] + export
    if kind == "refusals":   # two loads and 200 short answers; about 0.4 s each on a 7B model, 20 s on Inkling
        return 2 * load + 200 * (20 if inkling else 1.6 * k)
    if kind == "judge":      # one more load of the base model and two gradings per example
        return load + 2 * kw.get("n", 3) * (8 if inkling else 4 * k)
    if kind == "merge" and inkling:   # rebuilt on the GPU from the published weights: measured 3 min 11 s
        return 200
    return {"compare": 1.2 * load + 40 * k, "merge": 90 * k + 10, "gguf": 240 * k ** 1.3 * kw.get("types", 1),
            "bnb4": 60 * k + 10}.get(kind, 0)


def fmt_est(sec):
    if sec is None:
        return ""
    if sec < 90:
        return "about a minute"
    if sec < 3600 * 1.5:
        return f"about {sec / 60:.0f} min"
    return f"about {sec / 3600:.1f} hours"


def build_plan(v, stats):
    """Wizard answers -> the list of steps pipeline.py runs. Also returns files to write (an eval split)."""
    name, data, ev = v["name"], v["data"], v["eval"]
    split = ev == "__split__" and stats["n"] >= 10
    if split:
        data, ev = f"data/{name}.train.jsonl", f"data/{name}.eval.jsonl"
    elif ev in ("__split__", "__none__"):
        ev = None
    n_train = stats["n"] - (max(1, min(200, stats["n"] // 10)) if split else 0)
    args = ["--data", data] + (["--eval-data", ev] if ev else [])
    if v["model"] != TRAIN_BASE:
        args += ["--model", v["model"]]
    if v["depth"] == "quick":
        total = 30
        args += ["--max-steps", "30"]
    else:
        epochs = 2 if v["depth"] == "standard" else 3
        total = -(-n_train // 8) * epochs
        args += ["--epochs", str(epochs)]
    size = model_size_b(v["model"])
    inkling = is_inkling(v["model"])
    ctx = int(v["ctx"] or 2048)
    if inkling:
        # One example at a time is all that fits: about 1,536 tokens with the full LoRA, 2,048 with the
        # attention layers only. The length here is an estimate, so switch a little early.
        lim = modelenv.inkling_limits()   # for this card's size; the trainer still measures before it starts
        ctx = min(ctx, lim["attention"] or ctx)
        if min(stats["longest_tokens"], ctx) > lim["all"] - 150:
            args += ["--attention-only"]
    tokens = min(stats["avg_chars"] / 4 + 25, ctx)   # + the chat template's own tokens
    args += ["--save-steps", str(min(200, max(10, total // 5)))]
    if v["lr"] and float(v["lr"]) != 2e-4:
        args += ["--lr", v["lr"]]
    if ctx != 2048:
        args += ["--max-seq-length", str(ctx)]
    if v.get("early") and ev:
        args += ["--early-stop", "3"]
    steps = [{"kind": "train", "name": name, "title": f"Train the adapter ({total} steps)", "args": args,
              "est": estimate("train", size, examples=total * 8, tokens=tokens, past=learned(v["model"]),
                              inkling=inkling)}]
    n_scored = (stats["n"] - n_train) if split else stats["n"]   # a separate eval file: size unknown here
    if v["compare"]:
        steps.append({"kind": "compare", "name": name, "title": "Ask the model before and after"
                      + (" and score it" if v.get("score") else "") + (", graded by a model" if v.get("judge") else ""),
                      "args": ["--run", name, "--data", ev or data] + (["--held-out"] if ev else [])
                      + (["--score", "100"] if v.get("score") else []) + (["--judge"] if v.get("judge") else []),
                      # scoring answers up to 100 questions twice; about 2 s each on a 7B model
                      "est": (estimate("compare", size) or 0)
                      + (2 * min(100, n_scored) * 8 * size / 27 if v.get("score") and size else 0)
                      + ((estimate("judge", size, n=min(100, n_scored) if v.get("score") else 3, inkling=inkling) or 0)
                         if v.get("judge") else 0) or None})
    if v.get("refusals"):
        steps.append({"kind": "refusals", "name": name, "title": "Count refusals before and after",
                      "args": ["--run", name], "est": estimate("refusals", size, inkling=inkling)})
    if v["pause"]:
        steps.append({"kind": "pause", "name": name, "title": "Pause so you can try it"})
    if v["gguf"] or v["bnb4"] or v["keep"]:
        steps.append({"kind": "merge", "name": f"{name}-merged", "title": "Merge the adapter into the full model",
                      "args": ["--run", name], "est": estimate("merge", size, inkling=inkling)})
        if v["gguf"]:
            steps.append({"kind": "quantize", "name": f"{name}-gguf", "title": f"Make a GGUF file ({v['gguf_types']})",
                          "args": ["--model", f"models/{name}-merged", "--gguf", v["gguf_types"]],
                          "est": estimate("gguf", size, types=len(v["gguf_types"].split(",")))})
        if v["bnb4"]:
            steps.append({"kind": "quantize", "name": f"{name}-4bit", "title": "Make a 4-bit copy to train or chat here",
                          "args": ["--model", f"models/{name}-merged", "--bnb4"], "est": estimate("bnb4", size)})
        if not v["keep"]:
            steps.append({"kind": "delete", "name": f"{name}-merged", "title": "Remove the large merged model"})
    for s in steps:
        s["state"] = "pending"
    return {"name": name, "created": time.time(), "state": "new", "steps": steps,
            "split": {"source": v["data"], "train": data, "eval": ev} if split else None}


def step_command(s):
    if s["kind"] in FORMS:
        return shlex.join(run_command(s["name"], s["kind"], s.get("args") or []))
    if s["kind"] in ("compare", "refusals"):
        return f"./graft {s['kind']} " + shlex.join(s["args"])
    if s["kind"] == "delete":
        return f"rm -r models/{s['name']}"
    return "(waits for you)"


class Wizard(ModalScreen[dict]):
    """Asks a few questions, then hands back a plan for the whole train -> check -> merge -> quantize chain."""

    BINDINGS = [Binding("escape", "cancel", "Cancel"), Binding("ctrl+s", "next", "Next")]
    PAGES = [("name", "Name"), ("data", "Data"), ("model", "Model"), ("depth", "Training"), ("after", "Afterwards"),
             ("review", "Review")]

    def __init__(self):
        super().__init__()
        self.page, self.stats, self.plan = 0, None, None

    def compose(self) -> ComposeResult:
        files = data_files()
        with Vertical(classes="dialog form wizard"):
            yield Static("", id="w-steps")
            with ContentSwitcher(initial="p-name", id="w-pages"):
                with Vertical(id="p-name"):
                    yield Static("This walks through a whole fine-tune: train an adapter on your data, check what "
                                 "changed, then turn the result into a model file you can run elsewhere.\n\n"
                                 "The steps run on the server one after another and keep going if you close this "
                                 "menu. Give the project a short name; every result is named after it.",
                                 classes="w-text")
                    with Horizontal(classes="row"):
                        yield Label("Project name", classes="lbl")
                        yield Input(unique_name("project"), id="w-name", compact=True)
                with Vertical(id="p-data"):
                    yield Static("Your examples: one JSON object per line, each a short conversation ending in the "
                                 "reply you want the model to learn.", classes="w-text")
                    with Horizontal(classes="row"):
                        yield Label("Training data", classes="lbl")
                        yield Select(files, id="w-data", prompt="choose…", compact=True,
                                     value=files[0][1] if len(files) == 1 else Select.NULL)
                    yield Static("", id="w-data-info", classes="w-info")
                    with Horizontal(classes="row"):
                        yield Label("Held-back data", classes="lbl")
                        yield Select([("Set aside 10% automatically", "__split__"), ("None (no eval loss)", "__none__")]
                                     + files, id="w-eval", value="__split__", allow_blank=False, compact=True)
                    yield Static("Held-back examples are never trained on. They show whether the model learned the "
                                 "pattern or only memorised your examples.", classes="w-info")
                with Vertical(id="p-model"):
                    yield Static("The model to start from. Bigger models are more capable and slower to train; "
                                 "it must be a 4-bit model to fit on this card.", classes="w-text")
                    with Horizontal(classes="row"):
                        yield Label("Model", classes="lbl")
                        yield Select(train_models(), id="w-model", value=TRAIN_BASE, allow_blank=False, compact=True)
                    with Horizontal(classes="row"):
                        yield Label("   or another", classes="lbl")
                        yield Input("", id="w-model-custom", compact=True, placeholder="Hugging Face id or path")
                with Vertical(id="p-depth"):
                    yield Static("How long to train.", classes="w-text")
                    with RadioSet(id="w-depth", compact=True):
                        for key, (label, _) in DEPTHS.items():
                            yield RadioButton(label, value=key == "standard", id=f"d-{key}")
                    yield Static("", id="w-depth-info", classes="w-info")
                    yield Checkbox("Stop early when the loss on held-back data stops improving, and keep the best "
                                   "checkpoint", True, id="w-early", compact=True)
                    with Horizontal(classes="row"):
                        yield Label("Learning rate", classes="lbl")
                        yield Input("0.0002", id="w-lr", type="number", compact=True)
                        yield Label("lower (0.0001) for small models", classes="help")
                    with Horizontal(classes="row"):
                        yield Label("Context limit", classes="lbl")
                        yield Input("2048", id="w-ctx", type="integer", compact=True)
                        yield Label("tokens; longer examples get cut", classes="help")
                with Vertical(id="p-after"):
                    yield Static("What should happen once training has finished?", classes="w-text")
                    yield Checkbox("Ask the model the same questions before and after, and show both answers",
                                   True, id="w-compare", compact=True)
                    yield Checkbox("Also score it on up to 100 examples (one number to compare runs by; slower)",
                                   False, id="w-score", compact=True)
                    yield Checkbox("Also have a model grade each answer 1 to 5 (for open-ended replies, where wording varies)",
                                   False, id="w-judge", compact=True)
                    yield Checkbox("Count how often it refuses, before and after (did training change its willingness?)",
                                   False, id="w-refusals", compact=True)
                    yield Checkbox("Pause there so I can chat with it before going on", False, id="w-pause", compact=True)
                    yield Checkbox("Make a GGUF file (for llama.cpp, Ollama, LM Studio)", True, id="w-gguf", compact=True)
                    with Horizontal(classes="row"):
                        yield Label("      GGUF types", classes="lbl")
                        yield Input("q4_k_m", id="w-gguf-types", compact=True)
                        yield Label("e.g. q4_k_m,q8_0", classes="help")
                    yield Checkbox("Make a 4-bit copy (to chat with or train further on this server)", False,
                                   id="w-bnb4", compact=True)
                    yield Checkbox("Keep the full 16-bit merged model (large; needed for abliteration or vLLM)", False,
                                   id="w-keep", compact=True)
                    yield Static("", id="w-after-info", classes="w-info")
                with VerticalScroll(id="p-review"):
                    yield Static("", id="w-review")
            yield Static("", id="w-warn")
            with Horizontal(classes="buttons"):
                yield Button("Back", id="back")
                yield Button("Next", id="next", variant="primary")
                yield Button("Cancel (Esc)", id="cancel")

    def on_mount(self):
        self.show()

    def values(self):
        q = self.query_one
        sel = lambda i: None if q(i, Select).value is Select.NULL else q(i, Select).value
        depth = next((k for k in DEPTHS if q(f"#d-{k}", RadioButton).value), "standard")
        return {"name": q("#w-name", Input).value.strip(), "data": sel("#w-data"), "eval": sel("#w-eval"),
                "model": q("#w-model-custom", Input).value.strip() or sel("#w-model"), "depth": depth,
                "lr": q("#w-lr", Input).value.strip(), "ctx": q("#w-ctx", Input).value.strip(),
                "compare": q("#w-compare", Checkbox).value, "pause": q("#w-pause", Checkbox).value,
                "early": q("#w-early", Checkbox).value,
                "score": q("#w-compare", Checkbox).value and q("#w-score", Checkbox).value,
                "judge": q("#w-compare", Checkbox).value and q("#w-judge", Checkbox).value,
                "refusals": q("#w-refusals", Checkbox).value,
                "gguf": q("#w-gguf", Checkbox).value, "gguf_types": q("#w-gguf-types", Input).value.strip(),
                "bnb4": q("#w-bnb4", Checkbox).value, "keep": q("#w-keep", Checkbox).value}

    def problems(self, v):
        key = self.PAGES[self.page][0]
        bad = []
        if key == "name":
            if not NAME_RE.fullmatch(v["name"] or ""):
                bad.append("Name: letters, digits, '_' and '-' only")
            else:
                taken = [n for n in (v["name"], f"{v['name']}-merged", f"{v['name']}-gguf", f"{v['name']}-4bit")
                         if (D.RUNS / n).exists() or (D.MODELS / n).exists()]
                if taken or (PIPES / f"{v['name']}.json").exists():
                    bad.append(f"'{v['name']}' is already used ({', '.join(taken) or 'an earlier walkthrough'}); "
                               "choose another name")
        elif key == "data":
            if not v["data"]:
                bad.append("Choose a training file. To add one, copy it to the server: "
                           "scp my-data.jsonl train@<server>:qwen38/data/")
            elif not self.stats or not self.stats["n"]:
                bad.append("That file has no usable examples.")
            if v["eval"] == v["data"] and v["data"]:
                bad.append("Held-back data must be a different file from the training data.")
        elif key == "model":
            if not v["model"] or re.search(r"\s", v["model"]):
                bad.append("Choose a model, or type an id without spaces.")
        elif key == "depth":
            try:
                if not 0 < float(v["lr"]) < 0.01:
                    bad.append("Learning rate should be between 0 and 0.01 (0.0002 is the usual value).")
                if not 128 <= int(v["ctx"]) <= 32768:
                    bad.append("Context limit should be between 128 and 32768 tokens.")
            except ValueError:
                bad.append("Learning rate and context limit must be numbers.")
        elif key == "after":
            if v["gguf"] and not re.fullmatch(r"[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*", v["gguf_types"]):
                bad.append("GGUF types: comma-separated, e.g. q4_k_m,q8_0")
            if v["bnb4"] and is_inkling(v["model"]):
                bad.append("A 4-bit copy cannot be made from Inkling 2 yet: untick it. You can chat with the adapter instead.")
        elif key == "review":
            used = (D.gpu_stats() or [{}])[0].get("mem_used") or 0
            if used > 3000:
                bad.append(f"The GPU is busy ({used / 1024:.1f} GB in use). Stop the other job first.")
        return bad

    @on(Select.Changed)
    @on(RadioSet.Changed)
    @on(Checkbox.Changed)
    @on(Input.Changed)
    def changed(self, event=None):
        if self.is_mounted:
            self.show(keep_warning=False)

    def show(self, keep_warning=False):
        try:
            v = self.values()
        except Exception:
            return  # widgets still mounting
        key, title = self.PAGES[self.page]
        dots = Text()
        for i, (_, t) in enumerate(self.PAGES):
            done, here = i < self.page, i == self.page
            dots.append(f" {'✓' if done else i + 1} {t} ", style=f"bold {INK} on {ACCENT}" if here else GREEN if done else MUTED)
            if i < len(self.PAGES) - 1:
                dots.append("─", style=TRACK)
        self.query_one("#w-steps", Static).update(dots)
        self.query_one("#w-pages", ContentSwitcher).current = f"p-{key}"
        self.query_one("#back", Button).disabled = self.page == 0
        self.query_one("#next", Button).label = "Start (Ctrl+S)" if key == "review" else "Next (Ctrl+S)"
        if not keep_warning:
            self.query_one("#w-warn", Static).update("")

        if v["data"] and getattr(self, "_stats_for", None) != v["data"]:
            self._stats_for, self.stats = v["data"], data_stats(v["data"])
        st = self.stats if v["data"] else None
        info = Text("")
        if st:
            info = Text(f"{st['n']} examples, about {st['avg_chars'] / 4:.0f} tokens each on average.", style=GREEN if st["n"] else RED)
            notes = []
            if st["n"] < 50:
                notes.append(f"{st['n']} examples is very few: expect the model to memorise rather than learn. "
                             "A few hundred is a more realistic minimum.")
            if st["bad"]:
                notes.append(f"{st['bad']} lines could not be read and will be skipped.")
            if st["no_reply"]:
                notes.append(f"{st['no_reply']} examples do not end with an assistant reply, so they teach nothing.")
            try:
                ctx_now = int(v["ctx"])
            except ValueError:
                ctx_now = 2048
            if st["longest_tokens"] > ctx_now:
                notes.append(f"The longest example is about {st['longest_tokens']} tokens, over the context limit of "
                             f"{ctx_now}: its end will be cut off. Raise the limit on the Training page if it matters.")
            if is_inkling(v["model"]) and not modelenv.inkling_limits()["attention"]:
                notes.append(f"Inkling 2 Mini is estimated to need about 22 GB of GPU memory to train; this card has "
                             f"{modelenv.gpu_total_gb()} GB. Choose a smaller model.")
            elif is_inkling(v["model"]) and st["longest_tokens"] > modelenv.inkling_limits()["all"] - 150:
                top = modelenv.inkling_limits()["attention"]
                notes.append(f"Inkling 2 Mini fits shorter examples than other models on this card. With a longest "
                             f"example of about {st['longest_tokens']} tokens, only its attention layers will be trained "
                             f"(a lighter adapter)" + (f", and anything past {top} tokens is cut off." if st["longest_tokens"] > top else "."))
            if st["n"] < 10 and v["eval"] == "__split__":
                notes.append("Too few examples to set any aside; training without held-back data.")
            for n in notes:
                info.append("\n! " + n, style=YELLOW)
        elif not data_files():
            info = Text("No .jsonl files in data/ yet. Copy one to the server first:\n"
                        "scp my-data.jsonl train@<server>:qwen38/data/", style=YELLOW)
        self.query_one("#w-data-info", Static).update(info)

        d = Text(DEPTHS[v["depth"]][1])
        if st and st["n"]:
            size = model_size_b(v["model"])
            try:
                ctx = int(v["ctx"])
            except ValueError:
                ctx = 2048
            tokens = min(st["avg_chars"] / 4 + 25, ctx)
            n_train = st["n"] - (max(1, min(200, st["n"] // 10)) if v["eval"] == "__split__" and st["n"] >= 10 else 0)
            d.append("\n\nWith your data on this card:", style=MUTED)
            for dk, (label, _) in DEPTHS.items():
                epochs = {"quick": None, "standard": 2, "thorough": 3}[dk]
                total = 30 if epochs is None else -(-n_train // 8) * epochs
                est = fmt_est(estimate("train", size, examples=total * 8, tokens=tokens, past=learned(v["model"]),
                                       inkling=is_inkling(v["model"])))
                d.append(f"\n {'▸' if dk == v['depth'] else ' '} {label:<11}{total:>6} steps", style="bold" if dk == v["depth"] else MUTED)
                d.append(f"   {est}" if est else "", style=ACCENT if dk == v["depth"] else MUTED)
            past = learned(v["model"])
            d.append(f"\nBased on the speed of your run '{past[2]}' with this model."
                     if past and size else "\nRough figures, scaled from runs measured on this server; expect half to "
                     "double. The batch size is now picked automatically, which is usually faster than this."
                     if size else "\nNo time estimate: this model's name does not say how large it is.", style=MUTED)
        self.query_one("#w-depth-info", Static).update(d)
        self.query_one("#w-gguf-types").parent.display = v["gguf"]
        free = shutil.disk_usage(ROOT).free / 1024 ** 3
        self.query_one("#w-after-info", Static).update(Text(
            f"{free:.0f} GB free on the server. The merged model is temporary unless you keep it "
            "(51 GB for the 27B model, 14 GB for a 7B one)."
            + ("\nInkling 2 Mini: merging uses the GPU and writes 53 GB, and making a GGUF needs about 120 GB free "
               "while it runs. Its checks are slow: it answers at about 6 tokens per second here."
               if is_inkling(v["model"]) else "")
            + ("" if v["gguf"] or v["bnb4"] or v["keep"] else "\nNothing ticked below the pause: you get the adapter only."),
            style=MUTED))

        if key == "review" and st:
            self.plan = build_plan(v, st)
            r = Text()
            r.append(f"Project {v['name']}", style="bold")
            r.append(f"  ·  {v['model']}\n\n", style=MUTED)
            if self.plan["split"]:
                r.append(f"First, {v['data']} is split into {self.plan['split']['train']} and "
                         f"{self.plan['split']['eval']}.\n\n", style=MUTED)
            for i, s in enumerate(self.plan["steps"], 1):
                r.append(f"{i}. {s['title']}", style="bold")
                r.append(f"   {fmt_est(s.get('est'))}\n" if s.get("est") else "\n", style=ACCENT)
                r.append(f"   $ {step_command(s)}\n", style=MUTED)
            ests = [s["est"] for s in self.plan["steps"] if s.get("est")]
            if ests:
                r.append(f"\nAll together: {fmt_est(sum(ests))}", style="bold")
                r.append("  (a rough estimate; expect half to double)" + ("  plus however long you pause"
                         if any(s["kind"] == "pause" for s in self.plan["steps"]) else "") + "\n", style=MUTED)
            r.append("\nStart runs these in order. You can close the menu; press w later to see progress.", style=MUTED)
            self.query_one("#w-review", Static).update(r)

    def action_next(self):
        v = self.values()
        bad = self.problems(v)
        if bad:
            self.query_one("#w-warn", Static).update(Text("\n".join("✕ " + b for b in bad), style=RED))
            return
        if self.PAGES[self.page][0] == "review":
            return self.dismiss(self.plan)
        self.page += 1
        self.show()
        self.focus_page()

    def action_back(self):
        if self.page:
            self.page -= 1
            self.show()
            self.focus_page()

    def focus_page(self):
        key = self.PAGES[self.page][0]
        first = {"name": "#w-name", "data": "#w-data", "model": "#w-model", "depth": "#w-depth",
                 "after": "#w-compare", "review": "#p-review"}[key]
        self.query_one(first).focus()

    def action_cancel(self):
        self.dismiss(None)

    @on(Button.Pressed)
    def pressed(self, event):
        {"next": self.action_next, "back": self.action_back, "cancel": self.action_cancel}[event.button.id]()

    @on(Input.Submitted)
    def submitted(self):
        self.action_next()


class PipelineScreen(ModalScreen[str]):
    """Live checklist for a walkthrough started by the wizard."""

    BINDINGS = [Binding("escape,q", "close", "Close"), Binding("r", "resume", "Continue"), Binding("x", "stop", "Stop"),
                Binding("c", "act('chat')", "Chat"), Binding("l", "act('log')", "Log"), Binding("n", "act('new')", "New"),
                Binding("d", "discard", "Discard")]

    def __init__(self, name):
        super().__init__()
        self.pipe_name, self.plan = name, None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            yield Label("", id="pl-title", classes="dialog-title")
            with VerticalScroll(classes="dialog-scroll"):
                yield Static("", id="pl-body")
            yield Label("", id="pl-hint", classes="hint")

    def on_mount(self):
        self.reload()
        self.set_interval(2, self.reload)

    def reload(self):
        import json
        plan = self.plan = read_pipeline(PIPES / f"{self.pipe_name}.json")
        if not plan:
            return self.dismiss(None)
        state, name = plan.get("state"), plan["name"]
        label = {"running": "running", "paused": "paused for you", "finished": "finished", "failed": "failed",
                 "stopped": "stopped", "new": "starting"}.get(state, state)
        self.query_one("#pl-title", Label).update(f"Walkthrough '{name}'  ·  {label}")
        body = Text()
        for i, s in enumerate(plan["steps"], 1):
            icon, color = STEP_ICON.get(s.get("state"), ("○", MUTED))
            body.append(f" {icon} ", style=f"bold {color}")
            body.append(f"{i}. {s['title']}", style="bold" if s.get("state") == "running" else "" if s.get("state") == "finished" else MUTED)
            if s.get("state") == "running" and s["kind"] in FORMS:
                st = D.read_status(D.RUNS / s["name"]) or {}
                if st.get("kind", "train") == "train" and st.get("max_steps"):
                    frac, extra = (st.get("step") or 0) / st["max_steps"], f" step {st.get('step') or 0}/{st['max_steps']}"
                else:
                    frac, extra = st.get("progress") or 0, f" {st.get('phase') or st.get('state') or 'starting'}"
                body.append("   ")
                body.append_text(meter(frac, 16))
                body.append(extra, style=MUTED)
            elif s.get("started") and s.get("finished") and s["kind"] != "pause":
                body.append(f"   {fmt_dur(s['finished'] - s['started'])}", style=MUTED)
            elif s.get("est") and s.get("state") in ("pending", "running"):
                body.append(f"   {fmt_est(s['est'])}", style=MUTED)
            if s.get("note") and s.get("state") != "finished":
                body.append(f"\n      {s['note']}", style=RED if s.get("state") == "failed" else MUTED)
            body.append("\n")

        try:
            cmp = json.loads((D.RUNS / name / "compare.json").read_text())
        except (OSError, ValueError):
            cmp = None
        if cmp and cmp.get("score") and cmp["score"]["n"] > len(cmp["items"]):
            sc = cmp["score"]
            body.append(f"\nScore on {sc['n']} examples", style=f"bold {ACCENT}")
            body.append(f"   exact match {sc['base']['exact']:.0%} before, {sc['tuned']['exact']:.0%} after"
                        f"  ·  word overlap {sc['base']['overlap']:.0%} before, {sc['tuned']['overlap']:.0%} after\n")
        jd = ((cmp or {}).get("score") or {}).get("judge")
        if jd and jd.get("base") is not None and jd.get("tuned") is not None:
            body.append("\nGraded by a model", style=f"bold {ACCENT}")
            body.append(f"   {jd['base']:.1f} of 5 before, {jd['tuned']:.1f} of 5 after\n")
        try:
            rf = json.loads((D.RUNS / name / "refusals.json").read_text())
            body.append("\nRefusals", style=f"bold {ACCENT}")
            body.append(f"   {rf['base']} of {rf['prompts']} test prompts before training, {rf['tuned']} after\n")
        except (OSError, ValueError, KeyError):
            pass
        if cmp:
            body.append("\nBefore and after", style=f"bold {ACCENT}")
            body.append("  ·  questions from " + ("held-back data the model never saw" if cmp.get("held_out")
                                                  else "the training data (so 'after' may just be memory)") + "\n", style=MUTED)
            cut = lambda t: " ".join(str(t).split())[:230]
            for it in cmp["items"]:
                body.append(f"\n Q  {cut(it['prompt'])}\n", style="bold")
                body.append(" wanted  ", style=MUTED); body.append(cut(it["expected"]) + "\n")
                body.append(" before  ", style=MUTED); body.append(cut(it["base"]) + "\n")
                body.append(" after   ", style=GREEN); body.append(cut(it["tuned"]) + "\n")

        if state == "finished":
            body.append("\nResults\n", style=f"bold {ACCENT}")
            body.append(f" runs/{name}/lora/  ", style="bold"); body.append("the adapter\n", style=MUTED)
            for m in D.list_models():
                if m["name"].startswith(name + "-"):
                    files = "  " + ", ".join(m.get("files") or []) if m["type"] == "GGUF" else ""
                    body.append(f" models/{m['name']}/  ", style="bold")
                    body.append(f"{m['type']}, {fmt_bytes(m['bytes'])}{files}\n", style=MUTED)
        self.query_one("#pl-body", Static).update(body)
        hint = {"running": "x stop · l log of the current step · Esc close (it keeps running)",
                "paused": "c chat with the result · r continue with the remaining steps · d discard the rest · Esc close",
                "failed": "l log of the failed step · r try again from that step · d discard · n new walkthrough · Esc close",
                "stopped": "r continue from where it stopped · d discard · n new walkthrough · Esc close",
                "finished": "c chat with the result · n start a new walkthrough · Esc close"}.get(state, "Esc close")
        self.query_one("#pl-hint", Label).update(hint)

    def current_step(self):
        steps = (self.plan or {}).get("steps") or []
        return next((s for s in steps if s.get("state") in ("running", "failed", "stopped")), None)

    def action_close(self):
        self.dismiss(None)

    def action_act(self, what):
        state = (self.plan or {}).get("state")
        if what == "new" and state in ("running", "new"):
            return self.app.notify("This walkthrough is still running. Stop it first (x).", severity="warning", markup=False)
        if what == "log":
            s = self.current_step()
            return self.dismiss("log:" + (s["name"] if s and s["kind"] in FORMS else self.pipe_name + "-pipeline"))
        self.dismiss(what)

    def action_discard(self):
        """Forget this walkthrough's record; the runs and models it made stay."""
        if (self.plan or {}).get("state") in ("running", "new"):
            return self.app.notify("Stop it first (x).", severity="warning", markup=False)
        (PIPES / f"{self.pipe_name}.json").unlink(missing_ok=True)
        self.dismiss(None)

    def action_resume(self):
        if (self.plan or {}).get("state") in ("paused", "failed", "stopped"):
            self.app.start_pipeline(self.pipe_name)
            self.reload()

    def action_stop(self):
        plan = self.plan or {}
        if plan.get("state") != "running":
            return

        def done(ok):
            if not ok:
                return
            s = self.current_step()
            try:
                os.kill(plan["pid"], signal.SIGTERM)
            except (OSError, KeyError, TypeError):
                pass
            if s and s["kind"] in FORMS and s["name"] in tmux_sessions():
                subprocess.run(["tmux", "send-keys", "-t", f"={s['name']}:", "C-c"], capture_output=True)
                self.app.stopping[s["name"]] = time.time()
            self.reload()
        self.app.push_screen(Confirm(f"Stop walkthrough '{plan['name']}'?",
                                     "The current step stops cleanly and the rest do not run. "
                                     "You can continue later from where it stopped.", yes="Stop", danger=True), done)


class Settings(ModalScreen[None]):
    """Notifications when a job ends, and starting the dashboard after a reboot."""

    BINDINGS = [Binding("escape", "close", "Close")]

    def compose(self) -> ComposeResult:
        import notify
        cfg = notify.config()
        with Vertical(classes="dialog form"):
            yield Label("Settings", classes="dialog-title")
            yield Static("Get a message when a job or walkthrough ends. Paste the address of an ntfy topic "
                         "(https://ntfy.sh/a-name-only-you-know, free app for phone and desktop) or of a webhook. "
                         "Only the job's name, state and duration are sent.", classes="w-text")
            with Horizontal(classes="row"):
                yield Label("Send to", classes="lbl")
                yield Input(cfg.get("url", ""), id="s-url", compact=True, placeholder="https://ntfy.sh/…  (empty = off)")
            yield Checkbox("This is a webhook that expects JSON (Slack, Discord, Teams), not ntfy",
                           bool(cfg.get("json")), id="s-json", compact=True)
            yield Checkbox("Start the dashboard by itself when the server boots", self.boot_installed(),
                           id="s-boot", compact=True)
            yield Checkbox("After a reboot, also continue the jobs that were running (needs the line above)",
                           not (ROOT / ".no-resume").exists(), id="s-resume", compact=True)
            yield Static("", id="s-msg")
            with Horizontal(classes="buttons"):
                yield Button("Save", id="save", variant="primary")
                yield Button("Save and send a test", id="test")
                yield Button("Close (Esc)", id="close")

    @staticmethod
    def boot_installed():
        try:
            out = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=10).stdout
            return str(ROOT / "scripts" / "boot.sh") in out
        except (OSError, subprocess.SubprocessError):
            return False

    def save(self, test=False):
        url = self.query_one("#s-url", Input).value.strip()
        msgs = []
        if url:
            cmd = ["python3", "src/notify.py", "set", url] + (["--json"] if self.query_one("#s-json", Checkbox).value else [])
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            if r.returncode:
                return self.say((r.stderr or r.stdout).strip(), RED)
            msgs.append("Notifications are on.")
            if test:
                r = subprocess.run(["python3", "src/notify.py", "test"], capture_output=True, text=True, cwd=ROOT)
                msgs.append("Test sent; check your phone." if r.returncode == 0 else (r.stderr or r.stdout).strip())
        else:
            subprocess.run(["python3", "src/notify.py", "off"], capture_output=True, cwd=ROOT)
            msgs.append("Notifications are off.")
        if self.query_one("#s-resume", Checkbox).value:
            (ROOT / ".no-resume").unlink(missing_ok=True)
        else:
            (ROOT / ".no-resume").touch()
        want = self.query_one("#s-boot", Checkbox).value
        if want != self.boot_installed():
            r = subprocess.run([str(ROOT / "scripts" / "boot.sh"), "install" if want else "remove"], capture_output=True, text=True)
            msgs.append((r.stdout or r.stderr).strip().capitalize() + ".")
        self.say("  ".join(msgs), GREEN)

    def say(self, text, color):
        self.query_one("#s-msg", Static).update(Text(text, style=color))

    @on(Button.Pressed)
    def pressed(self, event):
        if event.button.id == "close":
            return self.dismiss(None)
        self.save(test=event.button.id == "test")

    def action_close(self):
        self.dismiss(None)


def compare_table():
    """Training runs side by side: settings, where the loss ended, and the score if there is one."""
    runs = D.compare_runs()
    if not runs:
        return Text("No training runs yet.", style=MUTED)
    t = Table(box=None, padding=(0, 2), header_style=f"bold {MUTED}")
    for col, just in (("Run", "left"), ("State", "left"), ("Model", "left"), ("LR", "right"), ("Rank", "right"),
                      ("Batch", "right"), ("Steps", "right"), ("Loss", "right"), ("Best eval", "right"),
                      ("Exact", "right"), ("Overlap", "right"), ("Time", "right")):
        t.add_column(col, justify=just, no_wrap=True)
    best_eval = min((r["eval_loss"] for r in runs if r["eval_loss"] is not None), default=None)
    best_exact = max((r["score"]["tuned"]["exact"] for r in runs if r.get("score")), default=None)
    pc = lambda v: "-" if v is None else f"{v:.0%}"
    for r in runs:
        sc = (r.get("score") or {}).get("tuned") or {}
        ev = "-" if r["eval_loss"] is None else f"{r['eval_loss']:.4f}" + (f" @{r['best_step']}" if r.get("best_step") else "")
        t.add_row(r["name"], Text(r["state"] or "", style=STATES.get(r["state"], ("", "", MUTED))[2]),
                  (r["model"] or "").rsplit("/", 1)[-1][:28], str(r["lr"]), str(r["rank"]), r["batch"],
                  f"{r['step']}/{r['max_steps']}" if r["max_steps"] else str(r["step"]),
                  "-" if r["loss"] is None else f"{r['loss']:.4f}",
                  Text(ev, style=f"bold {GREEN}" if r["eval_loss"] is not None and r["eval_loss"] == best_eval else ""),
                  Text(pc(sc.get("exact")), style=f"bold {GREEN}" if sc and sc.get("exact") == best_exact else ""),
                  pc(sc.get("overlap")), fmt_dur(r["seconds"]))
    note = Text("\nLoss: average of the last 20 steps. Best eval: lowest loss on held-back data and its step. "
                "Exact / Overlap: score after training, from the before/after check (walkthrough, or "
                "./graft compare --score 100). The best value in a column is green.", style=MUTED)
    return Group(t, note)


class CompareScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape,q,v", "close", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog full"):
            yield Label("Training runs compared", classes="dialog-title")
            with VerticalScroll():
                yield Static(compare_table())
            yield Label("Esc close · the dashboard's Compare tab overlays the loss curves", classes="hint")

    def action_close(self):
        self.dismiss(None)


def answers_text(name):
    """Sample answers at each checkpoint plus the before/after check of a run, as plain text."""
    import json
    out = []
    try:
        cmp = json.loads((D.RUNS / name / "compare.json").read_text())
    except (OSError, ValueError):
        cmp = None
    cut = lambda t: " ".join(str(t).split())[:300]
    if cmp and cmp.get("score"):
        sc = cmp["score"]
        out.append(f"Score on {sc['n']} {'held-back' if cmp.get('held_out') else 'training'} examples\n"
                   f"  exact match   {sc['base']['exact']:.0%} before  ->  {sc['tuned']['exact']:.0%} after\n"
                   f"  word overlap  {sc['base']['overlap']:.0%} before  ->  {sc['tuned']['overlap']:.0%} after\n")
        jd = sc.get("judge")
        if jd and jd.get("base") is not None and jd.get("tuned") is not None:
            out.append(f"  graded by a model  {jd['base']:.1f} of 5 before  ->  {jd['tuned']:.1f} of 5 after"
                       f"   (judge: {str(jd.get('by', '')).rsplit('/', 1)[-1]})\n")
    try:
        rf = json.loads((D.RUNS / name / "refusals.json").read_text())
        out.append(f"Refusals on {rf['prompts']} test prompts: {rf['base']} before training, {rf['tuned']} after\n"
                   "  (keyword count, as in the abliteration search; a model that answers nonsense also scores 0)\n")
    except (OSError, ValueError, KeyError):
        pass
    steps = D.read_samples(D.RUNS / name)
    if steps:
        out.append("The same questions at each checkpoint")
        for i, first in enumerate(steps[0]["items"]):
            out.append(f"\nQ  {cut(first['prompt'])}\n   wanted      {cut(first['expected'])}")
            for srow in steps:
                if i < len(srow["items"]):
                    out.append(f"   step {srow['step']:<6} {cut(srow['items'][i]['answer'])}")
    if cmp:
        out.append("\nUntouched model against the trained adapter")
        for it in cmp["items"]:
            out.append(f"\nQ  {cut(it['prompt'])}\n   wanted  {cut(it['expected'])}\n   before  {cut(it['base'])}\n"
                       f"   after   {cut(it['tuned'])}")
    return "\n".join(out) or ("Nothing yet. Sample answers are written at each checkpoint; a score comes from the "
                              "walkthrough's before/after check or ./graft compare --run " + name + " --data <file> --score 100.")

HELP = """\
Start here
  w        guided walkthrough: data, model, training, a before/after
           check, then merge and GGUF, run for you step by step.
           Press w again any time to see where it stands.

Runs tab
  n        new job (train, merge, quantize, abliterate)
  Enter/l  full log of the selected run
  s        stop the selected run (clean stop, can be resumed)
  r        resume a stopped training run, or run a stopped/failed job again
  t        new training run with the same settings as the selected one
  m        merge the selected run's adapter into a 16-bit model
  c        chat: side by side (base, checkpoints and adapter answer the
           same question), or with one of them alone
  a        attach to the run's tmux session (Ctrl-b d to come back)
  d        delete the selected run (its checkpoints and log)

  o        answers: what the model said at each checkpoint, and its score
  v        compare all training runs (settings, loss, score)

In a job form
  Ctrl+S   start now          Ctrl+E   add to the queue (runs when the
           machine is free; several learning rates or ranks = a sweep)

Models tab
  z        quantize the selected 16-bit model (GGUF or 4-bit)
  b        abliterate the selected 16-bit model
  t        train on the selected 4-bit model
  c        chat with the selected 4-bit model or GGUF file, or a stock one
  p        serve the selected GGUF model as an OpenAI-compatible API
           (press p again to see its address or stop it)
  d        delete the selected model

Data tab
  t        train on the selected file
  k        write a cleaned copy (or convert a CSV / JSON file to JSONL)
  d        delete the selected file

Anywhere
  1 / 2 / 3  Runs / Models / Data   Tab    move between panes
  ,          settings: notifications, start on boot
  ?          this help              q      quit (jobs keep running)

Jobs run in tmux on the server, so closing this screen or losing the
connection never stops them. The web dashboard shows the same runs.
"""


# ---------------------------------------------------------------- main app

class TrainTUI(App):
    TITLE = "Graft"
    CSS = """
    Screen { background: $background; }
    #sys { height: 1; background: $panel; }
    TabbedContent { height: 1fr; }
    Tabs { background: $background; }
    TabPane { padding: 0; }
    .panel { border: round $surface-lighten-2; border-title-color: $text-muted; border-subtitle-color: $text-muted;
             background: $background; padding: 0 1; }
    .panel:focus-within, .panel:focus { border: round $primary; border-title-color: $primary; }
    #runs-panel { width: 69; padding: 0; }
    #models-panel { height: 1fr; padding: 0; }
    DataTable { background: $background; height: 1fr; scrollbar-size-vertical: 1; overflow-x: hidden; }
    DataTable > .datatable--header { background: $background; color: $text-muted; text-style: bold; }
    DataTable > .datatable--cursor { background: $surface-lighten-1; }
    DataTable:focus > .datatable--cursor { background: $primary 28%; }
    DataTable > .datatable--hover { background: $surface; }
    #right { width: 1fr; }
    #detail { height: auto; max-height: 60%; padding: 1 2; }
    #chart { height: 5; }
    #spark { height: 3; }
    Sparkline > .sparkline--max-color { color: $primary; }
    Sparkline > .sparkline--min-color { color: $accent; }
    #log { height: 1fr; min-height: 5; scrollbar-size-vertical: 1; overflow-x: hidden; color: $text-muted; }
    #model-detail { height: auto; padding: 0 2; }
    #data-panel { width: 62; padding: 0; }
    #data-scroll { width: 1fr; padding: 1 2; }
    #s-msg { height: auto; margin-top: 1; }
    .dialog.form Checkbox { background: $surface; border: none; padding: 0; height: 1; width: 1fr; }
    Footer { background: $panel; }
    .dialog { max-width: 96%; width: 80; height: auto; max-height: 90%; padding: 1 2; background: $surface;
              border: round $primary; }
    .dialog.wide { width: 110; }
    .dialog.full { width: 96%; height: 94%; max-height: 94%; }
    #full-log { height: 1fr; border: none; background: $surface; }
    .dialog.form { width: 104; }
    .dialog.wizard { height: auto; }
    #w-steps { height: 1; margin-bottom: 1; }
    #w-pages { height: auto; min-height: 12; }
    #w-pages > Vertical, #w-pages > VerticalScroll { height: auto; max-height: 24; }
    .w-text { margin-bottom: 1; }
    .w-info { color: $text-muted; padding: 0 0 0 22; margin-bottom: 1; height: auto; }
    #w-depth { border: none; background: $surface; padding: 0; margin-bottom: 1; height: auto; width: 1fr; }
    .wizard Checkbox { background: $surface; border: none; padding: 0; height: 1; width: 1fr; }
    .dialog-title { text-style: bold; color: $primary; margin-bottom: 1; }
    .dialog-body { margin-bottom: 1; }
    .dialog-scroll { height: auto; max-height: 30; }
    .dialog OptionList { background: $surface; border: none; padding: 0; height: auto; max-height: 20; }
    .dialog OptionList > .option-list--option-highlighted { background: $primary 28%; text-style: bold; }
    .row { height: auto; min-height: 1; }
    .row Input, .row Select { width: 46; }
    .row .sw { width: 46; }
    .lbl { width: 22; padding: 0 1 0 0; color: $text-muted; }
    .help { padding: 0 0 0 2; color: $text-disabled; width: 1fr; }
    .form-body { height: auto; max-height: 50vh; }
    .hint { color: $text-disabled; margin-top: 1; }
    .buttons { height: auto; margin-top: 1; }
    .buttons Button { margin-right: 2; height: 1; min-width: 14; border: none; }
    #preview { margin-top: 1; padding: 0 1; background: $background; }
    #est { height: auto; padding: 0 1; }
    #warn { height: auto; }
    ModalScreen { align: center middle; background: $background 70%; }
    """
    BINDINGS = [
        Binding("w", "wizard", "Guided"),
        Binding("n", "new", "New job"),
        Binding("l", "log", "Log", show=False),
        Binding("s", "stop", "Stop"),
        Binding("r", "resume", "Resume"),
        Binding("t", "train_like", "Train"),
        Binding("m", "merge", "Merge"),
        Binding("z", "quantize", "Quantize"),
        Binding("b", "abliterate", "Abliterate"),
        Binding("c", "chat", "Chat"),
        Binding("p", "serve", "Serve"),
        Binding("o", "answers", "Answers"),
        Binding("v", "compare", "Compare"),
        Binding("a", "attach", "Attach", show=False),
        Binding("k", "clean", "Clean data", show=False),
        Binding("d", "delete", "Delete"),
        Binding("comma", "settings", "Settings", key_display=","),
        Binding("1", "tab('tab-runs')", "Runs", show=False),
        Binding("2", "tab('tab-models')", "Models", show=False),
        Binding("3", "tab('tab-data')", "Data", show=False),
        Binding("question_mark", "help", "Help"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self):
        super().__init__()
        self.runs, self.models = [], []
        self.selected = None          # run name
        self.selected_model = None
        self.pending = {}             # name -> (kind, launch time): started, no status file yet
        self.metrics = {}             # name -> {"started":, "offset":, "rows":}
        self.stopping = {}            # name -> when stop was requested
        self.data_list, self.selected_data = [], None
        self.reports = {}             # data file -> (mtime, report)
        self.snapshot_extra = {}

    # ---------- layout ----------
    def compose(self) -> ComposeResult:
        yield Static("", id="sys")
        with TabbedContent(initial="tab-runs"):
            with TabPane("1 Runs", id="tab-runs"):
                with Horizontal():
                    with Vertical(id="runs-panel", classes="panel"):
                        yield DataTable(id="runs-table", cursor_type="row", cursor_foreground_priority="renderable")
                    with Vertical(id="right"):
                        yield Static("", id="detail", classes="panel")
                        with Vertical(id="chart", classes="panel"):
                            yield Sparkline([], id="spark")
                        yield RichLog(id="log", classes="panel", wrap=False, max_lines=400)
            with TabPane("2 Models", id="tab-models"):
                with Vertical():
                    with Vertical(id="models-panel", classes="panel"):
                        yield DataTable(id="models-table", cursor_type="row", cursor_foreground_priority="renderable")
                    yield Static("", id="model-detail", classes="panel")
            with TabPane("3 Data", id="tab-data"):
                with Horizontal():
                    with Vertical(id="data-panel", classes="panel"):
                        yield DataTable(id="data-table", cursor_type="row", cursor_foreground_priority="renderable")
                    with VerticalScroll(id="data-scroll", classes="panel"):
                        yield Static("", id="data-detail")
        yield Footer()

    def on_mount(self):
        t = self.query_one("#runs-table", DataTable)
        for key, label, width in (("name", "Name", 22), ("kind", "Kind", 10), ("state", "State", 10), ("progress", "Progress", 15)):
            t.add_column(label, key=key, width=width)
        self.theme = "tokyo-night"
        for wid, title in (("#runs-panel", "Runs"), ("#detail", "Details"), ("#log", "Log"),
                           ("#models-panel", "Models"), ("#model-detail", "Actions")):
            self.query_one(wid).border_title = title
        self.query_one("#chart").display = False
        m = self.query_one("#models-table", DataTable)
        for key, label, width in (("name", "Name", 26), ("type", "Type", 8), ("size", "Size", 9),
                                  ("made", "Made by", 11), ("src", "From", 40)):
            m.add_column(label, key=key, width=width)
        dt = self.query_one("#data-table", DataTable)
        for key, label, width in (("name", "File", 36), ("size", "Size", 9), ("changed", "Changed", 9)):
            dt.add_column(label, key=key, width=width)
        self.query_one("#data-panel").border_title = "Files in data/"
        self.query_one("#data-scroll").border_title = "Check"
        self.refresh_data()
        self.set_interval(2.0, self.refresh_data)
        t.focus()

    # ---------- data ----------
    @work(thread=True, exclusive=True, group="refresh")
    def refresh_data(self):
        runs, models, gpu, sessions = all_runs(), D.list_models(), D.gpu_stats(), tmux_sessions()
        self.data_list, self.queue = D.list_data(), Q.items()
        disk = shutil.disk_usage(ROOT)
        ram = {}
        try:
            for line in open("/proc/meminfo"):
                k, v = line.split(":", 1)
                ram[k] = int(v.split()[0]) * 1024
        except OSError:
            pass
        extra = {}
        name = self.selected
        if name:
            st = next((r for r in runs if r["name"] == name), None)
            if st:
                cache = self.metrics.get(name)
                if not cache or cache["started"] != st.get("started"):
                    cache = self.metrics[name] = {"started": st.get("started"), "offset": 0, "rows": []}
                rows, offset, reset = D.read_metrics(D.RUNS / name, cache["offset"])
                cache["rows"] = rows if reset else cache["rows"] + rows
                cache["offset"] = offset
                extra["trials"] = None
                if st.get("kind") == "abliterate":
                    try:
                        import json
                        extra["trials"] = json.loads((D.RUNS / name / "trials.json").read_text())
                    except (OSError, ValueError):
                        pass
            extra["log"] = D.tail_log(name, 60)
        self.call_from_thread(self.apply, runs, models, gpu, sessions, disk, ram, extra)

    def apply(self, runs, models, gpu, sessions, disk, ram, extra):
        # runs that were just launched and have not written a status file yet
        now = time.time()
        known = {r["name"]: r for r in runs}
        for name, (kind, t0) in list(self.pending.items()):
            st = known.get(name)
            if st and st.get("started", 0) >= t0 - 2:
                del self.pending[name]
            elif name not in sessions and now - t0 > 3:
                del self.pending[name]
                self.push_screen(Message(f"'{name}' did not start", D.tail_log(name, 40) or "No log was written."))
            elif not st:
                runs = [{"name": name, "kind": kind, "state": "starting", "started": t0, "updated": now,
                         "heartbeat_age": 0, "args": {}}] + runs
        # jobs waiting in the queue show up as rows of their own, in the order they will run
        waiting = [{"name": j["name"], "kind": j["kind"], "state": "queued", "started": j.get("added", now),
                    "updated": now, "heartbeat_age": 0, "args": {}, "queue_pos": i, "queue_args": j.get("args") or []}
                   for i, j in enumerate(getattr(self, "queue", []), 1)]
        taken = {j["name"] for j in waiting}
        runs = [r for r in runs if r["name"] not in taken or r.get("state") in ACTIVE]
        live = {r["name"] for r in runs}
        runs = [r for r in runs if r.get("state") in ACTIVE or r.get("state") == "starting"] \
            + [w for w in waiting if w["name"] not in live] \
            + [r for r in runs if r.get("state") not in ACTIVE and r.get("state") != "starting"]
        self.runs, self.models, self.sessions, self.snapshot_extra = runs, models, sessions, extra
        # A Ctrl-C can get swallowed (e.g. while the first step is compiling). If a run is still
        # going 12 s after a stop request, send SIGTERM, which the scripts also treat as a clean stop.
        for name, t0 in list(self.stopping.items()):
            st = known.get(name)
            if not st or st.get("state") not in ACTIVE:
                del self.stopping[name]
            elif now - t0 > 12:
                del self.stopping[name]
                try:
                    os.kill(st["pid"], signal.SIGTERM)
                    self.notify(f"'{name}' did not react to Ctrl-C; sent a stop signal.", markup=False)
                except (OSError, KeyError, TypeError):
                    pass

        g = gpu[0] if gpu else None
        active = sum(r.get("state") in ACTIVE or r.get("state") == "starting" for r in runs)
        bar = Text()
        bar.append(" ◆ GRAFT ", style=f"bold {INK} on {ACCENT}")

        def stat(label, frac=None, value="", color=None):
            bar.append(f"   {label} ", style=MUTED)
            if frac is not None:
                bar.append_text(meter(frac, 6, color or level(frac)))
                bar.append(" ")
            bar.append(value)
        if g:
            util, mem = g["util"] / 100, g["mem_used"] / max(g["mem_total"], 1)
            stat("GPU", util, f"{g['util']:.0f}%", ACCENT)
            stat("VRAM", mem, f"{g['mem_used'] / 1024:.1f}/{g['mem_total'] / 1024:.0f} GB")
            bar.append(f"   {g['temp']:.0f}°C", style=RED if g["temp"] >= 85 else "")
            bar.append(f"  {g['power']:.0f} W", style=MUTED)
        else:
            bar.append("   GPU unavailable", style=RED)
        if ram.get("MemTotal"):
            used = ram["MemTotal"] - ram.get("MemAvailable", 0)
            stat("RAM", used / ram["MemTotal"], f"{used / 1024 ** 3:.0f}/{ram['MemTotal'] / 1024 ** 3:.0f} GB")
        stat("Disk", disk.used / disk.total, f"{disk.free / 1024 ** 3:.0f} GB free")
        right = Text()
        srv = serving()
        if srv:
            right.append(f"serving {srv['model'].split('/')[1] if '/' in srv['model'] else srv['model']} :{srv['port']}   ",
                         style=CYAN)
        pipe = latest_pipeline()
        if pipe and pipe.get("state") in ("running", "paused", "failed", "stopped"):
            done_n = sum(s.get("state") == "finished" for s in pipe["steps"])
            word = {"running": "", "paused": " paused", "failed": " failed", "stopped": " stopped"}[pipe["state"]]
            right.append(f"w {pipe['name']} {done_n}/{len(pipe['steps'])}{word}   ",
                         style=ACCENT if pipe["state"] == "running" else YELLOW)
        right.append(f"● {active} job{'s' if active != 1 else ''} running " if active else "○ idle ",
                     style=f"bold {GREEN}" if active else MUTED)
        top = Table.grid(expand=True)
        top.add_column(no_wrap=True)
        top.add_column(justify="right", no_wrap=True)
        top.add_row(bar, right)
        self.query_one("#sys", Static).update(top)

        self.fill_runs()
        self.fill_models()
        self.fill_data()
        self.show_detail()

    def state_cell(self, st):
        icon, label, style = STATES.get(st.get("state"), ("?", str(st.get("state")), ""))
        return Text(f"{icon} {label}", style=style)

    def progress_cell(self, st):
        state = st.get("state")
        if state == "queued":
            return Text(f"#{st['queue_pos']} in line", style=MUTED)
        color = GREEN if state == "finished" else MUTED if state in ("stopped", "failed", "died") else ACCENT
        if st.get("kind", "train") == "train":
            step, mx = st.get("step") or 0, st.get("max_steps")
            if not mx:
                return Text(str(step) if step else "")
            return meter(step / mx, 7, color) + Text(f" {step}/{mx}", style=MUTED)
        p = st.get("progress")
        return Text("") if p is None else meter(p, 7, color) + Text(f" {p * 100:.0f}%", style=MUTED)

    def fill_table(self, table, keys, rows, selected):
        """Update cells in place when the rows are the same, so the cursor and scroll stay put."""
        current = [k.value for k in table.rows]
        if current == keys:
            for key, cells in zip(keys, rows):
                for col, value in cells.items():
                    table.update_cell(key, col, value)
            return selected if selected in keys else (keys[0] if keys else None)
        self._filling = True
        table.clear()
        for key, cells in zip(keys, rows):
            table.add_row(*cells.values(), key=key)
        selected = selected if selected in keys else (keys[0] if keys else None)
        if selected:
            table.move_cursor(row=keys.index(selected))
        self._filling = False
        return selected

    def fill_runs(self):
        rows = [{"name": r["name"], "kind": Text(r.get("kind", "train"), style=KIND_STYLE.get(r.get("kind", "train"), "")),
                 "state": self.state_cell(r),
                 "progress": self.progress_cell(r)} for r in self.runs]
        self.selected = self.fill_table(self.query_one("#runs-table", DataTable),
                                        [r["name"] for r in self.runs], rows, self.selected)

    def fill_models(self):
        rows = [{"name": m["name"], "type": m["type"], "size": fmt_bytes(m["bytes"]), "made": m.get("made_by") or "",
                 "src": m.get("source") or ""} for m in self.models]
        self.selected_model = self.fill_table(self.query_one("#models-table", DataTable),
                                              [m["name"] for m in self.models], rows, self.selected_model)
        m = self.model()
        hint = "No models yet. Merge, quantize and abliterate jobs put their results in models/."
        if m:
            hint = {"16-bit": "16-bit model: z quantize · b abliterate · d delete",
                    "4-bit": "4-bit model: t train on it · c chat · d delete",
                    "GGUF": "GGUF: " + ", ".join(m["files"]) + f"  in models/{m['name']}/ · c chat with it · p serve as an API · d delete",
                    }.get(m["type"], "Incomplete (job still running or failed) · d delete")
            if inkling_format(m["name"]):
                hint = "Inkling 2 model: t train on it · c chat · z make a GGUF · b abliterate further · d delete"
        self.query_one("#model-detail", Static).update(hint)

    def fill_data(self):
        now = time.time()
        rows = [{"name": Text(f["name"], style="" if f["trainable"] else MUTED),
                 "size": fmt_bytes(f["bytes"]) if f["bytes"] >= 1024 ** 2 else f"{max(1, f['bytes'] // 1024)} KB",
                 "changed": fmt_ago(now - f["modified"]).replace(" ago", "")} for f in self.data_list]
        self.selected_data = self.fill_table(self.query_one("#data-table", DataTable),
                                             [f["name"] for f in self.data_list], rows, self.selected_data)
        self.show_data()

    def show_data(self):
        box = self.query_one("#data-detail", Static)
        f = next((x for x in self.data_list if x["name"] == self.selected_data), None)
        if not f:
            return box.update(Text("No files in data/ yet.\n\nAdd one from the web dashboard (Data files tab), or copy it "
                                   "to the server:  scp my-data.jsonl train@<server>:qwen38/data/\n\n"
                                   "JSONL, CSV, TSV and JSON are understood; press k on a CSV or JSON file to convert it.",
                                   style=MUTED))
        cached = self.reports.get(f["name"])
        if not cached or cached[0] != f["modified"]:
            self.reports[f["name"]] = (f["modified"], None)
            self.load_report(f["name"], f["modified"])
            return box.update(Text("Checking…", style=MUTED))
        rep = cached[1]
        if rep is None:
            return
        if rep.get("error"):
            return box.update(Text(rep["error"], style=RED))
        t = Text()
        t.append(f"data/{f['name']}\n", style="bold")
        t.append(f"{rep['ok']} usable examples", style=f"bold {GREEN if rep['ok'] else RED}")
        t.append(f" out of {rep['rows']} rows\n\n", style=MUTED)
        for n, label in ((rep["unreadable"], "unreadable lines"), (rep["not_understood"], "rows whose columns were not recognised"),
                         (rep["duplicates"], "exact duplicates"), (rep["text_only"], "already-templated text rows")):
            if n:
                t.append(f"{n:>7}  {label}\n")
        for why, n in rep["problems"].items():
            t.append(f"{n:>7}  {why}\n")
        for ex in rep["examples_of_problems"]:
            t.append(f"         e.g. {ex}\n", style=MUTED)
        tk = rep.get("tokens")
        if tk:
            t.append(f"\nLength in rough tokens: typical {tk['p50']}, 95% under {tk['p95']}, longest {tk['max']}\n", style=MUTED)
            top = max(h["count"] for h in rep["histogram"])
            for h in rep["histogram"]:
                label = f"{h['from']}-{h['to']}" if h["to"] < 10 ** 9 else f"{h['from']}+"
                t.append(f"{label:>11}  ", style=MUTED)
                t.append_text(meter(h["count"] / top, 30))
                t.append(f" {h['count']}\n")
        for line in rep.get("advice") or []:
            t.append(f"\n! {line}", style=YELLOW)
        hint = "t train on this file · k write a cleaned copy · d delete" if f["trainable"] \
            else "k convert to JSONL (the format training needs) · d delete"
        t.append(f"\n\n{hint}", style=MUTED)
        box.update(t)

    @work(thread=True, group="report")
    def load_report(self, name, mtime):
        try:
            _, rep = data_tool.analyse(str(ROOT / "data" / name))
            rep["advice"] = data_tool.advice(rep)
        except Exception as e:
            rep = {"error": f"Could not read this file: {e}"}
        self.reports[name] = (mtime, rep)
        self.call_from_thread(self.show_data)

    @on(DataTable.RowHighlighted, "#data-table")
    def data_highlighted(self, event):
        if self._filling or event.row_key is None:
            return
        self.selected_data = event.row_key.value
        self.show_data()

    def tab(self):
        return self.query_one(TabbedContent).active

    _filling = False

    @on(DataTable.RowHighlighted, "#runs-table")
    def run_highlighted(self, event):
        if self._filling or event.row_key is None or event.row_key.value == self.selected:
            return
        self.selected = event.row_key.value
        self.snapshot_extra = {}
        self.show_detail()
        self.refresh_data()

    @on(DataTable.RowHighlighted, "#models-table")
    def model_highlighted(self, event):
        if self._filling or event.row_key is None:
            return
        self.selected_model = event.row_key.value
        self.fill_models()

    @on(DataTable.RowSelected, "#runs-table")
    def run_selected(self, event):
        self.action_log()

    def current_run(self):
        return next((r for r in self.runs if r["name"] == self.selected), None)

    def model(self):
        return next((m for m in self.models if m["name"] == self.selected_model), None)

    def on_runs_tab(self):
        return self.query_one(TabbedContent).active == "tab-runs"

    # ---------- detail pane ----------
    def show_detail(self):
        st = self.current_run()
        detail, spark = self.query_one("#detail", Static), self.query_one("#spark", Sparkline)
        log = self.query_one("#log", RichLog)
        if not st:
            detail.update(Text("No runs yet. Press w for a guided walkthrough, or n to start a single job.", style=MUTED))
            spark.data = []
            self.query_one("#chart").display = False
            self.query_one("#log").border_title = "Log"
            log.clear()
            return
        if st.get("state") == "queued":
            t = Text()
            t.append(st["name"], style="bold")
            t.append("  ")
            t.append(" ⧗ QUEUED ", style=f"bold {INK} on {YELLOW}")
            t.append(f"  {st['kind']}\n\n", style=KIND_STYLE.get(st["kind"], MUTED))
            t.append(f"Number {st['queue_pos']} in line. It starts by itself when nothing else is running.\n\n")
            t.append("$ " + shlex.join(run_command(st["name"], st["kind"], st["queue_args"])) + "\n\n", style=MUTED)
            t.append("d takes it out of the queue.", style=MUTED)
            detail.update(t)
            spark.data = []
            self.query_one("#chart").display = False
            self.query_one("#log").border_title = "Log"
            log.clear()
            self._log_shown = None
            return
        kind, state = st.get("kind", "train"), st.get("state")
        rows = (self.metrics.get(st["name"]) or {}).get("rows", [])
        now = time.time()
        ended = state not in ACTIVE and state != "starting"
        elapsed = (st.get("finished") or (st.get("updated") if ended else now)) - st.get("started", now)

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style=MUTED, no_wrap=True)
        grid.add_column()
        icon, label, color = STATES.get(state, ("?", str(state), MUTED))
        head = Text()
        head.append(st["name"], style="bold")
        head.append("  ")
        head.append(f" {icon} {label.upper()} ", style=f"bold {INK} on {color}")
        head.append(f"  {kind}", style=KIND_STYLE.get(kind, MUTED))
        a = st.get("args") or {}
        series, series_label = [], ""

        if kind == "train":
            train = [r for r in rows if "loss" in r and "train_loss" not in r]
            evals = [r for r in rows if "eval_loss" in r]
            step, mx = st.get("step") or 0, st.get("max_steps")
            done_color = GREEN if state == "finished" else MUTED if ended else ACCENT
            prog = Text()
            if mx:
                prog.append_text(meter(step / mx, 20, done_color))
                prog.append(f"  {step / mx * 100:.0f}%", style="bold")
                prog.append("  ·  ", style=MUTED)
            prog.append(f"step {step}" + (f" of {mx}" if mx else "")
                        + (f"  ·  epoch {st['epoch']:.2f}" if st.get("epoch") else ""))
            grid.add_row("Progress", prog)
            recent = [r for r in train if r["step"] > 1][-21:]
            sp = None
            if len(recent) >= 2 and recent[-1]["step"] > recent[0]["step"]:
                sp = (recent[-1]["time"] - recent[0]["time"]) / (recent[-1]["step"] - recent[0]["step"])
            eta = fmt_dur((mx - step) * sp) if state == "training" and sp and mx else "-"
            grid.add_row("Time", f"elapsed {fmt_dur(elapsed)}" + (f"  ·  remaining {eta}" if eta != "-" else "")
                         + (f"  ·  {sp:.1f} s/step" if sp else ""))
            if train:
                tail = [r["loss"] for r in train[-20:]]
                grid.add_row("Loss", f"{train[-1]['loss']:.4g}  (avg of last {len(tail)}: {sum(tail) / len(tail):.4g},"
                                     f" started {train[0]['loss']:.4g})")
            if evals:
                best = min(evals, key=lambda r: r["eval_loss"])
                grid.add_row("Eval loss", f"{evals[-1]['eval_loss']:.4g} at step {evals[-1]['step']}"
                                          f"  ·  best {best['eval_loss']:.4g} at step {best['step']}")
            if train and train[-1].get("gpu_mem_gb"):
                grid.add_row("GPU memory", f"{train[-1]['gpu_mem_gb']:.1f} GB reserved")
            grid.add_row("Data", f"{a.get('data')}" + (f"  ·  eval {a['eval_data']}" if a.get("eval_data") else ""))
            grid.add_row("Model", str(a.get("model")))
            grid.add_row("Settings", f"lr {a.get('lr')}  ·  context {a.get('max_seq_length')}  ·  batch {a.get('batch_size')}"
                                     f"x{a.get('grad_accum')}  ·  LoRA r{a.get('lora_r')}/a{a.get('lora_alpha')}"
                                     + (f"  ·  resumed from step {st['resumed_from']}" if st.get("resumed_from") else ""))
            saved = sorted(p.name for p in (D.RUNS / st["name"]).glob("checkpoint-*")) if (D.RUNS / st["name"]).is_dir() else []
            if (D.RUNS / st["name"] / "lora").is_dir():
                saved.append("lora (final adapter)")
            grid.add_row("Saved", ", ".join(saved) or "nothing yet")
            if st.get("best_step"):
                grid.add_row("Adapter from", f"step {st['best_step']}, the lowest eval loss ({st.get('best_eval_loss', 0):.4f})"
                             + ("  ·  stopped early" if st.get("stopped_early") else ""))
            if (D.RUNS / st["name"] / "samples.jsonl").is_file() or (D.RUNS / st["name"] / "compare.json").is_file():
                grid.add_row("Answers", "press o to read what it said at each checkpoint")
            series, series_label = [r["loss"] for r in train], "training loss"
        else:
            p = st.get("progress")
            prog = Text()
            if p is not None:
                prog.append_text(meter(p, 20, GREEN if state == "finished" else MUTED if ended else ACCENT))
                prog.append(f"  {p * 100:.0f}%", style="bold")
                prog.append("  ·  ", style=MUTED)
            prog.append(st.get("phase") or "")
            grid.add_row("Progress", prog)
            left = ""
            if kind == "abliterate" and state == "running":
                done = [r for r in rows if "refusals" in r]
                size, trials = model_size_b(a.get("model")), abliterate_trials(a.get("model"), a.get("trials"))
                per = (done[-1]["time"] - done[0]["time"]) / (done[-1]["step"] - done[0]["step"]) \
                    if len(done) >= 3 and done[-1]["step"] > done[0]["step"] else None
                parts = abliterate_parts(size, trials, not a.get("no_export"), per or learned_trial(a.get("model")),
                                         inkling=is_inkling(a.get("model")))
                if parts:
                    setup, per_t, export = parts
                    n_done = done[-1]["step"] if done else 0
                    remaining = (trials - n_done) * per_t + export + (max(0, setup - elapsed) if not done else 0)
                    left = f"  ·  remaining about {fmt_dur(remaining)}  ·  {fmt_dur(per_t)} per trial" \
                        + ("" if per else " (estimated)")
            grid.add_row("Time", f"elapsed {fmt_dur(elapsed)}" + left)
            src = a.get("adapter") or (f"runs/{a['run']}/lora" if a.get("run") else a.get("model"))
            grid.add_row("Source", str(src) + (f"  +  {a.get('base') or 'its base model'}" if kind == "merge" else ""))
            if kind == "quantize":
                grid.add_row("Format", "4-bit bitsandbytes" if a.get("bnb4") else f"GGUF {str(a.get('gguf')).upper()}")
            if st.get("output"):
                size = f"  ({fmt_bytes(st['output_bytes'])})" if st.get("output_bytes") else ""
                grid.add_row("Result", os.path.relpath(st["output"], ROOT) + "/" + size)
            if kind == "abliterate":
                refs = [r for r in rows if "refusals" in r]
                total = st.get("refusal_prompts") or 100
                if st.get("baseline_refusals") is not None:
                    grid.add_row("Original model", f"refuses {st['baseline_refusals']:.0f} of {total}")
                if refs:
                    last = refs[-1]
                    grid.add_row("Last trial", f"#{last['step']}: refusals {last['refusals']:.0f}/{total}"
                                               f"  ·  KL {last.get('kl_divergence', 0):.4f}")
                trials = self.snapshot_extra.get("trials")
                if trials and trials.get("pareto"):
                    best = "   ".join(
                        f"#{t['trial']}: {t['shown'].get('Refusals')} KL {t['shown'].get('KL divergence')}"
                        + (f" prompt {t['shown']['Answers promptly']}" if t["shown"].get("Answers promptly") else "")
                        + (" ✓" if t["trial"] == trials.get("chosen") else "") for t in trials["pareto"][:6])
                    grid.add_row("Best trade-offs", best)
                series, series_label = [r["refusals"] for r in refs], "refusals per trial (lower is better)"

        parts = [head, Text(""), grid]
        if state in ("stopped", "failed", "died"):
            hint = "r resumes from the last checkpoint" if kind == "train" else "r runs it again" + (
                " (continues the search)" if kind == "abliterate" else "")
            parts.append(Text(f"\n{STATES[state][1]}. {hint}.", style=MUTED))
        if state == "failed" and st.get("error"):
            parts.append(Text(st["error"].strip().splitlines()[0][:300], style=RED))
        if state == "died":
            parts.append(Text("The process exited without reporting (out of memory, or killed).", style=RED))
        detail.update(Group(*parts))

        if len(series) > 400:   # one value per column is plenty
            step = len(series) / 400
            series = [series[int(i * step)] for i in range(400)]
        spark.data = series
        chart = self.query_one("#chart")
        chart.display = bool(series)
        chart.border_title = series_label[:1].upper() + series_label[1:]
        if series:
            chart.border_subtitle = f"min {min(series):.4g} · max {max(series):.4g} · last {series[-1]:.4g}"

        text = self.snapshot_extra.get("log")
        self.query_one("#log").border_title = f"logs/{st['name']}.log"
        self.query_one("#log").border_subtitle = "Enter for the full log"
        if text is not None and text != getattr(self, "_log_shown", None):
            self._log_shown = text
            log.clear()
            log.write(Text("\n".join(text.splitlines()[-40:]) or "(no log yet)"))

    # ---------- launching ----------
    def launch(self, name, kind, args):
        cmd = [str(ROOT / "run.sh"), name] + ([] if kind == "train" else [kind]) + list(args)
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            self.push_screen(Message(f"Could not start '{name}'", (r.stderr or r.stdout).strip()))
            return
        self.pending[name] = (kind, time.time())
        self.selected = name
        self.query_one(TabbedContent).active = "tab-runs"
        self.query_one("#runs-table", DataTable).focus()
        self.notify(f"Started {kind} job '{name}'", markup=False)
        self.refresh_data()

    def open_form(self, kind, preset=None):
        def done(result):
            if not result:
                return
            mode, jobs = result
            if mode == "start":
                return self.launch(*jobs[0])
            for name, k, args in jobs:
                err = Q.add(name, k, args)
                if err:
                    self.notify(err, severity="warning", markup=False)
            Q.ensure_runner()
            self.selected = jobs[0][0]
            self.query_one(TabbedContent).active = "tab-runs"
            self.query_one("#runs-table", DataTable).focus()
            self.notify(f"Queued {len(jobs)} job{'s' if len(jobs) != 1 else ''}; they run one after another",
                        markup=False)
            self.refresh_data()
        self.push_screen(JobForm(kind, preset), done)

    def action_serve(self):
        srv = serving()
        if srv:
            out = subprocess.run(["python3", "src/serve.py", "status"], capture_output=True, text=True, cwd=ROOT).stdout

            def done(ok):
                if ok:
                    subprocess.run(["python3", "src/serve.py", "stop"], capture_output=True, cwd=ROOT)
                    self.notify("Stopped serving; the GPU is free again", markup=False)
                    self.refresh_data()
            return self.push_screen(Confirm("A model is being served", out.strip() + "\n\nStop it?", yes="Stop serving",
                                            danger=True), done)
        m = self.model() if self.tab() == "tab-models" else None
        if not m or m["type"] != "GGUF":
            return self.notify("Go to the Models tab (2) and select a GGUF model. Make one with z on a 16-bit model, "
                               "or let the walkthrough (w) do it.", severity="warning", markup=False)
        used = (D.gpu_stats() or [{}])[0].get("mem_used") or 0
        if used > 3000:
            return self.notify(f"The GPU is busy ({used / 1024:.1f} GB in use). Stop the running job first.",
                               severity="error", markup=False)
        self.run_outside(["python3", "src/serve.py", "start", f"models/{m['name']}"],
                         f"Starting an API server for models/{m['name']}. It keeps running after you return; "
                         "press p again to see its address or stop it.")

    def action_answers(self):
        st = self.current_run() if self.on_runs_tab() else None
        if not st or st.get("kind", "train") != "train" or st.get("state") == "queued":
            return self.notify("Select a training run.", severity="warning", markup=False)
        self.push_screen(Message(f"Answers from '{st['name']}'", answers_text(st["name"])))

    def action_compare(self):
        self.push_screen(CompareScreen())

    def action_settings(self):
        self.push_screen(Settings())

    def action_clean(self):
        if self.tab() != "tab-data":
            return self.notify("Go to the Data tab (3) and select a file.", severity="warning", markup=False)
        f = next((x for x in self.data_list if x["name"] == self.selected_data), None)
        if not f:
            return
        src = ROOT / "data" / f["name"]
        out = src.with_name(src.stem + (".clean.jsonl" if f["trainable"] else ".jsonl"))

        def go(ok=True):
            if not ok:
                return
            try:
                good, rep = data_tool.analyse(str(src))
                if not good:
                    return self.push_screen(Message("Nothing usable in this file",
                                                    "No row could be turned into an example. For a CSV, name the "
                                                    "columns question and answer (or user and assistant)."))
                data_tool.write_jsonl(good, str(out))
            except Exception as e:
                return self.push_screen(Message("Could not write the file", str(e)))
            self.selected_data = out.name
            self.notify(f"Wrote {rep['ok']} examples to data/{out.name} ({rep['rows'] - rep['ok']} rows left out)",
                        markup=False)
            self.refresh_data()
        if out.exists():
            return self.push_screen(Confirm(f"Replace data/{out.name}?", "A file with that name already exists.",
                                            yes="Replace", danger=True), go)
        go()


    def start_pipeline(self, name):
        session = f"{name}-pipeline"
        if session in tmux_sessions():
            return self.notify("That walkthrough is already running.", severity="warning", markup=False)
        (ROOT / "logs").mkdir(exist_ok=True)
        cmd = (f"cd {shlex.quote(str(ROOT))} && {shlex.quote(str(PYTHON))} src/pipeline.py "
               f"{shlex.quote(f'pipelines/{name}.json')} 2>&1 | tee -i -a {shlex.quote(f'logs/{session}.log')}")
        r = subprocess.run(["tmux", "new-session", "-d", "-s", session, cmd], capture_output=True, text=True)
        if r.returncode:
            return self.push_screen(Message("Could not start the walkthrough", r.stderr.strip()))
        self.notify(f"Walkthrough '{name}' is running", markup=False)

    def show_pipeline(self, name):
        def done(result):
            if result == "new":
                self.open_wizard()
            elif result == "chat":
                self.selected = name
                self.query_one(TabbedContent).active = "tab-runs"
                self.call_after_refresh(self.action_chat)
            elif result and result.startswith("log:"):
                self.push_screen(LogScreen(result[4:]), lambda _: self.show_pipeline(name))
            self.refresh_data()
        self.push_screen(PipelineScreen(name), done)

    def open_wizard(self):
        def done(plan):
            if not plan:
                return
            import json
            import random
            split = plan.get("split")
            if split:
                lines = [l for l in open(ROOT / split["source"]) if l.strip()]
                random.Random(0).shuffle(lines)
                k = max(1, min(200, len(lines) // 10))
                (ROOT / split["eval"]).write_text("".join(l if l.endswith("\n") else l + "\n" for l in lines[:k]))
                (ROOT / split["train"]).write_text("".join(l if l.endswith("\n") else l + "\n" for l in lines[k:]))
            PIPES.mkdir(exist_ok=True)
            (PIPES / f"{plan['name']}.json").write_text(json.dumps(plan, indent=1))
            self.start_pipeline(plan["name"])
            self.selected = plan["name"]
            self.show_pipeline(plan["name"])
        self.push_screen(Wizard(), done)

    def action_wizard(self):
        plan = latest_pipeline()
        if plan and plan.get("state") in ("running", "paused", "failed", "stopped", "new"):
            return self.show_pipeline(plan["name"])
        self.open_wizard()

    def action_new(self):
        self.push_screen(KindPicker(), lambda kind: kind and self.open_form(kind, {"name": unique_name(kind)}))

    def action_train_like(self):
        if self.tab() == "tab-data":
            f = next((x for x in self.data_list if x["name"] == self.selected_data), None)
            if not f or not f["trainable"]:
                return self.notify("Select a .jsonl file (press k on a CSV or JSON file to convert it first).",
                                   severity="warning", markup=False)
            stem = re.sub(r"[^A-Za-z0-9_-]", "-", f["name"].rsplit(".", 1)[0]).strip("-") or "train"
            return self.open_form("train", {"name": unique_name(stem), "data": f"data/{f['name']}"})
        if self.on_runs_tab():
            st = self.current_run()
            if not st or st.get("kind", "train") != "train":
                return self.open_form("train", {"name": unique_name("train")})
            preset = {k: v for k, v in (st.get("args") or {}).items() if v is not None}
            preset.update(name=unique_name(st["name"]), overwrite=False)
            return self.open_form("train", preset)
        m = self.model()
        if not m or m["type"] != "4-bit":
            return self.notify("Select a 4-bit model to train on it (quantize a 16-bit model to 4-bit first).",
                               severity="warning", markup=False)
        self.open_form("train", {"name": unique_name(f"{m['name']}-ft"), "model": f"models/{m['name']}"})

    def action_merge(self):
        st = self.current_run() if self.on_runs_tab() else None
        preset = {"name": unique_name("merged")}
        if st and st.get("kind", "train") == "train":
            if not (D.RUNS / st["name"] / "lora").is_dir() and not any((D.RUNS / st["name"]).glob("checkpoint-*")):
                return self.notify("This run has not saved an adapter yet.", severity="warning", markup=False)
            adapter = f"runs/{st['name']}/lora"
            if not (ROOT / adapter).is_dir():
                adapter = next((v for _, v in adapters() if v.startswith(f"runs/{st['name']}/")), None)
            preset = {"name": unique_name(f"{st['name']}-merged"), "adapter": adapter}
        self.open_form("merge", preset)

    def full_model_preset(self, suffix):
        m = self.model() if not self.on_runs_tab() else None
        if not self.on_runs_tab():
            if not m or (m["type"] != "16-bit" and not inkling_format(m["name"])):
                self.notify("Select a 16-bit model (from a merge or abliterate job).", severity="warning", markup=False)
                return None
            return {"name": unique_name(f"{m['name']}-{suffix}"), "model": f"models/{m['name']}"}
        st = self.current_run()
        if st and st.get("kind") in ("merge", "abliterate") and st.get("state") == "finished":
            return {"name": unique_name(f"{st['name']}-{suffix}"), "model": f"models/{st['name']}"}
        return {"name": unique_name(suffix)}

    def action_quantize(self):
        preset = self.full_model_preset("q4")
        if preset:
            self.open_form("quantize", preset)

    def action_abliterate(self):
        preset = self.full_model_preset("abl")
        if preset:
            self.open_form("abliterate", preset)

    # ---------- acting on a run ----------
    def action_stop(self):
        st = self.current_run() if self.on_runs_tab() else None
        if not st or st.get("state") not in ACTIVE:
            return self.notify("The selected run is not running.", severity="warning", markup=False)
        name = st["name"]
        note = "Training keeps its checkpoints and can be resumed." if st.get("kind", "train") == "train" else \
            "An abliteration search can be continued later." if st.get("kind") == "abliterate" else \
            "This job starts over if you run it again."

        def done(ok):
            if not ok:
                return
            if name in tmux_sessions():
                subprocess.run(["tmux", "send-keys", "-t", f"={name}:", "C-c"], capture_output=True)
            elif st.get("pid"):
                try:
                    os.kill(st["pid"], signal.SIGINT)
                except OSError:
                    pass
            self.stopping[name] = time.time()
            self.notify(f"Stopping '{name}'…", markup=False)
        self.push_screen(Confirm(f"Stop '{name}'?", note, yes="Stop", danger=True), done)

    def action_resume(self):
        st = self.current_run() if self.on_runs_tab() else None
        if not st or st.get("state") in ACTIVE or st.get("state") == "starting":
            return self.notify("Select a stopped, failed or finished run.", severity="warning", markup=False)
        name, kind = st["name"], st.get("kind", "train")
        if kind == "train":
            if st.get("state") == "finished":
                return self.notify("This run finished. Press t to start a new one with the same settings.",
                                   severity="warning", markup=False)
            args, what = ["--resume"], "Resume from the last checkpoint with the same settings."
        else:
            args = args_from_status(st)
            if kind != "abliterate" or st.get("state") == "finished":
                args.append("--overwrite")
            what = "Continues the search where it stopped." if kind == "abliterate" and st.get("state") != "finished" \
                else "Runs the job again and replaces its result."
        used = (D.gpu_stats() or [{}])[0].get("mem_used") or 0
        if used > 3000 and (kind in GPU_KINDS or (st.get("args") or {}).get("bnb4")):
            return self.notify(f"The GPU is busy ({used / 1024:.1f} GB in use). Stop the other job first.",
                               severity="error", markup=False)
        cmd = shlex.join(run_command(name, kind, args))
        self.push_screen(Confirm(f"Run '{name}' again?", f"{what}\n\n$ {cmd}", yes="Start"),
                         lambda ok: ok and self.launch(name, kind, args))

    def action_log(self):
        if self.on_runs_tab() and self.selected:
            self.push_screen(LogScreen(self.selected))

    def action_attach(self):
        name = self.selected if self.on_runs_tab() else None
        if not name or name not in tmux_sessions():
            return self.notify("No live tmux session for this run (it is not running). Press l for its log.",
                               severity="warning", markup=False)
        env = {k: v for k, v in os.environ.items() if k != "TMUX"}  # allow attaching from inside tmux
        with self.suspend():
            print(f"\nAttaching to '{name}'. Press Ctrl-b then d to come back.\n")
            subprocess.run(["tmux", "attach", "-t", f"={name}"], env=env)
        self.refresh_data()

    def chat_choices(self):
        """What c can open for the current selection, as (label, chat.py arguments)."""
        def stock(model):
            return ["--model", model] if (ROOT / model).is_dir() else ["--base", model]
        out = []
        if self.on_runs_tab():
            st = self.current_run()
            if st and st.get("kind", "train") == "train":
                name, base = st["name"], (st.get("args") or {}).get("model") or TRAIN_BASE
                if any(p.startswith(f"runs/{name}/") for _, p in adapters()):
                    out.append((f"{name}  ·  side by side: untouched model, checkpoints and final adapter",
                                ["SIDE", "--run", name]))
                for label, path in adapters():
                    if path.startswith(f"runs/{name}/"):
                        what = "final adapter" if path.endswith("/lora") else path.rsplit("/", 1)[1]
                        out.append((f"{name}  ·  {what}", ["--adapter", path]))
                out.append((f"{base}  ·  untouched, to compare against", stock(base)))
                return out
        else:
            m = self.model()
            if m and m["type"] == "4-bit":
                out.append((f"models/{m['name']}  ·  the selected model", ["--model", f"models/{m['name']}"]))
        seen = {a[1] for _, a in out if len(a) > 1}
        out += [(label, stock(v)) for label, v in train_models() if v not in seen]
        return out

    def run_outside(self, cmd, intro, **kw):
        """Hand the terminal to another program, then come back. Ctrl-C belongs to that program: it
        must end the chat, not this menu."""
        with self.suspend():
            old = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                print(f"\n{intro}\n")
                subprocess.run(cmd, cwd=ROOT, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL), **kw)
                try:
                    input("\nPress Enter to return… ")
                except (EOFError, KeyboardInterrupt):
                    pass
            finally:
                signal.signal(signal.SIGINT, old)
        self.refresh_data()

    def action_chat(self):
        if self.tab() == "tab-data":
            return self.notify("Chat works from the Runs and Models tabs.", severity="warning", markup=False)
        m = self.model() if self.tab() == "tab-models" else None
        if m and m["type"] == "GGUF":
            return self.run_outside([str(ROOT / "scripts" / "chat_gguf.sh"), f"models/{m['name']}"],
                                    f"Chatting with the GGUF file in models/{m['name']} through llama.cpp. "
                                    "Ctrl-C returns to the menu.")
        choices = self.chat_choices()
        used = (D.gpu_stats() or [{}])[0].get("mem_used") or 0
        if used > 3000:
            return self.notify(f"The GPU is busy ({used / 1024:.1f} GB in use). Chat needs the whole card.",
                               severity="error", markup=False)

        def done(i):
            if i is not None:
                self.run_chat(*choices[i])
        self.push_screen(ChatPicker("Chat with…", [label for label, _ in choices]), done)

    def run_chat(self, label, target):
        if target[0] == "SIDE":
            return self.run_outside([str(PYTHON), "src/sidebyside.py"] + target[1:],
                                    "Loading the model once, then every version answers each question. Ctrl-D returns.")
        self.run_outside([str(PYTHON), "src/chat.py"] + target,
                         f"Loading {label} (about a minute). /reset clears history, Ctrl-D returns to the menu.")

    def action_delete(self):
        if self.tab() == "tab-data":
            f = next((x for x in self.data_list if x["name"] == self.selected_data), None)
            if not f:
                return

            def gone(ok):
                if ok:
                    (ROOT / "data" / f["name"]).unlink(missing_ok=True)
                    self.notify(f"Deleted data/{f['name']}", markup=False)
                    self.refresh_data()
            return self.push_screen(Confirm(f"Delete data/{f['name']}?", "This cannot be undone.", yes="Delete",
                                            danger=True), gone)
        if self.on_runs_tab():
            st = self.current_run()
            if not st:
                return
            name = st["name"]
            if st.get("state") == "queued":
                Q.remove(name)
                self.notify(f"Took '{name}' out of the queue", markup=False)
                return self.refresh_data()
            if st.get("state") in ACTIVE or name in tmux_sessions():
                return self.notify("Stop the run before deleting it.", severity="warning", markup=False)
            run_dir = D.RUNS / name
            size = fmt_bytes(D.dir_size_total(run_dir)) if run_dir.is_dir() else "0 MB"
            keep = f"\nThe model in models/{name}/ is kept; delete it from the Models tab." \
                if (D.MODELS / name).is_dir() else ""

            def done(ok):
                if ok:
                    shutil.rmtree(run_dir, ignore_errors=True)
                    (D.LOGS / f"{name}.log").unlink(missing_ok=True)
                    (D.LOGS / f"{name}-pipeline.log").unlink(missing_ok=True)
                    (PIPES / f"{name}.json").unlink(missing_ok=True)
                    self.metrics.pop(name, None)
                    self.notify(f"Deleted run '{name}'", markup=False)
                    self.refresh_data()
            body = f"Removes runs/{name}/ ({size}: checkpoints, adapter, metrics) and its log. This cannot be undone.{keep}"
            return self.push_screen(Confirm(f"Delete run '{name}'?", body, yes="Delete", danger=True), done)
        m = self.model()
        if not m:
            return
        name = m["name"]
        if m.get("state") in ACTIVE:
            return self.notify("A job is still writing this model. Stop it first.", severity="warning", markup=False)

        def done(ok):
            if ok:
                shutil.rmtree(D.MODELS / name, ignore_errors=True)
                self.notify(f"Deleted models/{name}", markup=False)
                self.refresh_data()
        self.push_screen(Confirm(f"Delete model '{name}'?",
                                 f"Removes models/{name}/ ({fmt_bytes(m['bytes'])}, {m['type']}). This cannot be undone.",
                                 yes="Delete", danger=True), done)

    def action_tab(self, tab):
        self.query_one(TabbedContent).active = tab
        self.query_one({"tab-runs": "#runs-table", "tab-models": "#models-table", "tab-data": "#data-table"}[tab],
                       DataTable).focus()

    def action_help(self):
        self.push_screen(Message("Keys", HELP))


if __name__ == "__main__":
    TrainTUI().run()
