"""Per-model differences in one place (standard library only).

Inkling 2 is unlike the other models in a few ways the tools need to know about: how to recognise it,
how its replies are told apart from its reasoning, and its reasoning-effort setting. Everything runs
in the same environment (.venv); see setup.sh.
"""

import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INKLING_TRAIN = "unsloth/Inkling-2-Mini-unsloth-bnb-4bit"   # what Unsloth trains on (14.5 GB)
INKLING_FULL = "unsloth/Inkling-2-Mini"                      # the release as published (NVFP4, 19 GB)
# Longest Inkling example that trains, measured with the real trainer on a 24 GB card: with the LoRA on
# attention and expert layers, and on attention layers only. For another card these are scaled, see
# inkling_limits(); the trainer always measures for itself before it starts, so they only guide the menu.
INKLING_MAX_TOKENS = {"all": 1536, "attention": 2048}
INKLING_MEASURED_GB = 24
TOKENS_PER_GB = 490      # measured: every further 1,000 tokens of example took about 2.05 GB
_gpu_gb = []


def gpu_total_gb():
    """Memory of the first graphics card in GB, rounded to a whole number (24 for a 4090); None if unknown."""
    if not _gpu_gb:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            _gpu_gb.append(round(float(out.strip().splitlines()[0]) / 1024))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            _gpu_gb.append(None)
    return _gpu_gb[0]


def inkling_limits(total_gb=None):
    """{"all": tokens, "attention": tokens}: the longest example Inkling 2 Mini is expected to train on with
    a card of this size (0 = it does not fit at all). On 24 GB these are the measured values. For other
    sizes they are extended along the measured memory cost per token: an estimate, not a measurement."""
    total = gpu_total_gb() if total_gb is None else total_gb
    if not total:
        return dict(INKLING_MAX_TOKENS)
    shift = (total - INKLING_MEASURED_GB) * TOKENS_PER_GB
    fit = {k: int((v + shift) // 64 * 64) for k, v in INKLING_MAX_TOKENS.items()}
    return {k: (v if v >= 256 else 0) for k, v in fit.items()}   # room for under 256 tokens is no room at all
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def family(ref, depth=0):
    """'inkling' for anything that is, or was made from, an Inkling 2 model; None otherwise."""
    if not ref or depth > 5:
        return None
    ref = str(ref)
    path = ref if os.path.isabs(ref) else os.path.join(ROOT, ref)
    if not os.path.isdir(path):   # a Hugging Face id: the name is all there is to go on
        return "inkling" if "inkling" in ref.rsplit("/", 1)[-1].lower() else None
    # a local folder: go by what is in it, never by its name
    cfg = read_json(os.path.join(path, "config.json")) or {}
    if str(cfg.get("model_type", "")).startswith("inkling2"):
        return "inkling"
    adapter = read_json(os.path.join(path, "adapter_config.json")) or {}
    if adapter.get("base_model_name_or_path"):
        return family(adapter["base_model_name_or_path"], depth + 1)
    if any(f.endswith(".gguf") for f in os.listdir(path)):   # a GGUF folder: ask the job that made it
        st = read_json(os.path.join(ROOT, "runs", os.path.basename(os.path.normpath(path)), "status.json")) or {}
        return family((st.get("args") or {}).get("model"), depth + 1)
    return None


# ---- replies and reasoning --------------------------------------------------------------------------

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
INKLING_END = re.compile(r"<\|(?:end_message|content_model_end_sampling|message_\w+|endoftext)\|>")


def split_reply(raw):
    """(reasoning, answer) from generated text decoded WITH its special tokens.
    Inkling marks both blocks: <|content_thinking|>…<|end_message|><|message_model|><|content_text|>…"""
    if "<|content_" in raw:
        thinking = ""
        if "<|content_thinking|>" in raw:
            thinking = INKLING_END.split(raw.split("<|content_thinking|>", 1)[1])[0].strip()
        if "<|content_text|>" not in raw:
            return thinking, ""    # ran out of tokens while still reasoning
        return thinking, INKLING_END.split(raw.rsplit("<|content_text|>", 1)[1])[0].strip()
    found = THINK_RE.findall(raw)
    answer = THINK_RE.sub("", raw).split("</think>")[-1].strip()
    return (found[0][7:-8].strip() if found else ""), answer


def answer_of(tok, ids):
    """The reply in a generated token sequence, without its reasoning, for any supported model."""
    raw = tok.decode(ids, skip_special_tokens=False)
    if "<|content_" in raw:
        return split_reply(raw)[1]
    text = tok.decode(ids, skip_special_tokens=True)
    return THINK_RE.sub("", text).split("</think>")[-1].strip()


def effort_of(model_ref, given=None, run=None):
    """Reasoning effort to put in the prompt: None for models without that setting (their template is used
    as is). For Inkling: what was asked for, else what the run was trained with, else 'none', so that
    training, the before/after check and chat all show the model the same instruction."""
    if family(model_ref) != "inkling":
        return None
    if given not in (None, ""):
        return given
    trained = ((read_json(os.path.join(ROOT, "runs", run, "status.json")) or {}).get("args") or {}).get(
        "reasoning_effort") if run else None
    return trained or "none"


def template_kwargs(effort):
    """Extra arguments for apply_chat_template."""
    if effort in (None, ""):
        return {}
    try:
        return {"reasoning_effort": float(effort)}
    except (TypeError, ValueError):
        return {"reasoning_effort": effort}


def thinking_budget(model_ref, effort):
    """Extra new tokens to allow: Inkling reasons a little even at effort 'none', and an answer cut off
    inside its reasoning is empty."""
    if family(model_ref) != "inkling":
        return 0
    return 384 if effort in (None, "", "none", 0, 0.0, "0", "0.0", "minimal") else 2048
