"""Per-model differences in one place (standard library only).

Inkling 2 is unlike the other models in a few ways the tools need to know about: how to recognise it,
how its replies are told apart from its reasoning, and its reasoning-effort setting. Everything runs
in the same environment (.venv); see setup.sh.

Also here: how conversations with tool calls are handed to a model's chat template (see "tool calls").
"""

import hashlib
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
            if "<|content_invoke_tool_json|>" in raw:    # the reply is a tool call: {"name": ..., "args": {...}}
                return thinking, INKLING_END.split(raw.rsplit("<|content_invoke_tool_json|>", 1)[1])[0].strip()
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


# ---- tool calls -------------------------------------------------------------------------------------
# A training example may carry "tools" (the definitions) next to "messages", assistant messages may carry
# "tool_calls", and a "tool" message holds what the tool returned. All of it is rendered by the model's own
# chat template, so training shows the model exactly the format it will meet at inference.

_argument_style = {}


def load_tools(path):
    """The tool definitions in a JSON file: a list, or an object with a "tools" list."""
    with open(path) as f:
        data = json.load(f)
    tools = data.get("tools") if isinstance(data, dict) else data
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise ValueError(f"{path}: expected a JSON list of tool definitions")
    return tools


def run_tools(run):
    """The tool definitions a run was trained with (runs/<run>/tools.json), or None."""
    tools = read_json(os.path.join(ROOT, "runs", run, "tools.json")) if run else None
    return tools if isinstance(tools, list) and tools else None


def has_tool_turns(msgs):
    return any(m.get("tool_calls") or m.get("role") == "tool" for m in msgs)


def tool_messages(msgs, style="object", short_ids=False):
    """A copy of msgs with every tool call in the shape chat templates read.
    style: "object" turns arguments given as a JSON string into an object, "string" does the reverse (templates
    differ in which one they print correctly). Every call gets an id and every tool result the id of the call
    it answers, in order, where the data has none: some templates (Mistral) refuse a call without one, the
    others ignore it. short_ids replaces all ids by 9-character ones, the only kind Mistral accepts."""
    out, pending, renamed, n = [], [], {}, 0
    for m in msgs:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls, pending = [], []
            for c in m["tool_calls"]:
                fn = dict(c.get("function") or {"name": c.get("name"), "arguments": c.get("arguments")})
                a = fn.get("arguments")
                if a is None:
                    a = {}
                if style == "object" and isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        pass
                elif style == "string" and not isinstance(a, str):
                    a = json.dumps(a, ensure_ascii=False)
                fn["arguments"] = a
                old = c.get("id")
                # made-up ids differ from call to call, as real ones do, but are the same on every run
                made = hashlib.md5(f"{n} {json.dumps(fn, sort_keys=True, default=str)}".encode()).hexdigest()[:9]
                new = old if old and not short_ids else made
                n += 1
                if old:
                    renamed[old] = new
                pending.append(new)
                calls.append({"type": "function", "id": new, "function": fn})
            m["tool_calls"] = calls
        elif m.get("role") == "tool":
            old = m.get("tool_call_id")
            new = renamed.get(old) if old else None
            if new in pending:
                pending.remove(new)
            elif new is None and pending:
                new = pending.pop(0)
            if new:
                m["tool_call_id"] = new
        out.append(m)
    return out


def argument_style(tok):
    """"object" or "string": the form of tool-call arguments this tokenizer's chat template prints as proper
    JSON. Found by rendering a probe call both ways; a template that prints neither cleanly gets "object"."""
    key = id(tok)
    if key not in _argument_style:
        probe = [{"role": "user", "content": "probe"},
                 {"role": "assistant", "content": "", "tool_calls": [
                     {"function": {"name": "probe_tool", "arguments": {"probe_key": "probe_value"}}}]}]
        found = "object"
        for style in ("object", "string"):
            try:
                text = tok.apply_chat_template(tool_messages(probe, style), tokenize=False)
            except Exception:
                continue
            if '"probe_key"' in text and "'probe_key'" not in text and '\\"probe_key' not in text:
                found = style
                break
        _argument_style[key] = found
    return _argument_style[key]


def render(tok, msgs, tools=None, add_generation_prompt=False, **template):
    """The conversation as the model's chat template writes it, tool definitions, calls and results included."""
    kw = dict(template, tokenize=False, add_generation_prompt=add_generation_prompt)
    if tools:
        kw["tools"] = tools
    if not has_tool_turns(msgs):
        return tok.apply_chat_template(msgs, **kw)
    style = argument_style(tok)
    try:
        return tok.apply_chat_template(tool_messages(msgs, style), **kw)
    except Exception as first:
        try:   # ids the template does not accept (Mistral wants exactly 9 letters or digits)
            return tok.apply_chat_template(tool_messages(msgs, style, short_ids=True), **kw)
        except Exception:
            raise first


TOOL_MARKERS = re.compile(r"</?tool_call>|\[/?TOOL_CALLS\]")


XML_CALL = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
XML_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def tool_calls_in(text):
    """Tool calls a model wrote as its reply, as a list for an assistant message's "tool_calls"; [] when the
    reply is ordinary text. Understands the layouts of the models used here: one JSON object per call or a JSON
    list of them, each with "name" and "arguments" (Mistral; Inkling says "args"), and Qwen's
    <function=name><parameter=key>value</parameter></function>, with or without <tool_call> / [TOOL_CALLS]
    around them. Text before a Qwen call (it may explain itself first) is dropped."""
    rest, calls, dec = TOOL_MARKERS.sub(" ", text).strip(), [], json.JSONDecoder()
    if "<function=" in rest:
        for name, body in XML_CALL.findall(rest):
            args = {}
            for key, value in XML_PARAMETER.findall(body):
                try:
                    args[key.strip()] = json.loads(value)     # numbers, true/false, lists and objects
                except ValueError:
                    args[key.strip()] = value
            calls.append({"type": "function", "function": {"name": name.strip(), "arguments": args}})
        return calls
    while rest[:1] in ("{", "["):
        try:
            obj, end = dec.raw_decode(rest)
        except ValueError:
            return []
        for c in obj if isinstance(obj, list) else [obj]:
            args = c.get("arguments", c.get("args")) if isinstance(c, dict) else None
            if args is None or not isinstance(c.get("name"), str):
                return []
            calls.append({"type": "function", "function": {"name": c["name"], "arguments": args}})
        rest = rest[end:].strip()
    return calls if not rest else []


def thinking_budget(model_ref, effort):
    """Extra new tokens to allow: Inkling reasons a little even at effort 'none', and an answer cut off
    inside its reasoning is empty."""
    if family(model_ref) != "inkling":
        return 0
    return 384 if effort in (None, "", "none", 0, 0.0, "0", "0.0", "minimal") else 2048
