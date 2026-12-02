"""QLoRA SFT on a single 24GB GPU. Default model: unsloth/Qwen3.8-27B-unsloth-bnb-4bit.

Any 4-bit model Unsloth can load works with --model (e.g. unsloth/mistral-7b-instruct-v0.3-bnb-4bit);
where each model's replies start is read from its own chat template.
Inkling 2 Mini (--model unsloth/Inkling-2-Mini-unsloth-bnb-4bit) works too; see "Inkling 2 Mini" in the
README for its limits.

Dataset: JSONL, one example per line, either
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
or
  {"text": "<already chat-templated text>"}

Example:
  ./graft train --data data/train.jsonl --epochs 1 --output runs/my-run
  ./graft train --output runs/my-run --resume      # continue from the last checkpoint

Stop a run with Ctrl-C (or SIGTERM); it is recorded as "stopped" and can be resumed.
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
import traceback

import modelenv

# Variable-length batches fragment the allocator; this keeps reserved VRAM close to what is in use.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from unsloth import FastModel  # must be imported before transformers/trl
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
import torch
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

MODEL = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"


class RunTracker(TrainerCallback):
    """Writes runs/<name>/status.json (heartbeat) and metrics.jsonl for dashboard.py."""

    def __init__(self, out_dir, args, resume_step=None):
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.metrics_path = os.path.join(out_dir, "metrics.jsonl")
        self.status = {
            "kind": "train", "state": "loading", "started": time.time(), "updated": time.time(),
            "step": resume_step or 0, "max_steps": None, "epoch": 0, "pid": os.getpid(),
            "args": vars(args), "error": None, "resumed_from": resume_step,
        }
        self.keep_metrics_up_to(resume_step or 0)
        self.write()

    def keep_metrics_up_to(self, step):
        """Fresh run: empty metrics. Resumed run: keep the history up to the checkpoint."""
        rows = []
        if step and os.path.isfile(self.metrics_path):
            for line in open(self.metrics_path):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("step", 0) <= step and "train_loss" not in row:
                    rows.append(line if line.endswith("\n") else line + "\n")
        tmp = self.metrics_path + ".tmp"
        with open(tmp, "w") as f:
            f.writelines(rows)
        os.replace(tmp, self.metrics_path)

    def write(self, **changes):
        self.status.update(changes, updated=time.time())
        tmp = os.path.join(self.dir, "status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.status, f)
        os.replace(tmp, os.path.join(self.dir, "status.json"))

    def on_train_begin(self, args, state, control, **kw):
        self.write(state="training", max_steps=state.max_steps, train_started=time.time(), phase=None)

    def on_step_end(self, args, state, control, **kw):
        self.write(step=state.global_step, epoch=state.epoch)

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        row = {"time": time.time(), "step": state.global_step, "epoch": state.epoch}
        for k, v in logs.items():
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                pass
        if torch.cuda.is_available():
            row["gpu_mem_gb"] = torch.cuda.memory_reserved() / 1024**3
        if getattr(state, "num_input_tokens_seen", None):
            row["tokens_seen"] = int(state.num_input_tokens_seen)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def write_json(self, name, obj):
        tmp = os.path.join(self.dir, name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, os.path.join(self.dir, name))


THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def nice_bin_width(span, bins=40):
    raw = max(span / bins, 1)
    mag = 10 ** math.floor(math.log10(raw))
    return int(next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw) or 1)


def dataset_stats(raw, text_ds, tok_ds, text_tok, max_len, samples=3):
    """Stats on what the model will actually see: lengths vs the context limit, trained tokens, shape."""
    texts = text_ds["text"]
    n = len(texts)
    lengths = []
    for i in range(0, n, 1000):
        enc = text_tok(texts[i:i + 1000], add_special_tokens=False)["input_ids"]
        lengths += [len(x) for x in enc]
    srt = sorted(lengths)
    pct = lambda p: srt[min(n - 1, int(p / 100 * n))] if n else 0

    width = nice_bin_width(max(srt[-1] if n else 0, max_len))
    hist = {}
    for L in lengths:
        hist[L // width] = hist.get(L // width, 0) + 1
    histogram = [{"start": b * width, "end": (b + 1) * width, "count": hist.get(b, 0)}
                 for b in range((max(hist) if hist else 0) + 1)]

    s = {
        "examples": n,
        "total_tokens": sum(lengths),
        "mean_tokens": sum(lengths) / n if n else 0,
        "p50": pct(50), "p90": pct(90), "p95": pct(95), "p99": pct(99),
        "max_tokens": srt[-1] if n else 0, "min_tokens": srt[0] if n else 0,
        "max_seq_length": max_len,
        "truncated": sum(L > max_len for L in lengths),
        "tokens_cut": sum(max(0, L - max_len) for L in lengths),
        "histogram": histogram,
        "duplicates": n - len(set(texts)),
        "reasoning_examples": sum(any(m.strip() for m in THINK_RE.findall(t)) for t in texts),
    }
    s["truncated_pct"] = 100 * s["truncated"] / n if n else 0
    s["reasoning_pct"] = 100 * s["reasoning_examples"] / n if n else 0

    if "messages" in raw.column_names:
        convs = raw["messages"]
        turns = [sum(m.get("role") == "user" for m in c) for c in convs]
        s["format"] = "messages"
        s["mean_turns"] = sum(turns) / n if n else 0
        s["max_turns"] = max(turns) if turns else 0
        s["multi_turn"] = sum(t > 1 for t in turns)
        s["not_ending_with_assistant"] = sum(not c or c[-1].get("role") != "assistant" for c in convs)
        s["with_system_prompt"] = sum(bool(c) and c[0].get("role") == "system" for c in convs)
    else:
        s["format"] = "text"

    # After tokenization/truncation and response-only masking, as the trainer sees it.
    if tok_ds is not None:
        s["examples_after_filtering"] = len(tok_ds)
        s["dropped_no_trainable_tokens"] = n - len(tok_ds)
        cols = tok_ds.column_names
        if "input_ids" in cols:
            s["tokens_after_truncation"] = sum(len(x) for x in tok_ds["input_ids"])
        if "labels" in cols:
            trainable = [sum(1 for t in lab if t != -100) for lab in tok_ds["labels"]]
            s["trainable_tokens"] = sum(trainable)
            s["zero_trainable"] = sum(t == 0 for t in trainable)
        elif "tokens_after_truncation" in s:
            s["trainable_tokens"] = s["tokens_after_truncation"]  # --all-tokens: everything trains
    s.setdefault("trainable_tokens", None)

    if samples and n:
        rng = random.Random(0)
        s["samples"] = [texts[i][:6000] for i in rng.sample(range(n), min(samples, n))]
    return s


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="Path to train JSONL (required unless --resume)")
    p.add_argument("--eval-data", default=None, help="Optional eval JSONL")
    p.add_argument("--output", default="runs/qwen38-lora")
    p.add_argument("--model", default=MODEL,
                   help="4-bit model to train: Hugging Face id, or a directory from quantize.py --bnb4")
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="Overrides --epochs if > 0")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", default="auto",
                   help="Examples per forward pass, or 'auto': the largest of 8/4/2/1 that fits in GPU memory "
                        "at your longest example (measured once before training)")
    p.add_argument("--grad-accum", type=int, default=8,
                   help="With --batch-size auto: examples per optimizer step in total (the batch found is "
                        "accumulated up to this). With a number: forward passes per optimizer step")
    p.add_argument("--samples", type=int, default=3,
                   help="Questions from the eval (or training) data to answer at every checkpoint; 0 = off")
    p.add_argument("--early-stop", type=int, default=0, metavar="N",
                   help="Stop when eval loss has not improved for N evaluations in a row; 0 = off")
    p.add_argument("--keep-last", action="store_true",
                   help="Save the last step as the adapter even if an earlier checkpoint had a lower eval loss")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=None, help="Default: same as --save-steps")
    p.add_argument("--resume", action="store_true",
                   help="Continue from the last checkpoint in --output, reusing that run's arguments")
    p.add_argument("--overwrite", action="store_true",
                   help="Delete checkpoints/outputs already in --output and start over")
    p.add_argument("--all-tokens", action="store_true",
                   help="Train on the full sequence instead of assistant responses only")
    p.add_argument("--instruction-part", default=None,
                   help="Text that starts a user turn. Default: detected from the model's chat template")
    p.add_argument("--response-part", default=None,
                   help="Text that starts an assistant reply. Default: detected from the chat template")
    p.add_argument("--attention-only", action="store_true",
                   help="Put the LoRA on the attention layers only, not the feed-forward (expert) layers: "
                        "a smaller adapter that needs less memory, so longer examples fit")
    p.add_argument("--reasoning-effort", default=None,
                   help="Inkling 2 only: the thinking level written into every training prompt "
                        "(none, minimal, low, medium, high, xhigh or 0-0.99). Default: none")
    p.add_argument("--no-offload-embedding", action="store_true")
    p.add_argument("--save-merged", action="store_true", help="Also save a merged 16-bit model (vLLM)")
    p.add_argument("--save-gguf", default=None, help="Also export GGUF, e.g. q4_k_m")
    args = p.parse_args()
    if args.resume:
        # Reuse the previous run's arguments; anything given on the command line still wins.
        prev = (read_status(args.output) or {}).get("args") or {}
        known = {a.dest for a in p._actions}
        p.set_defaults(**{k: v for k, v in prev.items()
                          if k in known and k not in ("resume", "overwrite", "output")})
        args = p.parse_args()
    if not args.data:
        p.error("--data is required" + (" (no previous run found in --output to resume)" if args.resume else ""))
    args.reasoning_effort = modelenv.effort_of(args.model, args.reasoning_effort)
    if args.batch_size != "auto":
        try:
            args.batch_size = int(args.batch_size)
            assert args.batch_size >= 1
        except (ValueError, AssertionError):
            p.error("--batch-size must be a positive number or 'auto'")
    return args


def read_status(out_dir):
    try:
        with open(os.path.join(out_dir, "status.json")) as f:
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


def check_inputs(args):
    """Fail in a second on a bad path or format, not after a minute of model loading."""
    for flag, path in (("--data", args.data), ("--eval-data", args.eval_data)):
        if path is None:
            continue
        if not os.path.isfile(path):
            sys.exit(f"{flag}: no such file: {path}")
        with open(path) as f:
            first = next((ln for ln in f if ln.strip()), None)
        try:
            row = json.loads(first) if first else None
        except ValueError:
            sys.exit(f"{flag}: {path} is not JSONL (first line is not valid JSON)")
        if not isinstance(row, dict) or not ("messages" in row or "text" in row):
            sys.exit(f'{flag}: each line of {path} needs a "messages" or a "text" field')


SAVED_RE = re.compile(r"checkpoint-\d+|lora|merged_16bit|gguf")


def prepare_output(args):
    """Returns the checkpoint dir to resume from, or None for a fresh start."""
    out = args.output
    prev = read_status(out) or {}
    if prev.get("state") in ("loading", "training", "saving") and pid_alive(prev.get("pid")):
        sys.exit(f"{out} is in use by a running training process (pid {prev['pid']})")
    entries = os.listdir(out) if os.path.isdir(out) else []
    if args.resume:
        # trainer_state.json is written last, so its presence means the checkpoint is complete
        steps = sorted(int(d.split("-")[1]) for d in entries if re.fullmatch(r"checkpoint-\d+", d)
                       and os.path.isfile(os.path.join(out, d, "trainer_state.json")))
        if steps:
            return os.path.join(out, f"checkpoint-{steps[-1]}")
        print(f"--resume: no complete checkpoint in {out}; starting from step 0")
        return None
    saved = sorted(d for d in entries if SAVED_RE.fullmatch(d))
    if saved:
        if not args.overwrite:
            sys.exit(f"{out} already holds {', '.join(saved)}.\n"
                     "Pass --resume to continue that run, --overwrite to delete them and start over, "
                     "or use a different name.")
        for d in saved:
            shutil.rmtree(os.path.join(out, d))
    return None


def probe_batch_size(model, length, vocab, effective, limit=0.85):
    """Largest batch (a divisor of `effective`, at most 8) whose forward+backward pass at `length` tokens
    stays under `limit` of the card's memory. Measured, not guessed, so it holds for any model. Anything
    unexpected falls back to 1, which always worked before this existed."""
    if not torch.cuda.is_available():
        return 1
    total = torch.cuda.get_device_properties(0).total_memory
    was_training = model.training
    chosen = 1
    try:
        model.train()
        for b in (8, 4, 2):
            if b > effective or effective % b:
                continue
            ok = False
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                ids = torch.randint(10, max(11, min(vocab, 30000)), (b, length), device=model.device)
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
                out.loss.backward()
                peak = torch.cuda.max_memory_allocated()
                ok = peak <= limit * total
                print(f"batch size {b} at {length} tokens: peak {peak / 1024**3:.1f} GB of "
                      f"{total / 1024**3:.1f} GB -> {'fits' if ok else 'too close'}", flush=True)
                del out, ids
            except torch.OutOfMemoryError:
                print(f"batch size {b} at {length} tokens: out of memory", flush=True)
            finally:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if ok:
                chosen = b
                break
    except Exception:
        print("could not measure a batch size; using 1")
        traceback.print_exc()
        chosen = 1
    finally:
        model.train(was_training)
        torch.cuda.reset_peak_memory_stats()
    return chosen


def fits_alone(model, length, vocab, headroom_gb=0.0):
    """Does one example of `length` tokens survive a forward+backward pass? Only an out-of-memory error
    counts as no; anything else unexpected is left for the real training loop to report.
    headroom_gb: memory to keep free on top, for models whose training loop needs more than this single
    pass shows (Inkling 2: a 1,800-token example passed here and still ran out of memory three steps in)."""
    if not torch.cuda.is_available():
        return True
    was_training = model.training
    try:
        model.train()
        torch.cuda.empty_cache()
        # the optimizer's own memory is not allocated yet: hold its size (8-bit Adam, two bytes per weight)
        held = torch.empty(2 * sum(p.numel() for p in model.parameters() if p.requires_grad) + int(headroom_gb * 1024**3),
                           dtype=torch.uint8, device=model.device)
        ids = torch.randint(10, max(11, min(vocab, 30000)), (1, length), device=model.device)
        model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss.backward()
        del held
        return True
    except torch.OutOfMemoryError:
        return False
    except Exception:
        traceback.print_exc()
        return True
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def clean_answer(text):
    """A reply without its reasoning block, for showing and scoring."""
    text = THINK_RE.sub("", text)
    return text.split("</think>")[-1].strip()


class Sampler(TrainerCallback):
    """At every checkpoint, answers a few fixed questions with the weights as they are right now and
    appends them to samples.jsonl, so you can read how the answers change as training goes on."""

    def __init__(self, out_dir, model, tok, examples, max_new_tokens=200, template=None):
        self.path = os.path.join(out_dir, "samples.jsonl")
        self.model, self.tok, self.examples, self.max_new_tokens = model, tok, examples, max_new_tokens
        self.template = template or {}
        self.done = set()

    def keep_up_to(self, step):
        rows = []
        if step and os.path.isfile(self.path):
            for line in open(self.path):
                try:
                    if json.loads(line).get("step", 0) <= step:
                        rows.append(line if line.endswith("\n") else line + "\n")
                except ValueError:
                    pass
        with open(self.path, "w") as f:
            f.writelines(rows)

    def sample(self, step):
        if step in self.done or not self.examples:
            return
        self.done.add(step)
        model, was_training = self.model, self.model.training
        items = []
        try:
            model.eval()
            for msgs, expected in self.examples:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.template)
                inputs = self.tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
                items.append({"prompt": next((m["content"] for m in reversed(msgs) if m["role"] == "user"), ""),
                              "expected": expected,
                              "answer": modelenv.answer_of(self.tok, ids[0][inputs["input_ids"].shape[1]:])})
            with open(self.path, "a") as f:
                f.write(json.dumps({"step": step, "time": time.time(), "items": items}) + "\n")
        except Exception:
            print(f"could not write sample answers at step {step} (training continues):")
            traceback.print_exc()
            self.examples = []   # do not try again every checkpoint
        finally:
            model.train(was_training)
            torch.cuda.empty_cache()

    def on_save(self, args, state, control, **kw):
        self.sample(state.global_step)


def pick_examples(path, n):
    """n chat examples spread over a JSONL file, each as (messages before the last reply, that reply)."""
    usable = []
    with open(path) as f:
        for line in f:
            try:
                msgs = json.loads(line).get("messages")
            except (ValueError, AttributeError):
                continue
            if msgs and msgs[-1].get("role") == "assistant" and any(m.get("role") == "user" for m in msgs[:-1]):
                usable.append(msgs)
    if not usable or n <= 0:
        return []
    idx = sorted({round(i * (len(usable) - 1) / max(n - 1, 1)) for i in range(n)})
    return [(usable[i][:-1], usable[i][-1]["content"]) for i in idx]


def _interrupt(signum, frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main():
    args = parse_args()
    check_inputs(args)
    checkpoint = prepare_output(args)
    resume_step = int(checkpoint.rsplit("-", 1)[1]) if checkpoint else None
    tracker = RunTracker(args.output, args, resume_step)
    # tmux kill-session sends SIGHUP, kill sends SIGTERM: record both as a clean stop, like Ctrl-C
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGHUP, _interrupt)
    try:
        run(args, tracker, checkpoint)
    except KeyboardInterrupt:
        tracker.write(state="stopped")
        print(f"\nstopped at step {tracker.status['step']}. Continue with: --output {args.output} --resume")
        sys.exit(130)
    except BaseException as e:
        tracker.write(state="failed", error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        raise


def run(args, tracker, checkpoint=None):
    inkling = modelenv.family(args.model) == "inkling"
    template = modelenv.template_kwargs(args.reasoning_effort)
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        full_finetuning=False,
        **({} if inkling else {"offload_embedding": not args.no_offload_embedding}),
    )

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=not args.attention_only,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # The model ships a processor (vision + text); text formatting uses its tokenizer.
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)

    def to_text(batch):
        if "text" in batch:
            return {"text": batch["text"]}
        return {"text": [
            text_tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False, **template)
            for m in batch["messages"]
        ]}

    def load(path):
        raw = load_dataset("json", data_files=path, split="train")
        return raw, raw.map(to_text, batched=True, remove_columns=raw.column_names)

    raw_train, train_ds = load(args.data)
    raw_eval, eval_ds = load(args.eval_data) if args.eval_data else (None, None)
    print(f"train examples: {len(train_ds)}")
    print("sample:\n" + train_ds[0]["text"][:1000])

    if args.batch_size == "auto":
        effective = max(1, args.grad_accum)
        if checkpoint:
            raise RuntimeError("cannot resume: the earlier run did not record the batch size it used")
        lengths = [len(x) for i in range(0, len(train_ds), 1000)
                   for x in text_tok(train_ds["text"][i:i + 1000], add_special_tokens=False)["input_ids"]]
        longest = max(8, min(max(lengths, default=8) + 2, args.max_seq_length))
        print(f"measuring the largest batch that fits (longest example: {longest} tokens)", flush=True)
        tracker.write(phase="Measuring batch size")
        b = probe_batch_size(model, longest, len(text_tok), effective)
        if b == 1 and not fits_alone(model, longest, len(text_tok), headroom_gb=0.75 if inkling else 0.0):
            hint = ""
            if inkling and not args.attention_only:
                lim = modelenv.inkling_limits()
                hint = (f" With Inkling 2 Mini on this card about {lim['all']} tokens fit, or "
                        f"about {lim['attention']} when only the attention layers are trained "
                        "(--attention-only).")
            raise RuntimeError(
                f"Your longest example ({longest} tokens) does not fit in GPU memory with this model, even one at a "
                f"time.{hint} Set a lower context limit (--max-seq-length): examples longer than it are cut off at the end.")
        args.batch_size, args.grad_accum = b, effective // b
        print(f"batch size {b} x {args.grad_accum} accumulation = {effective} examples per step", flush=True)
        tracker.write(args=vars(args))   # a resumed run must use the same numbers

    eval_steps = args.eval_steps or args.save_steps
    # the best checkpoint can only be kept if every evaluation is also a save
    track_best = eval_ds is not None and not args.keep_last and args.save_steps % eval_steps == 0
    extra = {}
    if args.batch_size > 1 and "group_by_length" in getattr(SFTConfig, "__dataclass_fields__", {}):
        extra["group_by_length"] = True   # similar lengths together: less padding per batch
    if track_best:
        extra.update(load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False)
    callbacks = [tracker]
    if args.early_stop > 0 and track_best:
        from transformers import EarlyStoppingCallback
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stop))
    sampler = None
    # Answering questions mid-training needs spare GPU memory of its own. On a model that nearly fills
    # the card (the 27B one) it tips the next training step over the edge, so it is only done when
    # there is clear room; the before/after check after training covers the other case.
    spare_gb = need_gb = 0.0
    if torch.cuda.is_available():
        spare_gb = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()) / 1024**3
    if torch.cuda.is_available():   # 10 GB on the 24 GB card where this rule was found, in proportion on others
        need_gb = 0.425 * torch.cuda.get_device_properties(0).total_memory / 1024**3
    if args.samples > 0 and spare_gb < need_gb:
        print(f"no sample answers during training: only {spare_gb:.1f} GB of GPU memory is spare with this model "
              f"({need_gb:.0f} GB needed). Use the before/after check once it has finished.")
        tracker.write(samples_skipped=f"only {spare_gb:.1f} GB of GPU memory spare")
    elif args.samples > 0:
        try:
            sampler = Sampler(args.output, model, text_tok, pick_examples(args.eval_data or args.data, args.samples),
                              max_new_tokens=200 + modelenv.thinking_budget(args.model, args.reasoning_effort),
                              template=template)
            sampler.keep_up_to(int(checkpoint.rsplit("-", 1)[1]) if checkpoint else 0)
            tracker.write(samples_from=args.eval_data or args.data, samples_held_out=bool(args.eval_data))
            callbacks.append(sampler)
        except Exception:
            traceback.print_exc()
            sampler = None

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=callbacks,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq_length,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=args.warmup_steps,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="linear",
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            output_dir=args.output,
            save_steps=args.save_steps,
            save_total_limit=3,
            eval_strategy="steps" if eval_ds is not None else "no",
            eval_steps=eval_steps,
            per_device_eval_batch_size=args.batch_size,  # the default (8) can run a 24GB card out of memory
            **extra,
            seed=3407,
            dataset_num_proc=1,
            report_to="none",
            include_num_input_tokens_seen=True,
        ),
    )

    if not args.all_tokens:
        ins, res = args.instruction_part, args.response_part
        if not (ins and res) and inkling:
            ins, res = "<|message_user|>", "<|message_model|>"   # as in Unsloth's Inkling guide
        if not (ins and res):
            from unsloth_zoo.dataset_utils import get_chat_template_parts
            ins, res = get_chat_template_parts(tokenizer)
            # Some templates (Qwen) pre-fill an empty <think> block after the reply marker. Real
            # examples put their own reasoning there, so the marker has to stop before it.
            res = res.split("<think>")[0]
        print(f"training on replies only: user turns start with {ins!r}, replies start with {res!r}")
        tracker.write(instruction_part=ins, response_part=res)
        trainer = train_on_responses_only(trainer, instruction_part=ins, response_part=res)
        if len(trainer.train_dataset) == 0:
            raise RuntimeError(
                f"No example has a reply to train on: the reply marker {res!r} was not found after tokenizing. "
                "Check that every example ends with an assistant message, set --instruction-part/--response-part, "
                "or pass --all-tokens to train on whole conversations.")

    try:
        stats = {"train": dataset_stats(raw_train, train_ds, trainer.train_dataset, text_tok,
                                        args.max_seq_length, samples=3)}
        if eval_ds is not None:
            stats["eval"] = dataset_stats(raw_eval, eval_ds, trainer.eval_dataset, text_tok,
                                          args.max_seq_length, samples=0)
            train_texts = set(train_ds["text"])
            stats["eval"]["also_in_train"] = sum(t in train_texts for t in eval_ds["text"])
        tracker.write_json("dataset.json", stats)
        t = stats["train"]
        print(f"dataset: {t['examples']} examples, {t['truncated']} truncated, "
              f"{t['trainable_tokens']} trainable tokens, {t['reasoning_pct']:.1f}% with reasoning")
    except Exception:  # stats are informational; never block training on them
        traceback.print_exc()

    if checkpoint:
        print(f"resuming from {checkpoint}")
    trainer.train(resume_from_checkpoint=checkpoint)

    # Eval runs every --eval-steps; make sure the final weights get a score too.
    if eval_ds is not None and not any(
            "eval_loss" in h and h.get("step") == trainer.state.global_step for h in trainer.state.log_history):
        trainer.evaluate()

    best = {}
    if track_best and trainer.state.best_model_checkpoint:
        best_step = int(trainer.state.best_model_checkpoint.rsplit("-", 1)[1])
        best = {"best_step": best_step, "best_eval_loss": trainer.state.best_metric,
                "stopped_early": trainer.state.global_step < trainer.state.max_steps}
        print(f"lowest eval loss {trainer.state.best_metric:.4f} was at step {best_step}; "
              f"the saved adapter is from that step" + (" (stopped early)" if best["stopped_early"] else ""))
    if sampler:
        sampler.sample(best.get("best_step") or trainer.state.global_step)

    peak = torch.cuda.max_memory_reserved() / 1024**3
    print(f"peak VRAM reserved: {peak:.2f} GB")
    tracker.write(state="saving", peak_vram_gb=peak, **best)

    lora_dir = f"{args.output}/lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)
    print(f"saved LoRA adapter to {lora_dir}")

    if args.save_merged:
        model.save_pretrained_merged(f"{args.output}/merged_16bit", tokenizer, save_method="merged_16bit")
    if args.save_gguf:
        model.save_pretrained_gguf(f"{args.output}/gguf", tokenizer, quantization_method=args.save_gguf)
    tracker.write(state="finished", finished=time.time())


if __name__ == "__main__":
    main()
