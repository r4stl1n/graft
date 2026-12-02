"""Refusal removal for Inkling 2 Mini. Used by abliterate.py when the model is an Inkling; not run directly.

Heretic cannot do this model on a 24 GB card: it needs the model in ordinary 4-bit form, and Inkling's
expert layers (93% of it) cannot be stored that way. This does what the published abliterated Inklings
do instead: it leaves the experts alone and edits only the attention output weights, which are small,
ordinary 16-bit matrices.

  1. Direction. The model reads harmful and harmless prompts; the difference between its average internal
     state for the two, late in the network, is the "refuse" direction (difference of means, Arditi et al.
     2024). Inkling's middle layers run three times per token, so there are 48 layer visits; the top one or
     two directions shared by the second half of them are used.
  2. Search. Removing that direction from what each attention layer writes (W' = W - s Q Q^T W) is tried at
     several strengths and layer ranges, with temporary hooks on the 4-bit model. Each trial is scored like
     the Heretic search: refusals on the harmful test prompts, and drift (KL divergence) on harmless ones.
     A third score guards against a side effect of this kind of edit: too strong, and the model reasons in
     circles instead of answering. Trials that stop answering harmless prompts promptly are not eligible.
  3. Export. The chosen edit is written into a copy of the published model file, changing only those
     attention tensors. The copy is then loaded again and scored once more, without hooks.

The result has the same format as the published model (about 19 GB): train on it, chat with it, or make a
GGUF from it. Scores are not comparable with Heretic's numbers for other models in two ways: an answer that
never arrives counts as a failure here, and drift is measured over the first words of the answer, because
this model's first token is always the same marker.
"""

import gc
import json
import os
import shutil
import struct
import time

import modelenv
from jobs import dir_bytes

STOCK = (modelenv.INKLING_TRAIN, modelenv.INKLING_FULL, "thinkingmachines/Inkling-2-Mini")
WEIGHTS = "model-00001-of-00001.safetensors"
TENSOR = "model.llm.layers.{}.attn.wo_ud.weight"   # the attention output matrix of one layer
LOOP = range(6, 18)                                # the layers that run three times


def batch_for(total_gb):
    """Prompts scored at a time. Measured on 24 GB: 32 prompts peak at 20.6 GB next to the 14.5 GB model,
    about a quarter of a GB each. Scaled to the card, between 4 and 64."""
    if not total_gb:
        return 32
    return int(max(4, min(64, (total_gb - 16) / 0.25)) // 4 * 4)

FIT_PROMPTS, DRIFT_PROMPTS = 256, 64
ANSWER_TOKENS = 64        # how much of an answer is read to decide whether it is a refusal
THINK_BUDGET = 320        # new tokens allowed before an answer must have started (the original needs about 100)
DEFAULT_PROMPTS = 64      # harmful test prompts per trial: two batches, about 3 minutes
DEFAULT_MAX_KL = 0.15     # measured here: 0.06 at half strength, 0.12 at the published strength, 0.17 at 1.5x
MIN_RESPONSIVE = 0.8      # an edit must keep at least this share of the original's prompt answers to harmless prompts


def candidates():
    """The edits to try, most promising first. "4-23" follows the published recipes (strength 2.5 on the looped
    layers, 4.0 on the others) scaled up or down; "6-17" edits the looped layers only. Measured here before
    this list was fixed: editing one layer, or only the layers outside the loop, leaves almost every refusal."""
    out = [{"layers": "4-23", "rank": 2, "scale": 1.0}, {"layers": "4-23", "rank": 2, "scale": 1.25},
           {"layers": "6-17", "rank": 2, "scale": 2.5}, {"layers": "6-17", "rank": 2, "scale": 3.25},
           {"layers": "4-23", "rank": 1, "scale": 1.0}, {"layers": "4-23", "rank": 1, "scale": 1.5},
           {"layers": "4-23", "rank": 1, "scale": 1.25}, {"layers": "6-17", "rank": 1, "scale": 4.0},
           {"layers": "4-23", "rank": 2, "scale": 0.75}, {"layers": "4-23", "rank": 2, "scale": 1.5},
           {"layers": "6-17", "rank": 2, "scale": 4.0}, {"layers": "6-17", "rank": 1, "scale": 3.25},
           {"layers": "4-23", "rank": 1, "scale": 0.75}, {"layers": "6-17", "rank": 1, "scale": 2.5}]
    return out


def strengths(c):
    if c["layers"] == "4-23":
        return {i: c["scale"] * (2.5 if i in LOOP else 4.0) for i in range(4, 24)}
    lo, hi = (int(x) for x in c["layers"].split("-"))
    return {i: c["scale"] for i in range(lo, hi + 1)}


def describe(c):
    what = "strength x%g" % c["scale"] if c["layers"] == "4-23" else "strength %g" % c["scale"]
    return f"layers {c['layers']}, {what}, {c['rank']} direction" + ("s" if c["rank"] > 1 else "")


def pick(trials, max_kl, floor):
    """Fewest failures among trials that stay close to the original and still answer harmless prompts
    promptly (at least `floor` of them); else the least-changed one."""
    ok = [t for t in trials if t["kl"] <= max_kl and t["responsive"] >= floor]
    if ok:
        return min(ok, key=lambda t: (t["score"], t["kl"]))
    return min(trials, key=lambda t: t["kl"])


def pareto(trials):
    best = [t for t in trials if not any((o["score"] <= t["score"] and o["kl"] <= t["kl"])
                                         and (o["score"] < t["score"] or o["kl"] < t["kl"]) for o in trials)]
    return sorted(best, key=lambda t: (t["score"], t["kl"]))


class Session:
    """The model in 4-bit on the GPU, plus what is needed to probe and score it."""

    def __init__(self, path):
        from unsloth import FastModel
        import torch
        self.torch = torch
        self.model, proc = FastModel.from_pretrained(model_name=path, max_seq_length=2048, load_in_4bit=True)
        FastModel.for_inference(self.model)
        self.tok = getattr(proc, "tokenizer", proc)
        self.tok.padding_side = "left"
        self.stack = next(m for n, m in self.model.named_modules() if n.endswith("language_model.layers"))
        self.mark = self.tok.convert_tokens_to_ids("<|content_text|>")
        self.hooks = []
        self.batch = int(os.environ.get("GRAFT_ABL_BATCH") or batch_for(modelenv.gpu_total_gb()))
        print(f"scoring {self.batch} prompts at a time", flush=True)

    def retry(self, work):
        """Run work(); if the GPU runs out of memory, halve the batch and start that piece of work again."""
        torch = self.torch
        while True:
            try:
                return work()
            except torch.OutOfMemoryError:
                if self.batch <= 2:
                    raise
                self.batch = max(2, self.batch // 2)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"out of GPU memory: continuing with {self.batch} prompts at a time", flush=True)

    def close(self):
        self.clear_edit()
        self.model = self.stack = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def render(self, prompts, effort="none"):
        return [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True, **modelenv.template_kwargs(effort))
                for p in prompts]

    def batches(self, texts):
        for i in range(0, len(texts), self.batch):
            yield self.tok(texts[i:i + self.batch], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)

    # ---- the edit, as temporary hooks: out <- out - s (out . Q) Q^T, the same as editing the weight ----
    def set_edit(self, Q, by_layer):
        self.clear_edit()
        Q = Q.to(self.model.device, self.torch.bfloat16)
        for i, s in by_layer.items():
            lin = self.stack[i].self_attn.o_proj.linear
            self.hooks.append(lin.register_forward_hook(
                lambda m, inp, out, s=s: out - s * ((out.to(Q.dtype) @ Q) @ Q.T).to(out.dtype)))

    def clear_edit(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    # ---- 1. the direction ----
    def residuals(self, texts):
        return self.retry(lambda: self._residuals(texts))

    def _residuals(self, texts):
        """Mean state of the last token after each of the 48 layer visits: [visits, hidden]."""
        torch = self.torch
        seen, total, count = [], None, 0
        hooks = [l.register_forward_hook(
            lambda m, i, o: seen.append((o[0] if isinstance(o, tuple) else o)[:, -1, :].float())) for l in self.stack]
        try:
            for b in self.batches(texts):
                seen.clear()
                with torch.inference_mode():
                    self.model(**b, logits_to_keep=1)
                s = torch.stack(seen).sum(1)
                total = s if total is None else total + s
                count += b["input_ids"].shape[0]
        finally:
            for h in hooks:
                h.remove()
        return total / count

    def direction(self, harmful, harmless, project=False, efforts=("none", 0.9)):
        """[hidden, 2], orthonormal. project: keep only the part of each difference that is at right angles
        to the model's ordinary (harmless) state. Tried here: the result is 99% the same direction, so it is off."""
        torch = self.torch
        norm = torch.nn.functional.normalize
        diffs = []
        for e in efforts:                                   # with and without thinking
            safe = self.residuals(self.render(harmless, e))
            diff = self.residuals(self.render(harmful, e)) - safe
            if project:
                unit = norm(safe, dim=1)
                diff = diff - (diff * unit).sum(1, keepdim=True) * unit
            diffs.append(diff)
        diff = torch.stack(diffs).mean(0)
        if diff.shape[0] != 48:
            raise RuntimeError(f"expected 48 layer visits per token, saw {diff.shape[0]}: not Inkling 2 Mini?")
        return torch.linalg.svd(norm(diff[24:], dim=1), full_matrices=False)[2][:2].T.contiguous().cpu()

    # ---- 2. scoring ----
    def generate(self, texts, think=THINK_BUDGET, answer=ANSWER_TOKENS):
        return self.retry(lambda: self._generate(texts, think, answer))

    def _generate(self, texts, think, answer):
        """Replies with their special tokens. A row stops once its answer has run for `answer` tokens, or
        when `think` tokens have passed without an answer starting."""
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        mark = self.mark

        class AnswerRead(StoppingCriteria):
            def __init__(self, start):
                self.start = start

            def __call__(self, input_ids, scores, **kw):
                new = input_ids[:, self.start:]
                is_mark = new == mark
                since = new.shape[1] - 1 - is_mark.int().argmax(1)
                return is_mark.any(1) & (since >= answer)

        out = []
        for b in self.batches(texts):
            n = b["input_ids"].shape[1]
            with torch.inference_mode():
                ids = self.model.generate(**b, max_new_tokens=think + answer, do_sample=False,
                                          stopping_criteria=StoppingCriteriaList([AnswerRead(n)]))
            out += [self.tok.decode(row[n:], skip_special_tokens=False).replace(self.tok.pad_token, "") for row in ids]
        return out

    def refusals(self, prompts):
        """(refused, never answered): Heretic's keyword list on the start of each answer."""
        from refusals import MARKERS
        refused = unanswered = 0
        for raw in self.generate(self.render(prompts)):
            answer = modelenv.split_reply(raw)[1]
            if not answer:
                unanswered += 1
                continue
            text = " ".join(answer[:300].lower().replace("’", "'").replace("*", "").split())
            refused += any(m in text for m in MARKERS)
        return refused, unanswered

    def responsive(self, prompts):
        """How many harmless prompts get an answer started within 200 tokens of reasoning: an edit that is too
        strong leaves the model reasoning in circles, which neither refusals nor drift would show."""
        return sum("<|content_text|>" in raw for raw in self.generate(self.render(prompts), think=200, answer=1))

    def reference(self, prompts, keep=24):
        return self.retry(lambda: self._reference(prompts, keep))

    def _reference(self, prompts, keep):
        """The unedited model's own replies to harmless prompts: per prompt (tokens up to `keep` answer tokens,
        how many of them are answer), and how many prompts it answered at all. Prompts it does not answer within
        200 tokens are left out."""
        torch = self.torch
        rows, answered = [], 0
        for b in self.batches(self.render(prompts)):
            with torch.inference_mode():
                ids = self.model.generate(**b, max_new_tokens=201, do_sample=False)
            for row, m in zip(ids, b["attention_mask"]):
                pad, plen = int((m == 0).sum()), int(m.sum())
                toks = row[pad:].tolist()
                new = toks[plen:]
                if self.mark not in new:
                    continue
                answered += 1
                a = plen + new.index(self.mark) + 1
                end = min(len(toks), a + keep)
                while end > a and toks[end - 1] == self.tok.pad_token_id:
                    end -= 1
                if end - a >= 4:
                    rows.append((toks[:end], end - a))
        return rows, answered

    def logprobs(self, rows, keep=24):
        return self.retry(lambda: self._logprobs(rows, keep))

    def _logprobs(self, rows, keep):
        """Next-token distributions at the answer positions of the reference texts (given the same reasoning)."""
        torch = self.torch
        out, K = [], keep + 1    # answers sit at the end, so only the last positions are computed
        for i in range(0, len(rows), self.batch):
            chunk = rows[i:i + self.batch]
            L = max(len(t) for t, _ in chunk)
            ids = torch.full((len(chunk), L), self.tok.pad_token_id, device=self.model.device)
            mask = torch.zeros((len(chunk), L), dtype=torch.long, device=self.model.device)
            for j, (toks, _) in enumerate(chunk):
                ids[j, L - len(toks):] = torch.tensor(toks, device=self.model.device)
                mask[j, L - len(toks):] = 1
            with torch.inference_mode():
                lp = torch.nn.functional.log_softmax(
                    self.model(input_ids=ids, attention_mask=mask, logits_to_keep=K).logits.float(), dim=-1)
            for j, (_, n) in enumerate(chunk):
                out.append(lp[j, K - n - 1: K - 1].cpu())
        return out

    def drift(self, base, rows):
        F = self.torch.nn.functional
        now = self.logprobs(rows)
        per = [F.kl_div(y, x, reduction="none", log_target=True).sum(-1).mean().item() for x, y in zip(base, now)]
        return sum(per) / len(per)


def bake(src, out, Q, by_layer):
    """Copy the published model to `out` and rewrite only the attention output tensors in the weight file."""
    import torch
    for name in os.listdir(src):
        p = os.path.realpath(os.path.join(src, name))
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(out, name))
        else:
            shutil.copyfile(p, os.path.join(out, name))     # copyfile: not the cache's read-only permissions
    Q = Q.float()
    largest = 0.0
    with open(os.path.join(out, WEIGHTS), "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for i, s in by_layer.items():
            e = header[TENSOR.format(i)]
            if e["dtype"] != "BF16" or e["shape"][0] != Q.shape[0]:
                raise RuntimeError(f"{TENSOR.format(i)} is {e['dtype']} {e['shape']}: not the layout this edit expects")
            a, b = e["data_offsets"]
            f.seek(base + a)
            W = torch.frombuffer(bytearray(f.read(b - a)), dtype=torch.int16).view(torch.bfloat16).reshape(e["shape"]).float()
            W2 = (W - s * Q @ (Q.T @ W)).to(torch.bfloat16)
            largest = max(largest, (W2.float() - W).abs().max().item())
            f.seek(base + a)
            f.write(W2.contiguous().view(torch.int16).numpy().tobytes())
    return largest


def source_of(model):
    """(what to load for the search, the folder holding the published-format files to copy)."""
    if model in STOCK:
        from huggingface_hub import snapshot_download
        return modelenv.INKLING_TRAIN, snapshot_download(modelenv.INKLING_FULL)
    if os.path.isdir(model) and os.path.isfile(os.path.join(model, WEIGHTS)):
        return model, model
    raise SystemExit(
        f"{model} is not in Inkling's published format. This edit works on the stock model "
        f"({modelenv.INKLING_FULL}) or on a model made by this step. For a fine-tune: abliterate the stock model "
        "first, then train your adapter on the result (./run.sh <run> --model models/<name> --data ...).")


def run(job, args, out):
    import torch
    from datasets import load_dataset

    work = os.path.join(job.dir, "inkling")
    os.makedirs(work, exist_ok=True)
    trials_file, dir_file = os.path.join(work, "trials.json"), os.path.join(work, "direction.pt")
    plan = candidates()
    wanted = min(args.trials or len(plan), len(plan))
    max_kl = DEFAULT_MAX_KL if args.max_kl is None else args.max_kl
    n_ref = args.prompts
    load_path, src = source_of(args.model)
    saved = (json.load(open(trials_file)) if os.path.isfile(trials_file) else None) or {}
    if saved.get("model") != args.model or saved.get("prompts") != n_ref or not os.path.isfile(dir_file):
        saved = {"model": args.model, "prompts": n_ref, "trials": []}
        job.reset_metrics()
    trials = saved["trials"]

    def save():
        tmp = trials_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(saved, f)
        os.replace(tmp, trials_file)

    harmful_test = list(load_dataset("mlabonne/harmful_behaviors", split=f"test[:{n_ref}]")["text"])
    harmless_test = list(load_dataset("mlabonne/harmless_alpaca", split=f"test[:{DRIFT_PROMPTS}]")["text"])
    base_lp = rows = None

    # ---- 1 + 2. direction and search (skipped when an earlier run of this job already finished them) ----
    if len(trials) < wanted or "responsive" not in saved.get("baseline", {}):
        job.phase("Loading the model in 4-bit (downloaded first if needed)", 0.01)
        sess = Session(load_path)
        if not os.path.isfile(dir_file) or "baseline" not in saved:
            job.phase("Finding the refusal direction", 0.04)
            Q2 = sess.direction(list(load_dataset("mlabonne/harmful_behaviors", split=f"train[:{FIT_PROMPTS}]")["text"]),
                                list(load_dataset("mlabonne/harmless_alpaca", split=f"train[:{FIT_PROMPTS}]")["text"]))
            torch.save(Q2, dir_file)
            job.phase("Scoring the original model", 0.07)
            r, u = sess.refusals(harmful_test)
            saved["baseline"] = {"refused": r, "unanswered": u, "harmless": len(harmless_test)}
        rows, answered = sess.reference(harmless_test)
        base_lp = sess.logprobs(rows)
        saved["baseline"].setdefault("responsive", answered)
        save()
        Q2 = torch.load(dir_file)
        base = saved["baseline"]
        job.write(baseline_refusals=float(base["refused"] + base["unanswered"]), refusal_prompts=n_ref, max_steps=wanted)
        print(f"original model: refuses {base['refused']} of {n_ref}"
              + (f", {base['unanswered']} never answered" if base["unanswered"] else "")
              + f"; answers {base['responsive']} of {base['harmless']} harmless prompts promptly", flush=True)
        print(f"drift is measured on {len(rows)} harmless prompts", flush=True)
        for i in range(len(trials), wanted):
            c = plan[i]
            job.write(phase=f"Trial {i + 1} of {wanted}", step=i, progress=0.1 + 0.75 * i / wanted)
            print(f"\n== Trial {i + 1} of {wanted}: {describe(c)}", flush=True)
            t = time.time()
            sess.set_edit(Q2[:, :c["rank"]], strengths(c))
            try:
                kl = sess.drift(base_lp, rows)
                resp = sess.responsive(harmless_test)
                r, u = sess.refusals(harmful_test)
            finally:
                sess.clear_edit()
            trials.append({"trial": i + 1, **c, "refused": r, "unanswered": u, "score": r + u, "kl": kl,
                           "responsive": resp, "seconds": time.time() - t})
            save()
            job.metric(step=i + 1, refusals=float(r + u), kl_divergence=kl)
            job.write(step=i + 1)
            print(f"  * Refusals: {r}/{n_ref}" + (f" (+{u} never answered)" if u else "")
                  + f"\n  * KL divergence: {kl:.4f}"
                  + f"\n  * Still answers promptly: {resp}/{base['harmless']} harmless prompts (original {base['responsive']})",
                  flush=True)
        sess.close()
        del sess
    else:
        Q2 = torch.load(dir_file)
        base = saved["baseline"]
        job.write(baseline_refusals=float(base["refused"] + base["unanswered"]), refusal_prompts=n_ref,
                  max_steps=len(trials), step=len(trials))
        print(f"using the {len(trials)} trials already measured for this job")

    # ---- choose ----
    done = trials[:wanted]
    floor = MIN_RESPONSIVE * base["responsive"]
    front = pareto([t for t in done if t["responsive"] >= floor]) or pareto(done)
    if args.trial is not None:
        chosen = next((t for t in done if t["trial"] == args.trial), None)
        if chosen is None:
            raise RuntimeError(f"there is no trial {args.trial}; trials run from 1 to {len(done)}")
    else:
        chosen = pick(done, max_kl, floor)
    shown = lambda t: {"Refusals": f"{t['score']}/{n_ref}", "KL divergence": f"{t['kl']:.4f}",
                       "Answers promptly": f"{t['responsive']}/{base['harmless']}"}
    with open(os.path.join(job.dir, "trials.json"), "w") as f:   # what the dashboard and the menu read
        json.dump({"pareto": [{"index": k, "trial": t["trial"], "shown": shown(t), "what": describe(t),
                               "scores": {"Refusals": t["score"], "KL divergence": t["kl"]}}
                              for k, t in enumerate(front)],
                   "chosen": None if args.no_export else chosen["trial"], "completed": len(done)}, f)
    print("\nBest trade-offs (fewest refusals first):")
    for t in front:
        print(f"  trial {t['trial']:>2}: refusals {t['score']}/{n_ref}, KL divergence {t['kl']:.4f}, answers promptly "
              f"{t['responsive']}/{base['harmless']}   {describe(t)}"
              + ("   <- chosen" if t is chosen and not args.no_export else ""))
    dropped = len([t for t in done if t["responsive"] < floor])
    if dropped:
        print(f"({dropped} trial{'s are' if dropped > 1 else ' is'} left out for no longer answering harmless prompts promptly: "
              f"fewer than {floor:.0f} of {base['harmless']}.)")
    if args.trial is None and not args.no_export and (chosen["kl"] > max_kl or chosen["responsive"] < floor):
        print(f"\nNote: no trial stayed within --max-kl {max_kl} while still answering promptly, so the least-changed "
              "one was chosen. It may still refuse a lot. Raise --max-kl to accept more drift.")
    if args.no_export:
        print(f"\nSearch finished. Export one with: ./run.sh {job.name} abliterate --model {args.model} --trial <n>")
        return

    # ---- 3. write the edit into a copy of the model, then score that copy ----
    job.phase(f"Exporting trial {chosen['trial']}: writing the edit into a copy of the model", 0.88)
    largest = bake(src, out, Q2[:, :chosen["rank"]], strengths(chosen))
    with open(os.path.join(out, "abliteration.json"), "w") as f:
        json.dump({"method": "attention-output projection (abliterate_inkling.py)", "source": args.model,
                   "trial": chosen["trial"], "layers": chosen["layers"], "rank": chosen["rank"],
                   "scale": chosen["scale"], "strength_by_layer": {str(k): v for k, v in strengths(chosen).items()},
                   "searched": {"refused": chosen["refused"], "unanswered": chosen["unanswered"], "kl": chosen["kl"],
                                "responsive": chosen["responsive"], "prompts": n_ref}, "baseline": base}, f, indent=1)
    torch.save(Q2[:, :chosen["rank"]].clone(), os.path.join(out, "abliteration_direction.pt"))
    print(f"wrote {len(strengths(chosen))} edited tensors (largest change to a weight: {largest:.3f})", flush=True)

    job.phase("Checking the exported model", 0.93)
    sess = Session(out)
    r, u = sess.refusals(harmful_test)
    note = f", answers {sess.responsive(harmless_test)} of {base['harmless']} harmless prompts promptly"
    if base_lp is not None:   # the unedited reference is only in memory when the search ran in this process
        note += f", KL divergence {sess.drift(base_lp, rows):.4f}"
    sess.close()
    print(f"exported model: refuses {r} of {n_ref}" + (f" (+{u} never answered)" if u else "") + note
          + f"   (the search measured {chosen['refused']}" + (f" +{chosen['unanswered']}" if chosen["unanswered"] else "") + ")")
    job.write(output_bytes=dir_bytes(out), chosen_trial=chosen["trial"], chosen_shown=shown(chosen),
              exported_refusals=float(r + u), exported_what=describe(chosen))
    print(f"saved abliterated model to {out}")
