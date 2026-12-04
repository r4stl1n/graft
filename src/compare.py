"""Before/after check for a training run: asks the untouched model and the trained adapter the same
few questions from your data and saves both answers next to what the data says the answer should be.

  ./graft compare --run my-run --data data/eval.jsonl
  ./graft compare --run my-run --data data/eval.jsonl --score 100   # also score up to 100 examples
  -> runs/my-run/compare.json

  ./graft compare --run my-run --data data/eval.jsonl --score 100 --judge   # and have a model grade them

Scores: "exact" is the share of answers identical to the wanted one (ignoring case, spacing and final
punctuation); "overlap" is the average share of words in common (F1), which is kinder to long answers.
--judge adds a grade from 1 to 5 for how well each answer matches the wanted one in meaning, given by the
untouched base model (or --judge-model). Use it for open-ended answers, where a correct reply rarely uses
the reference's words. The judge is a model of the same family as the one being graded, so read its
grades as a comparison between before and after, not as an absolute mark.
"""

import argparse
import gc
import json
import os
import re
import sys
from collections import Counter

import modelenv

from unsloth import FastModel  # must be imported before transformers
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick_examples(path, n, tools=None):
    """n examples spread over the file, each as (messages up to the last reply, that reply, its tool
    definitions). With tool calls in an example, the model is asked for the final answer after the tool
    results. tools: the definitions for examples that carry none."""
    usable = []
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
                msgs = row.get("messages")
            except (ValueError, AttributeError):
                continue
            if (msgs and msgs[-1].get("role") == "assistant" and isinstance(msgs[-1].get("content"), str)
                    and msgs[-1]["content"].strip() and any(m.get("role") == "user" for m in msgs[:-1])):
                usable.append((msgs, row.get("tools") or tools))
    if not usable:
        return []
    idx = sorted({round(i * (len(usable) - 1) / max(n - 1, 1)) for i in range(n)})
    return [(usable[i][0][:-1], usable[i][0][-1]["content"], usable[i][1]) for i in idx]


def clean(text):
    """A reply without its reasoning block."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.split("</think>")[-1].strip()


def normal(text):
    return re.sub(r"[\s]+", " ", str(text).lower()).strip().rstrip(".!?,;:")


def overlap(answer, wanted):
    a, w = normal(answer).split(), normal(wanted).split()
    if not a or not w:
        return float(a == w)
    common = sum((Counter(a) & Counter(w)).values())
    if not common:
        return 0.0
    p, r = common / len(a), common / len(w)
    return 2 * p * r / (p + r)


def summary(answers_, wanted):
    n = len(wanted)
    return {"exact": sum(normal(a) == normal(w) for a, w in zip(answers_, wanted)) / n,
            "overlap": sum(overlap(a, w) for a, w in zip(answers_, wanted)) / n}


GRADE = """Grade how well an answer matches the reference answer to a question. Judge the meaning, not the wording: \
the same content in different words is a full match; missing, extra-but-wrong or incorrect content lowers the grade.

Question:
{q}

Reference answer:
{ref}

Answer to grade:
{cand}

Reply with a single digit from 1 (wrong or unrelated) to 5 (same meaning as the reference), then a dash and one \
short reason."""


def grade(judge_model, items, max_seq_length):
    """Adds judge_base / judge_tuned (1-5, None if the judge's reply had no digit) and the reasons to each item."""
    cut = lambda t: str(t)[:3000]
    prompts = [[{"role": "user", "content": GRADE.format(q=cut(it["prompt"]), ref=cut(it["expected"]), cand=cut(it[k]))}]
               for it in items for k in ("base", "tuned")]
    replies = answers(judge_model, prompts, 60, max_seq_length, modelenv.effort_of(judge_model))
    for i, it in enumerate(items):
        for j, k in enumerate(("base", "tuned")):
            reply = replies[2 * i + j]
            m = re.search(r"[1-5]", reply)
            it[f"judge_{k}"] = int(m.group()) if m else None
            it[f"judge_{k}_why"] = reply[m.end():].lstrip(" -:—.").strip()[:200] if m else reply[:200]
    mean = lambda k: (lambda v: sum(v) / len(v) if v else None)([it[k] for it in items if it[k] is not None])
    return {"base": mean("judge_base"), "tuned": mean("judge_tuned"), "by": judge_model,
            "ungraded": sum(it[f"judge_{k}"] is None for it in items for k in ("base", "tuned"))}


def answers(path, prompts, max_new_tokens, max_seq_length, effort=None, tools=None):
    """effort: Inkling's reasoning level (None for other models). Its reasoning gets extra tokens on top of
    max_new_tokens, so an answer is not cut off before it starts.
    tools: the tool definitions of each prompt, in the same order (None = no tools anywhere)."""
    model, processor = FastModel.from_pretrained(model_name=path, max_seq_length=max_seq_length, load_in_4bit=True)
    FastModel.for_inference(model)
    tok = getattr(processor, "tokenizer", processor)
    template, budget = modelenv.template_kwargs(effort), max_new_tokens + modelenv.thinking_budget(path, effort)
    out = []
    for i, msgs in enumerate(prompts):
        text = modelenv.render(tok, msgs, tools[i] if tools else None, add_generation_prompt=True, **template)
        inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=budget, do_sample=False)
        out.append(modelenv.answer_of(tok, ids[0][inputs["input_ids"].shape[1]:]))
        if len(out) % 10 == 0:
            print(f"  {len(out)} of {len(prompts)}", flush=True)
    del model, processor, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True, help="JSONL to take the questions from")
    p.add_argument("--held-out", action="store_true", help="the data was not used for training")
    p.add_argument("--n", type=int, default=3, help="examples to show")
    p.add_argument("--score", type=int, default=0, metavar="N", help="also score up to N examples (0 = just --n)")
    p.add_argument("--judge", action="store_true", help="also have a model grade every answer from 1 to 5")
    p.add_argument("--judge-model", help="4-bit model that grades (default: the run's untouched base model)")
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--tools", metavar="FILE",
                   help="JSON file with tool definitions for examples that carry none (default: the run's)")
    args = p.parse_args()

    run_dir = os.path.join(ROOT, "runs", args.run)
    try:
        st = json.load(open(os.path.join(run_dir, "status.json")))
    except (OSError, ValueError):
        sys.exit(f"no run named {args.run}")
    adapter = os.path.join(run_dir, "lora")
    if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
        sys.exit(f"{args.run} has not saved an adapter")
    base = (st.get("args") or {}).get("model")
    try:
        tools = modelenv.load_tools(args.tools) if args.tools else modelenv.run_tools(args.run)
    except (OSError, ValueError) as e:
        sys.exit(f"--tools: {e}")
    picked = pick_examples(args.data, max(args.n, args.score), tools)
    if not picked:
        sys.exit(f"{args.data} has no chat examples ending in an assistant reply")
    prompts, tool_sets = [m for m, _, _ in picked], [t for _, _, t in picked]
    seq = max((st.get("args") or {}).get("max_seq_length") or 2048, 2048)

    effort = modelenv.effort_of(base, None, run=args.run)   # Inkling: the level the run was trained with
    print(f"== asking the untouched model ({base})", flush=True)
    before = answers(base, prompts, args.max_new_tokens, seq, effort, tool_sets)
    print("== asking the trained adapter", flush=True)
    after = answers(adapter, prompts, args.max_new_tokens, seq, effort, tool_sets)

    items = [{"prompt": next(str(m["content"]) for m in reversed(msgs) if m["role"] == "user"),
              "expected": exp, "base": b, "tuned": a}
             for (msgs, exp, _), b, a in zip(picked, before, after)]
    wanted = [exp for _, exp, _ in picked]
    score = {"n": len(items), "base": summary(before, wanted), "tuned": summary(after, wanted)}
    if args.judge:
        print(f"== grading the answers with {args.judge_model or base}", flush=True)
        score["judge"] = grade(args.judge_model or base, items, seq)
    # show a spread of --n examples, not just the first ones
    shown = sorted({round(i * (len(items) - 1) / max(args.n - 1, 1)) for i in range(min(args.n, len(items)))})
    with open(os.path.join(run_dir, "compare.json"), "w") as f:
        json.dump({"data": args.data, "held_out": args.held_out, "base": base, "score": score,
                   "items": [items[i] for i in shown], "all": items if len(items) > len(shown) else None}, f, indent=1)
    print(f"\nscore on {score['n']} examples   exact: {score['base']['exact']:.0%} -> {score['tuned']['exact']:.0%}"
          f"   overlap: {score['base']['overlap']:.0%} -> {score['tuned']['overlap']:.0%}")
    if score.get("judge") and score["judge"]["base"] is not None and score["judge"]["tuned"] is not None:
        print(f"judged grade (1-5): {score['judge']['base']:.2f} -> {score['judge']['tuned']:.2f}")
    for it in [items[i] for i in shown]:
        print(f"\nQ: {it['prompt'][:200]}\n  expected: {it['expected'][:200]}\n  before:   {it['base'][:200]}\n"
              f"  after:    {it['tuned'][:200]}")


if __name__ == "__main__":
    main()
