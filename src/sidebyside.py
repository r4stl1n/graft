"""Ask one question, read several answers next to each other: the untouched model, checkpoints, the adapter.

  ./graft sidebyside --run my-run                      # base + up to two checkpoints + the final adapter
  ./graft sidebyside --run my-run --prompt "..."       # one question, then exit
  ./graft sidebyside --base unsloth/x-bnb-4bit --adapter runs/a/lora --adapter runs/b/lora

The base model is loaded once; adapters are small and are switched on top of it, so comparing four
versions costs the memory of one. All adapters must have been trained on the same base model.
"""

import argparse
import json
import os
import re
import sys

import modelenv

from unsloth import FastModel  # must be imported before transformers
import torch
from peft import PeftModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.split("</think>")[-1].strip()


def adapters_of(run):
    run_dir = os.path.join(ROOT, "runs", run)
    cks = sorted((d for d in os.listdir(run_dir) if re.fullmatch(r"checkpoint-\d+", d)
                  and os.path.isfile(os.path.join(run_dir, d, "adapter_config.json"))),
                 key=lambda d: int(d.split("-")[1]))
    picked = cks[:1] + cks[-1:] if len(cks) > 2 else cks      # earliest and latest kept
    out = [(d, os.path.join(run_dir, d)) for d in dict.fromkeys(picked)]
    if os.path.isfile(os.path.join(run_dir, "lora", "adapter_config.json")):
        out.append(("final adapter", os.path.join(run_dir, "lora")))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="training run: its checkpoints and final adapter against its base model")
    p.add_argument("--base", help="4-bit base model (default: the one the run was trained on)")
    p.add_argument("--adapter", action="append", default=[], help="adapter directory; repeat for several")
    p.add_argument("--prompt", help="answer this once and exit")
    p.add_argument("--system")
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--tools", metavar="FILE",
                   help="JSON file with tool definitions to show the model (default: the ones --run was trained with)")
    p.add_argument("--reasoning-effort", help="Inkling 2 only (default: what the run was trained with, else none)")
    args = p.parse_args()

    try:
        tools = modelenv.load_tools(args.tools) if args.tools else modelenv.run_tools(args.run)
    except (OSError, ValueError) as e:
        sys.exit(f"--tools: {e}")
    named = [(os.path.relpath(a, ROOT) if os.path.isabs(a) else a, a) for a in args.adapter]
    base = args.base
    if args.run:
        try:
            st = json.load(open(os.path.join(ROOT, "runs", args.run, "status.json")))
        except (OSError, ValueError):
            sys.exit(f"no run named {args.run}")
        base = base or (st.get("args") or {}).get("model")
        named = adapters_of(args.run) + named
    if not base or not named:
        sys.exit("need --run, or --base with at least one --adapter")

    model, processor = FastModel.from_pretrained(model_name=base, max_seq_length=4096, load_in_4bit=True)
    tok = getattr(processor, "tokenizer", processor)
    keys = []
    for i, (label, path) in enumerate(named):
        key = f"a{i}"
        model = PeftModel.from_pretrained(model, path, adapter_name=key) if i == 0 else model
        if i:
            model.load_adapter(path, adapter_name=key)
        keys.append((label, key))
    model.eval()
    import transformers
    transformers.logging.set_verbosity_error()   # a length notice printed before every answer otherwise

    effort = modelenv.effort_of(base, args.reasoning_effort, run=args.run)
    template, budget = modelenv.template_kwargs(effort), args.max_new_tokens + modelenv.thinking_budget(base, effort)

    def generate(text):
        inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=budget, do_sample=False)
        return modelenv.answer_of(tok, ids[0][inputs["input_ids"].shape[1]:])

    def ask(question):
        msgs = ([{"role": "system", "content": args.system}] if args.system else []) + [{"role": "user", "content": question}]
        text = modelenv.render(tok, msgs, tools, add_generation_prompt=True, **template)
        with model.disable_adapter():
            print(f"\n── untouched model ({base})\n{generate(text)}", flush=True)
        for label, key in keys:
            model.set_adapter(key)
            print(f"\n── {label}\n{generate(text)}", flush=True)

    if args.prompt:
        return ask(args.prompt)
    print(f"\nside by side: untouched model, {', '.join(l for l, _ in keys)}.\nEach question stands alone "
          "(no memory of the previous one). Ctrl-D quits.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if q:
            ask(q)


if __name__ == "__main__":
    main()
