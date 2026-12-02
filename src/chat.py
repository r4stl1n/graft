"""Try a fine-tuned adapter: one prompt, or an interactive chat.

  ./graft chat --run my-run --prompt "What is 17 + 25?"
  ./graft chat --run my-run                 # interactive; /reset clears history, Ctrl-D quits
  ./graft chat --base --prompt "..."        # the untouched base model, to compare against
  ./graft chat --model models/my-4bit       # a 4-bit model made by quantize.py --bnb4
"""

import argparse
import os
import re
import sys

import modelenv

from unsloth import FastModel  # must be imported before transformers
import torch
from transformers import TextStreamer

BASE = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MarkedStreamer(TextStreamer):
    """For Inkling: shows the reasoning dimmed and the answer plainly instead of raw marker tokens."""

    def on_finalized_text(self, text, stream_end=False):
        text = text.replace("<|content_thinking|>", "\033[2m").replace("<|end_message|>", "\033[0m\n")
        print(re.sub(r"<\|[A-Za-z_0-9]+\|>", "", text), end="\033[0m\n" if stream_end else "", flush=True)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="Run name (uses runs/<name>/lora)")
    g.add_argument("--adapter", help="Path to an adapter dir, e.g. runs/x/checkpoint-200")
    g.add_argument("--model", help="A 4-bit model directory from quantize.py --bnb4, e.g. models/my-4bit")
    g.add_argument("--base", nargs="?", const=BASE, metavar="MODEL",
                   help="A stock 4-bit model without any adapter (default: the Qwen base)")
    p.add_argument("--prompt", help="Answer this once and exit; omit for interactive chat")
    p.add_argument("--system", help="System prompt")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    p.add_argument("--reasoning-effort", help="Inkling 2 only: none, minimal, low, medium, high, xhigh or 0-0.99 "
                                              "(default: what the run was trained with, else none)")
    args = p.parse_args()

    path = args.base if args.base else args.model or args.adapter or os.path.join(ROOT, "runs", args.run, "lora")
    if args.model:
        if not os.path.isfile(os.path.join(path, "config.json")):
            sys.exit(f"no model in {path}")
    elif not args.base and not os.path.isfile(os.path.join(path, "adapter_config.json")):
        sys.exit(f"no adapter in {path} (has the run finished saving?)")

    model, processor = FastModel.from_pretrained(model_name=path, max_seq_length=args.max_seq_length,
                                                 load_in_4bit=True)
    FastModel.for_inference(model)
    tok = getattr(processor, "tokenizer", processor)
    effort = modelenv.effort_of(path, args.reasoning_effort, run=args.run)
    template = modelenv.template_kwargs(effort)
    extra = modelenv.thinking_budget(path, effort)
    if modelenv.family(path) == "inkling":
        streamer = MarkedStreamer(tok, skip_prompt=True, skip_special_tokens=False)
        print(f"reasoning effort: {effort} (change with --reasoning-effort); reasoning is shown dimmed")
    else:
        streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    history = [{"role": "system", "content": args.system}] if args.system else []

    def reply(text):
        history.append({"role": "user", "content": text})
        prompt = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, **template)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        sampling = {"do_sample": True, "temperature": args.temperature, "top_p": 0.9} if args.temperature > 0 \
            else {"do_sample": False}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens + extra, streamer=streamer, **sampling)
        answer = modelenv.answer_of(tok, out[0][inputs["input_ids"].shape[1]:])
        history.append({"role": "assistant", "content": answer})

    if args.prompt:
        return reply(args.prompt)
    print("interactive chat: /reset clears history, Ctrl-D quits")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if text == "/reset":
            del history[1 if args.system else 0:]
        elif text:
            reply(text)


if __name__ == "__main__":
    main()
