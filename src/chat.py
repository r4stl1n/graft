"""Try a fine-tuned adapter: one prompt, or an interactive chat.

  ./graft chat --run my-run --prompt "What is 17 + 25?"
  ./graft chat --run my-run                 # interactive; /reset clears history, Ctrl-D quits
  ./graft chat --base --prompt "..."        # the untouched base model, to compare against
  ./graft chat --model models/my-4bit       # a 4-bit model made by quantize.py --bnb4

A run trained on tool calls is shown its tool definitions here too (or pass --tools FILE). When it answers
with a tool call, the call is printed; in interactive chat, type  /tool <what the tool returned>  to hand
the result back and get the answer. Nothing is run for you.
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
    p.add_argument("--tools", metavar="FILE",
                   help="JSON file with tool definitions to show the model (default: the ones --run was trained with)")
    p.add_argument("--reasoning-effort", help="Inkling 2 only: none, minimal, low, medium, high, xhigh or 0-0.99 "
                                              "(default: what the run was trained with, else none)")
    args = p.parse_args()

    try:
        tools = modelenv.load_tools(args.tools) if args.tools else modelenv.run_tools(args.run)
    except (OSError, ValueError) as e:
        sys.exit(f"--tools: {e}")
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

    def reply(text, role="user"):
        message = {"role": role, "content": text}
        if role == "tool":   # templates name the tool a result came from (Inkling writes it into the turn)
            message["name"] = history[-1]["tool_calls"][0]["function"]["name"]
        history.append(message)
        try:
            prompt = modelenv.render(tok, history, tools, add_generation_prompt=True, **template)
        except Exception as e:   # e.g. a tool result where the model's template allows none
            history.pop()
            return print(f"this model's chat template refused that message: {e}")
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        sampling = {"do_sample": True, "temperature": args.temperature, "top_p": 0.9} if args.temperature > 0 \
            else {"do_sample": False}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens + extra, streamer=streamer, **sampling)
        answer = modelenv.answer_of(tok, out[0][inputs["input_ids"].shape[1]:])
        calls = modelenv.tool_calls_in(answer) if tools else []
        if calls:   # kept as a call, so the next prompt shows it in the model's own format again
            history.append({"role": "assistant", "content": "", "tool_calls": calls})
            if not args.prompt:
                print("(a tool call: type  /tool <what the tool returned>  to continue)")
        else:
            history.append({"role": "assistant", "content": answer})

    if args.prompt:
        return reply(args.prompt)
    print("interactive chat: /reset clears history, Ctrl-D quits"
          + (f"; {len(tools)} tool definition(s) are shown to the model, /tool <result> answers a tool call" if tools else ""))
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if text == "/reset":
            del history[1 if args.system else 0:]
        elif text.startswith("/tool "):
            if history and history[-1].get("tool_calls"):
                reply(text[6:].strip(), role="tool")
            else:
                print("the model has not asked for a tool")
        elif text:
            reply(text)


if __name__ == "__main__":
    main()
