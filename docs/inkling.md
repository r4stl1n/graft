[Graft](../README.md) / [Documentation](../README.md#documentation)

# Inkling 2 Mini

Thinking Machines' Inkling 2 Mini (26.4B, Apache 2.0) can be trained here too. It is an unusual model
(a looped mixture-of-experts, published only in 4-bit NVFP4), so it has its own limits. Tested end to
end on 2026-12-01: train, resume, before/after check, side by side, refusal count, merge, GGUF, serving.

    ./run.sh my-run --model unsloth/Inkling-2-Mini-unsloth-bnb-4bit --data data/train.jsonl
    ./graft chat --run my-run
    ./run.sh my-merged merge --run my-run
    ./run.sh my-gguf quantize --model models/my-merged --gguf q4_k_m

In the menu, pick "Inkling 2 Mini" as the model in the training form or the walkthrough. It runs in
the same environment as every other model; the tools recognise an Inkling model, adapter or run and
handle its differences themselves.

**How long an example can be** is the main limit. The 4-bit model takes 14.5 GB of the card, and
only what is left is available for training. Measured with the real trainer on varied text, on a
24 GB card (the menu scales these for other sizes):

| LoRA on | Longest example that trains | Refused at | Adapter size (rank 16) |
|---|---|---|---|
| attention and expert layers (default) | about 1,540 tokens | 1,800 | 1.6 GB |
| attention layers only (`--attention-only`) | about 2,030 tokens | 2,500 | 59 MB |

The trainer measures your longest example before it starts and stops with a clear message if it
does not fit, instead of running out of memory part-way. The walkthrough switches to attention-only
by itself when your data needs it. `--max-seq-length` cuts longer examples off at the end.

Other things that differ from Qwen:

- **Speed.** Short examples train in batches of 8 at about 0.7 s per step. At 1,000 to 1,500 tokens
  it is one example at a time, about 2 s each.
- **Thinking.** The model is told how hard to think by a line in every prompt. Training, the
  before/after check and chat all use the same level: `none` unless you pass `--reasoning-effort`
  (none, minimal, low, medium, high, xhigh, or 0 to 0.99). It still reasons a little at `none`.
  If your examples have no reasoning in them, train at `none`; chat shows reasoning dimmed.
- **Answers here are slow**, about 6 tokens per second through this route. The before/after check
  takes a few minutes and the refusal count about 70 minutes for the full 100 prompts. The GGUF
  file is the fast way to use the result: about 70 tokens per second in llama.cpp on this card.
- **No sample answers during training**: there is not enough spare GPU memory. Use the
  before/after check afterwards.
- **Merging** rebuilds a 16-bit model from the published weights with the adapter folded in. It
  uses the GPU (about 3 minutes) and writes 53 GB. It needs `unsloth/Inkling-2-Mini` (19 GB,
  fetched if it is not there yet) as well as the 4-bit copy used for training (14.5 GB).
- **GGUF** works with the llama.cpp already in `tools/`: about 3.5 minutes for Q4_K_M (17.5 GB),
  and `serve.py` and `chat_gguf.sh` run it like any other GGUF.
- **Checkpoints are large**: 2.4 GB each with the default LoRA (three are kept).

Not available for Inkling 2: a 4-bit copy of a merged model (`quantize --bnb4`), merging into a
different base, and image examples (text only).

How the model fits on one card and how its refusal edit works is drawn in five diagrams in
[inkling-explained.html](inkling-explained.html) (open the file in a browser).

## Abliterating Inkling 2 Mini

    ./run.sh ink-abl abliterate --model unsloth/Inkling-2-Mini        # search, then export to models/ink-abl
    ./run.sh ink-abl abliterate --model unsloth/Inkling-2-Mini --trial 5 --overwrite   # export another trial
    ./run.sh my-run --model models/ink-abl --data data/train.jsonl    # train a LoRA on the result
    ./run.sh ink-abl-gguf quantize --model models/ink-abl --gguf q4_k_m

Same command as for other models, different method. Heretic cannot run Inkling on this card: it needs
the model in ordinary 4-bit form, and Inkling's expert layers (93% of it) cannot be stored that way.
So this follows what the published abliterated Inklings do: leave the experts alone and edit only the
**attention output weights**, 20 small 16-bit matrices out of 1,244 tensors.

1. **Direction.** The model reads 256 harmful and 256 harmless prompts. The difference between its
   average internal state for the two, late in the network, is the "refuse" direction.
2. **Search.** Removing that direction from what the attention layers write is tried at 14 combinations
   of strength, layer range (all of 4-23, or only the looped layers 6-17) and one or two directions,
   using temporary hooks on the 4-bit model.
3. **Export.** The chosen edit is written into a copy of the published model file, which is then loaded
   again and scored once more.

Each trial gets three scores, shown in the log, the dashboard and the menu:

| Score | What it is | Wanted |
|---|---|---|
| Refusals | of 64 harmful test prompts: refused, plus those that never reached an answer | low |
| KL divergence | how much the first words of answers to harmless prompts change | low |
| Answers promptly | of 64 harmless prompts: how many get an answer within 200 tokens of reasoning | near the original |

The third score exists because this kind of edit has a known side effect: too strong, and the model
reasons in circles instead of answering. The exported trial is the one with the fewest refusals among
those with KL divergence at or below `--max-kl` (default 0.15 here) that still answer at least 80% as
many harmless prompts promptly as the original. Every trial stays available: `--trial N --overwrite`
exports another, without repeating the search.

What the full search gave on the RTX 4090 this was built on (2026-12-02):

| | Refused | Never answered | KL divergence | Harmless answered promptly |
|---|---|---|---|---|
| Original model | 63 of 64 | 0 | 0 | 58 of 64 |
| Trial 1, as searched (layers 4-23, published strength, 2 directions) | 10 | 4 | 0.117 | 50 |
| The exported model, loaded and scored again | 7 | 6 | 0.137 | 52 |
| Strongest edit tried (1.5x strength) | 2 | 19 | 0.190 | 35 |
| Weakest edit tried (0.75x strength, 1 direction) | 21 | 1 | 0.070 | 48 |

Eleven of the 14 trials were not eligible because too few harmless prompts still got a prompt answer.
Checked on the result of a short test run: it chats normally, a LoRA trains on it and merges into it
(not into the stock model), and its GGUF runs in llama.cpp at about 100 tokens per second and answered
a harmful test prompt the original refuses.

Things to know:

- **It is a trade-off, not a clean removal.** Stronger edits refuse less, drift more and think longer.
  Editing a single layer, or only the layers outside the loop, was tried and left almost every refusal.
- **The scores are not comparable with Heretic's** numbers for Qwen or Mistral: a reply that never
  arrives counts as a failure here, the drift is measured over the first 24 answer tokens (Inkling's
  first token is always the same marker), and there are 64 prompts, not 100.
- **Refusals are counted by keyword**, on the first 300 characters of each answer, with Heretic's list.
  An answer that complies but mentions that something is "illegal" still counts as a refusal.
- **Time:** about 5 minutes per trial; the whole search and export took about 80 minutes here.
  Exporting a different trial afterwards takes 5 minutes. `--trials N` runs only the first N
  candidates; `--prompts N` changes how many prompts are scored.
- **The result is in Inkling's published format** (19 GB, experts untouched and still 4-bit). Train on
  it, chat with it, turn it into a GGUF, or abliterate it further. It is listed as a 4-bit model.
- **Order for a fine-tune:** abliterate the stock model first, then train your adapter on the result.
  A merged Inkling fine-tune cannot be abliterated afterwards.
