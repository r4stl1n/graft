# Graft

LoRA fine-tuning on a single GPU: train a small adapter onto an existing open model, check what
changed, then merge, quantize and (if you want) abliterate it, from a terminal menu or the command
line. Built and measured on one 24 GB RTX 4090 with Qwen3.8-27B (the default), Mistral 7B and
Inkling 2 Mini.

## Set up on a new machine

    git clone <this repository> && cd <its folder>
    ./setup.sh --check        # look at the machine first; changes nothing
    ./setup.sh                # build the two Python environments (about 12 GB of downloads)
    ./tui                     # the menu; press w for a guided first fine-tune

`setup.sh` is safe to run again. Nothing else has to be installed by hand, and nothing has to be
downloaded in advance:

| What | When it arrives |
|---|---|
| Python packages | `./setup.sh`, from the pinned lists in `requirements/` |
| Models | the first job that uses one downloads it to `~/.cache/huggingface` (none needs a login). `./setup.sh --download qwen` (or `mistral`, `inkling`, any Hugging Face id) fetches one ahead of time |
| Test prompts for the refusal count | first use |
| llama.cpp, for GGUF files | the first GGUF job fetches and builds one pinned version; `./setup.sh --llama` does it ahead of time, including the GPU build that `p` (serve) and fast GGUF chat need |

What the machine needs (`./setup.sh --check` tests each of these):

- Linux on x86_64 with an NVIDIA GPU, and a driver that supports CUDA 13.2 or newer.
- A graphics card the model fits on: about 24 GB for Qwen3.8-27B and Inkling 2 Mini, far less for
  smaller models (Mistral 7B peaked at 5 GB here). See "Other card sizes" below.
- `uv`, `tmux` and `git`. For GGUF files also `cmake` and a C++ compiler; for fast GGUF chat and serving,
  the CUDA compiler (`nvcc`).
- About 60 GB of RAM to merge a 27B model (training needs far less), and disk for the models: 17 GB
  for a 27B model in 4-bit, 55 GB in 16-bit, 50 GB more for each merge.

No root is needed. Everything stays inside this folder, except downloaded models
(`~/.cache/huggingface`) and, if you choose it, one crontab line (`./graft boot install`).

### Other card sizes

Everything here was built and run on one 24 GB card. No other size has been tested, but the parts
that depend on the card work from its real size, not from a fixed 24 GB:

| What | How it follows the card |
|---|---|
| Training batch size | measured on the card before every run |
| Longest example | the trainer tests your longest example first and stops with a clear message if it does not fit |
| Inkling 2 Mini's limits in the menu | scaled from the 24 GB measurements (an estimate; the trainer's own test decides) |
| Inkling abliteration | scores more or fewer prompts at a time, and halves that by itself if memory runs out |
| GGUF chat and serving | llama.cpp puts as many layers on the GPU as fit, the rest on the CPU |
| Sample answers during training | written when about 40% of the card is free next to the model |

What does not adapt: the model itself has to fit (for Inkling 2 Mini, an estimated 22 GB to train at all),
the time estimates were measured on an RTX 4090, and only the first graphics card is used.

The examples below say "the server": the machine this runs on, usually reached over SSH.

## What is where

    setup.sh      check a machine and build the environments
    tui           the menu
    run.sh        start a long job (train, merge, quantize, abliterate) in a tmux session
    graft         run any other tool:  ./graft chat --run my-run   (./graft alone lists them)
    src/          the code
    scripts/      boot.sh (start after a reboot), chat_gguf.sh (chat through llama.cpp)
    requirements/ the pinned package lists for the two environments
    docs/         a page of diagrams on how Inkling 2 Mini is handled
    data/         your training files (.jsonl); sample.jsonl is a tiny example

Created as you work, and not part of the repository: `.venv/` and `.venv-heretic/` (by `setup.sh`),
`tools/` (llama.cpp), `runs/` (one folder per job), `models/` (results), `logs/`.

| In `src/` | What it does |
|---|---|
| `train.py` | QLoRA fine-tune; writes `runs/<name>/` |
| `merge.py` | Merges a LoRA adapter into the full 16-bit model |
| `quantize.py` | Turns a 16-bit model into GGUF, or into 4-bit for training here |
| `abliterate.py` | Removes refusals with [Heretic](https://github.com/p-e-w/heretic); Inkling 2 Mini gets its own edit (`abliterate_inkling.py`) |
| `chat.py`, `sidebyside.py` | Try a trained adapter; compare the base model, checkpoints and the adapter on one question |
| `compare.py`, `refusals.py` | Before/after answers and scores; how often a model refuses |
| `serve.py` | Serves a GGUF model as an OpenAI-compatible API |
| `data_tool.py` | Checks, cleans and imports data files (CSV, TSV, JSON, JSONL) |
| `tui.py`, `dashboard.py` | The terminal menu and the web dashboard |
| `pipeline.py`, `jobqueue.py`, `resume.py` | The walkthrough's step runner, the waiting line for jobs, and what continues jobs after a reboot |
| `notify.py` | Push or webhook message when a job ends (off until configured) |
| `jobs.py`, `modelenv.py` | Shared helpers |

## Your first fine-tune, start to finish

Every step below is also in the menu (`./tui`, then `w` for the guided walkthrough). By hand:

**1. Put your examples in `data/`.** One JSON object per line, each a short conversation ending in the
reply you want the model to learn (see "Data"). `data/sample.jsonl` is a tiny example to try things with.

    ./graft data_tool check data/my.jsonl          # how many usable examples, what is wrong, how long they are

**2. Start the dashboard** (optional; the menu shows the same information).

    ./graft boot                                   # starts it now, on port 8080 of this machine
    ./graft boot install                           # and after every reboot from now on

**3. Train.** The first run downloads the model: 17 GB for the default Qwen3.8-27B. For a quick first
try, Mistral 7B is 4 GB and trains the sample in under a minute.

    ./run.sh first-run --model unsloth/mistral-7b-instruct-v0.3-bnb-4bit --data data/sample.jsonl --max-steps 30
    ./run.sh my-run --data data/my.jsonl --eval-data data/my-eval.jsonl --epochs 2      # a real run, on Qwen

The job runs in the background and survives closing your terminal. Follow it with `tail -f logs/my-run.log`,
in the menu, or on the dashboard. Stop it with `tmux send-keys -t my-run C-c`; continue with `./run.sh my-run --resume`.

**4. Try it and check what changed.**

    ./graft chat --run my-run                                              # talk to the trained adapter
    ./graft compare --run my-run --data data/my-eval.jsonl --score 100     # same questions, before and after

**5. Turn it into a model file you can use anywhere.** Merging downloads the full 16-bit model the first
time (55 GB for Qwen3.8-27B) and writes a model of the same size; the GGUF is about a third of that.

    ./run.sh my-merged merge --run my-run
    ./run.sh my-gguf quantize --model models/my-merged --gguf q4_k_m
    rm -r models/my-merged                                              # no longer needed once the GGUF exists

**6. Use it.**

    ./graft chat_gguf models/my-gguf               # chat with the file itself
    ./graft serve start models/my-gguf             # or serve it as an OpenAI-compatible API on port 8081

The file is `models/my-gguf/my-gguf-Q4_K_M.gguf`. It is a standard GGUF file, so it can be copied to
another machine and run with llama.cpp or any program that reads GGUF; only llama.cpp was tried here.

Only one job can use the GPU at a time. A job that needs it refuses to start while another is running,
and serving a model holds the GPU until `./graft serve stop`.

## The menu

    ./tui                                   # on the machine itself
    ssh -t <user>@<server> <folder>/tui     # or straight from your own computer

One screen for everything below: start a job from a form (train, merge, quantize, abliterate),
watch it live (progress, loss, log), stop, resume, delete, chat with a result, or attach to its
tmux session. `c` offers the run's final adapter, any of its checkpoints, or the untouched base
model to compare against. The Models tab lists what you have made and what you can do with each. Press `?`
for the keys and `q` to leave; jobs keep running after you quit.

| Key | What it does | Key | What it does |
|---|---|---|---|
| `w` | guided walkthrough | `n` | new job from a form |
| `s` | stop the selected job | `r` | resume or run it again |
| `t` | train: like the selected run, or on the selected model or data file | `m` | merge the selected run's adapter |
| `z` | quantize the selected model (GGUF or 4-bit) | `b` | abliterate the selected model |
| `c` | chat with the selected run or model | `p` | serve the selected GGUF as an API |
| `o` | read the run's sample and before/after answers | `v` | compare runs side by side |
| `a` | attach to the job's tmux session | `l` | open its full log |
| `k` | clean or convert the selected data file | `d` | delete the selected run, model or data file |
| `,` | settings: notifications, start on boot, resume | `1` `2` `3` | Runs, Models, Data tabs |

**Guided walkthrough (`w`).** Six short pages (name, data, model, how long to train, what to make
afterwards, review) and then it runs the whole chain for you: train, ask the model the same
questions before and after, optionally pause so you can chat with it, merge, make a GGUF and/or
4-bit copy, and remove the large merged model. It can set aside 10% of your data as held-back
examples. The chain runs on the server in the tmux session `<name>-pipeline` and keeps going if you
close the menu; press `w` again to see the checklist, stop it (`x`) or continue after a pause, stop
or failure (`r`). Each step is an ordinary job, so it also shows up in the Runs list and the dashboard.

The menu starts jobs through `run.sh`, so everything below works the same from the command line, and
the web dashboard shows the same runs.

## Data

JSONL, one example per line: `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`
or `{"text": "<already templated>"}`. Only assistant replies are trained on unless `--all-tokens`.
Examples longer than `--max-seq-length` (default 2048 tokens) are cut off at the end; the
dashboard's Data tab shows how many.

    ./graft data_tool check data/my.jsonl          # usable examples, problems, length histogram
    ./graft data_tool clean data/my.jsonl          # -> data/my.clean.jsonl
    ./graft data_tool import raw/faq.csv           # -> data/faq.jsonl

Import understands CSV/TSV with a question and an answer column, JSON lists, and the common JSONL
layouts (messages, conversations, instruction/output, prompt/completion). The menu's Data tab (`3`)
shows the same check for every file in `data/`; `k` cleans or converts, `t` trains on it. The
dashboard's Data files tab uploads a file from your browser straight into `data/`.

## Train

    ./run.sh my-run --data data/train.jsonl --eval-data data/eval.jsonl --epochs 2
    tmux send-keys -t my-run C-c       # stop cleanly
    ./run.sh my-run --resume           # continue from the last checkpoint, same settings

A name that already holds checkpoints is refused unless you pass `--resume` or `--overwrite`.
Checkpoints are written every `--save-steps` (default 200; the newest 3 are kept), so a stopped run
loses at most that many steps. `./graft train --help` lists every option.

Measured on this card: 20.8 GB peak at 2048 tokens, about 10 s per 2k-token example.

**Batch size is measured, not guessed.** `--batch-size auto` (the default) tries 8, 4 and 2 examples at
your longest example's length before training and keeps the largest that stays under 85% of the card,
accumulating up to `--grad-accum` (default 8) examples per update, so the learning behaviour is the
same and only the speed changes. Measured here: Qwen3.8-27B on short examples went from 3.2 s to about
1 s per step (batch 8); on 1,500-token examples it stays at batch 1, because the model itself fills
most of the card. Pass a number to fix it.

**Best checkpoint and early stopping.** With `--eval-data`, the saved adapter is the checkpoint with the
lowest eval loss, not the last step (`--keep-last` turns that off). `--early-stop N` ends the run after
N evaluations without improvement.

**Sample answers.** `--samples 3` (default) answers three fixed questions from the eval (or training)
data at every checkpoint, into `runs/<name>/samples.jsonl`; press `o` in the menu or open the
dashboard's Run tab to read them. Skipped automatically when the model leaves under 10 GB of GPU
memory spare (the 27B model), where it would push training out of memory.

**Score.** `./graft compare --run my-run --data data/eval.jsonl --score 100` asks the base model and
the adapter up to 100 held-back questions and reports exact match and word overlap, before and after.

**Sweeps and the queue.** `./graft jobqueue add <name> [kind] [args]` takes the same arguments as
`run.sh` and starts the job when nothing else is running. In the menu, Ctrl+E in a form queues it, and
several learning rates or ranks in one form (`0.0001,0.0002`) queue one run each. `v` in the menu, or
the dashboard's Compare runs tab, puts the runs side by side.

Job names: letters, digits, `_` and `-` only (tmux renames sessions that contain a dot).

## Try and judge the result

    ./graft chat --run my-run                       # interactive
    ./graft chat --run my-run --prompt "..."        # one answer
    ./graft chat --base --prompt "..."              # base model, for comparison
    ./graft chat --model models/my-4bit             # a model from quantize --bnb4

Stop training first: the model needs the whole GPU.

    ./graft sidebyside --run my-run                                  # same question to base, checkpoints, adapter
    ./graft compare --run my-run --data data/eval.jsonl --score 100 --judge
    ./graft refusals --run my-run                                    # refusals out of 100, before and after

`--judge` has the untouched base model grade every answer from 1 to 5 against the wanted answer, for
replies where wording varies and exact match says little. It is the same model family grading itself,
so trust the before/after difference more than the absolute number. `refusals.py` uses the same 100
prompts and keyword list as the abliteration search, so its numbers line up with that search's
"Refusals" score; it counts keywords, so a model that answers nonsense also scores 0. In the menu:
side by side is the first choice under `c` on a training run, and the walkthrough has a checkbox for
grading and one for the refusal count.

## Merge, quantize, abliterate

All three start through `run.sh` like training does (tmux session, log, dashboard), and write
their result to `models/<name>/`. They work on **16-bit models**: the stock base
(`unsloth/Qwen3.8-27B`, the default; 55 GB, downloaded the first time it is needed) or a directory in `models/`.

    ./run.sh my-merged merge --run my-run                            # adapter + base -> 16-bit model
    ./run.sh my-gguf   quantize --model models/my-merged --gguf q4_k_m,q8_0
    ./run.sh my-4bit   quantize --model models/my-merged --bnb4      # trainable / chat-able here
    ./run.sh my-abl    abliterate --model models/my-merged           # refusal removal

They chain in any order, for example:

- fine-tune, then ship: train -> merge -> quantize `--gguf`
- uncensor, then fine-tune: abliterate -> quantize `--bnb4` -> `./run.sh my-run --model models/my-4bit --data ...`
- fine-tune, then uncensor: train -> merge -> abliterate -> quantize
- Inkling 2 Mini: uncensor, then fine-tune only (abliterate -> train on `models/<name>` directly); see its section

| Job | Needs | Measured here |
|---|---|---|
| merge | CPU, about 55 GB RAM | 1.5 min, 51 GB result |
| quantize `--gguf` | CPU (llama.cpp in `tools/`) | 4 min for Q4_K_M, 16.7 GB result |
| quantize `--bnb4` | the whole GPU | under 1 min, 17 GB result |
| abliterate | the whole GPU, then about 55 GB RAM | about 1.5 min per trial, plus 5 min to export |

The GPU jobs refuse to start while something else is using the card. A 16-bit model is 51 GB,
so delete the ones you no longer need (`rm -r models/<name>`).

**Abliteration.** Heretic tries `--trials` different edits (default 100, about 2.5 hours) and scores
each on refusals (out of 100 harmful test prompts) and KL divergence (how far answers to harmless
prompts drift from the original; lower is better). The trial with the fewest refusals at or
below `--max-kl` (default 0.1) is exported. The dashboard lists the best trade-offs; export
another with `--trial N --overwrite`. A stopped search continues when you run the same command
again. Heretic lives in its own environment, `.venv-heretic` (built by `./setup.sh`): it is a separate
program with its own pinned dependencies.

GGUF files hold the text model only (no vision projector).

Try the file you will ship: `./graft chat_gguf models/my-gguf` (or `c` on it in the menu's Models tab).
It uses the GPU build of llama.cpp in `tools/llama.cpp/build-cuda`; `./graft chat_gguf --build-gpu` makes it.
Each GGUF folder also gets a `Modelfile` for Ollama (`ollama create <name> -f Modelfile`); that file is
written but has not been tried with Ollama.

## Serve a model

    ./graft serve start models/my-gguf       # OpenAI-compatible API on http://127.0.0.1:8081/v1
    ./graft serve status                     # address, a curl example
    ./graft serve stop                       # frees the GPU

From your computer, tunnel the port (`ssh -N -L 8081:localhost:8081 <user>@<server>`) and point any OpenAI
client at `http://localhost:8081/v1`. `--lan` listens on the network instead and prints a generated API
key. In the menu: `p` on a GGUF model. It holds GPU memory until stopped, so stop it before training.

## The dashboard

A web page with every run, its loss curve, log, data statistics, sample answers and the models you
have made. It needs nothing beyond Python.

    ./graft boot                  # start it now, in the tmux session "dashboard" (also resumes interrupted jobs)
    ./graft boot install          # start it after every reboot as well

It listens on port 8080 of the machine itself, not on the network. From your own computer, tunnel the
port and open http://localhost:8080:

    ssh -N -o ServerAliveInterval=30 -L 8080:localhost:8080 <user>@<server>

`./graft dashboard --host 0.0.0.0` makes it reachable from the network instead; it has no login, so only
do that on a network you trust.

## Notifications, and surviving a reboot

    ./graft notify set https://ntfy.sh/<a-topic-only-you-know>
    ./graft notify test
    ./graft boot install          # dashboard (and a waiting queue) start after every boot

Or press `,` in the menu. Only the job's name, kind, state and duration are sent.

With `./graft boot install` in place, a reboot or power loss no longer loses a job. While the dashboard runs
it marks the server as up every 20 seconds; at the next boot, `resume.py` continues whatever was still
reporting within five minutes of that mark: training from its last checkpoint, an abliteration search
from its last trial, a walkthrough at its current step, merge and quantize from scratch. Jobs that had
already crashed earlier are left alone, so nothing restarts in a loop. `touch .no-resume` (or the
checkbox under `,` in the menu) turns it off. It needs the dashboard to have been running at the time.

## Other models

Qwen3.8-27B is the default, not a requirement. Pass any 4-bit model Unsloth can load:

    ./run.sh my-run --model unsloth/mistral-7b-instruct-v0.3-bnb-4bit --data data/train.jsonl

Where replies start is read from the model's own chat template (override with
`--instruction-part` / `--response-part`). `merge` works out the matching 16-bit model from the
adapter (`...-bnb-4bit` -> the same name without it); pass `--base` if it cannot. `quantize`,
`abliterate` and `./graft chat --base <model>` take any model too, and the menu lists every model
already downloaded plus a box to type another. Tested end to end with Mistral 7B Instruct v0.3
(train, chat, merge, GGUF, 4-bit, abliterate). The memory and timing numbers in this file are
for the 27B Qwen model.

Limits: the model must be supported by the installed transformers (5.24) and have a normal
16-bit release. Inkling 2 Mini has no 16-bit release and is handled specially: see the next section.

## Inkling 2 Mini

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

### Abliterating Inkling 2 Mini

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

## When something goes wrong

- **Where to look first.** Every job writes `logs/<name>.log`; the menu shows it for the selected run,
  and `tmux attach -t <name>` shows a running job live (Ctrl-b then d to leave).
- **"The GPU already has ... in use."** Another job, a chat or a served model has the card. Stop it
  (`s` in the menu, or `./graft serve stop`) and start again, or queue the job so it starts when the card is free.
- **A run shows "Died".** The process ended without reporting, usually out of memory or a restart of the
  machine. Read the end of its log. Training continues with `./run.sh <name> --resume` (or `r` in the menu).
- **"runs/<name> already holds ..."** That name was used before: pass `--resume` to continue it,
  `--overwrite` to start over, or pick another name.
- **"Your longest example does not fit in GPU memory."** Lower `--max-seq-length`, which cuts long
  examples off at the end. With Inkling 2 Mini, `--attention-only` leaves room for longer ones.
- **Out of disk.** Merged 16-bit models are the large ones (50 GB each). Delete those you have a GGUF of:
  `rm -r models/<name>`, or `d` in the menu's Models tab.
- **Setup reports a WARN or MISSING line.** `./setup.sh --check` names what is absent and how to install it.
- **Job names** may only contain letters, digits, `_` and `-`.

## Removing it

    ./graft boot remove                  # only if you ran ./graft boot install
    tmux kill-session -t dashboard    # if the dashboard is running
    cd .. && rm -r <this folder>      # environments, runs, models and logs all live inside it

Downloaded models stay in `~/.cache/huggingface/hub`; delete the ones you no longer want from there.
