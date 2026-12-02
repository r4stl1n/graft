[Graft](../README.md) / [Documentation](../README.md#documentation)

# Setup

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

## Other card sizes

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

The examples in these pages say "the server": the machine this runs on, usually reached over SSH.

## Removing Graft

    ./graft boot remove                  # only if you ran ./graft boot install
    tmux kill-session -t dashboard    # if the dashboard is running
    cd .. && rm -r <this folder>      # environments, runs, models and logs all live inside it

Downloaded models stay in `~/.cache/huggingface/hub`; delete the ones you no longer want from there.
