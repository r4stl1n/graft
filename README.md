# Graft

LoRA fine-tuning on a single GPU: train a small adapter onto an existing open model, check what
changed, then merge, quantize and (if you want) abliterate it, from a terminal menu or the command
line. Built and measured on one 24 GB RTX 4090 with Qwen3.8-27B (the default), Mistral 7B and
Inkling 2 Mini.

## Quick start

    ./setup.sh --check        # look at the machine first; changes nothing
    ./setup.sh                # build the two Python environments (about 12 GB of downloads)
    ./tui                     # the menu; press w for a guided first fine-tune

Or without the menu, a first run on the bundled sample data:

    ./run.sh first-run --model unsloth/mistral-7b-instruct-v0.3-bnb-4bit --data data/sample.jsonl --max-steps 30
    ./graft chat --run first-run

Models, test prompts and llama.cpp download or build themselves the first time they are needed.

It needs Linux with an NVIDIA GPU (about 24 GB for the default 27B model, far less for small ones),
plus `uv`, `tmux` and `git`. No root. [Setup](docs/setup.md) has the details and what changes on
other card sizes.

## Documentation

| Page | What it covers |
|---|---|
| [Setup](docs/setup.md) | Installing on a new machine, what it needs, other card sizes, removing it |
| [Your first fine-tune](docs/first-fine-tune.md) | Start to finish: data, train, check, merge, GGUF, use |
| [The menu](docs/menu.md) | The terminal menu, its keys and the guided walkthrough |
| [Data](docs/data.md) | The file format, and checking, cleaning and importing files |
| [Training](docs/training.md) | Options, batch size, best checkpoint, sample answers, sweeps and the queue |
| [Trying and judging the result](docs/checking-results.md) | Chat, side by side, scores, grading, refusal count |
| [Merge, quantize, abliterate](docs/merge-quantize-abliterate.md) | Turning an adapter into a model file; removing refusals |
| [Serving a model](docs/serving.md) | An OpenAI-compatible API for a GGUF file |
| [The dashboard, notifications and reboots](docs/dashboard.md) | The web page, push messages, resuming after a restart |
| [Other models](docs/other-models.md) | Using a model other than the default |
| [Inkling 2 Mini](docs/inkling.md) | Its limits, and its own abliteration method |
| [When something goes wrong](docs/troubleshooting.md) | The messages you are likely to see, and what to do |
| [What is where](docs/layout.md) | Every folder and source file |

## At a glance

    setup.sh      check a machine and build the environments
    tui           the menu
    run.sh        start a long job (train, merge, quantize, abliterate) in a tmux session
    graft         run any other tool:  ./graft chat --run my-run   (./graft alone lists them)
    src/  scripts/  requirements/  docs/  data/
