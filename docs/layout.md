[Graft](../README.md) / [Documentation](../README.md#documentation)

# What is where

    setup.sh      check a machine and build the environments
    tui           the menu
    run.sh        start a long job (train, merge, quantize, abliterate) in a tmux session
    graft         run any other tool:  ./graft chat --run my-run   (./graft alone lists them)
    src/          the code
    scripts/      boot.sh (start after a reboot), chat_gguf.sh (chat through llama.cpp)
    requirements/ the pinned package lists for the two environments
    docs/         the documentation
    data/         your training files (.jsonl); sample.jsonl is a tiny example (plain questions and tool calls)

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
