[Graft](../README.md) / [Documentation](../README.md#documentation)

# Merge, quantize, abliterate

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
- Inkling 2 Mini: uncensor, then fine-tune only (abliterate -> train on `models/<name>` directly); see [Inkling 2 Mini](inkling.md)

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
