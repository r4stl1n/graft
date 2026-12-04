[Graft](../README.md) / [Documentation](../README.md#documentation)

# Training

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

**Tool calls.** Examples may contain tool definitions, calls and results; the calls and the final
answers are trained, and tool results are shortened where an example would not fit the context
limit. See [Data](data.md#tool-calls-retrieval-traces). `--tools FILE` gives the definitions for a
whole run, `--max-tool-tokens N` caps every tool result.

**Score.** `./graft compare --run my-run --data data/eval.jsonl --score 100` asks the base model and
the adapter up to 100 held-back questions and reports exact match and word overlap, before and after.

**Sweeps and the queue.** `./graft jobqueue add <name> [kind] [args]` takes the same arguments as
`run.sh` and starts the job when nothing else is running. In the menu, Ctrl+E in a form queues it, and
several learning rates or ranks in one form (`0.0001,0.0002`) queue one run each. `v` in the menu, or
the dashboard's Compare runs tab, puts the runs side by side.

Job names: letters, digits, `_` and `-` only (tmux renames sessions that contain a dot).
