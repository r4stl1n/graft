#!/usr/bin/env bash
# Launch training in a detached tmux session so it survives SSH disconnects.
#   ./run.sh <name> [train.py args...]
#   ./run.sh first-run --data data/train.jsonl --epochs 1
#   ./run.sh first-run --resume          # continue a stopped/crashed run from its last checkpoint
# Other jobs (same tmux/log/dashboard handling), result in models/<name>:
#   ./run.sh my-merged merge --run first-run
#   ./run.sh my-gguf   quantize --model models/my-merged --gguf q4_k_m
#   ./run.sh my-abl    abliterate --model models/my-merged
# Watch:  tmux attach -t <name>   (detach: Ctrl-b d)   or   tail -f logs/<name>.log
# Stop:   tmux send-keys -t <name> C-c
set -euo pipefail
cd "$(dirname "$0")"
name="${1:?usage: ./run.sh <name> [merge|quantize|abliterate] [args...]}"; shift
tool=train
case "${1:-}" in train|merge|quantize|abliterate) tool="$1"; shift ;; esac
# no dots: tmux silently renames a session "a.b" to "a_b", and everything here finds jobs by session name
if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "run name may only contain letters, digits, '_' and '-'" >&2; exit 1
fi
if tmux has-session -t "=$name" 2>/dev/null; then
  echo "a tmux session named '$name' is already running (tmux attach -t $name)" >&2; exit 1
fi
mkdir -p logs runs
args=""
if (($#)); then args=$(printf ' %q' "$@"); fi   # keep arguments with spaces intact
if [[ $tool == train ]]; then cmd="python src/train.py --output runs/$name"; else cmd="python src/$tool.py --name $name"; fi
printf '\n=== %s  ./run.sh %s %s%s ===\n' "$(date '+%F %T')" "$name" "$tool" "$args" >> "logs/$name.log"
# NOTIFY_QUIET is set by pipeline.py, which sends one message for the whole walkthrough instead
# Through bash, not tmux's default shell: a tmux server started at boot (by cron) uses sh, which has no
# `source` and does not read the bash quoting of the arguments, so the job would end at once without a word.
tmux new-session -d -s "$name" bash -c \
  "source .venv/bin/activate && $cmd$args 2>&1 | tee -i -a logs/$name.log; NOTIFY_QUIET=${NOTIFY_QUIET:-} python3 src/notify.py job $name"
echo "started tmux session '$name' -> logs/$name.log"
