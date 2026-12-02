#!/usr/bin/env bash
# After the server boots: continue what was running, start the dashboard and a waiting queue. No root needed.
#   ./graft boot install    # add an @reboot line to this user's crontab
#   ./graft boot remove
#   ./graft boot            # what cron runs: start whatever is not running yet
set -euo pipefail
cd "$(dirname "$0")/.."
here="$(pwd)"
line="@reboot sleep 20 && $here/scripts/boot.sh >> $here/logs/boot.log 2>&1"
case "${1:-start}" in
  install)
    ( crontab -l 2>/dev/null | grep -vF -e "$here/boot.sh" -e "$here/scripts/boot.sh" || true; echo "$line" ) | crontab -
    echo "installed: after every boot the dashboard starts and interrupted jobs continue" ;;
  remove)
    ( crontab -l 2>/dev/null | grep -vF -e "$here/boot.sh" -e "$here/scripts/boot.sh" || true ) | crontab -
    echo "removed" ;;
  start)
    mkdir -p logs
    # must run before the dashboard starts: the dashboard's "still up" marker is how resume.py knows
    # when the server went down
    python3 src/resume.py || true
    if ! tmux has-session -t "=dashboard" 2>/dev/null; then
      tmux new-session -d -s dashboard "cd '$here' && .venv/bin/python src/dashboard.py"
      echo "$(date '+%F %T') started the dashboard"
    fi
    if [[ -s queue.json && "$(cat queue.json)" != "[]" ]] && ! tmux has-session -t "=queue" 2>/dev/null; then
      tmux new-session -d -s queue "cd '$here' && python3 src/jobqueue.py run 2>&1 | tee -i -a logs/queue.log"
      echo "$(date '+%F %T') restarted the queue runner"
    fi ;;
  *) echo "usage: ./graft boot [install|remove]" >&2; exit 1 ;;
esac
