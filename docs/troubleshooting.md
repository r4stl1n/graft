[Graft](../README.md) / [Documentation](../README.md#documentation)

# When something goes wrong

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
