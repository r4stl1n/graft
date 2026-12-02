[Graft](../README.md) / [Documentation](../README.md#documentation)

# The menu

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
