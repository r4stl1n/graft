[Graft](../README.md) / [Documentation](../README.md#documentation)

# The dashboard, notifications and reboots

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
