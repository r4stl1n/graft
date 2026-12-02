"""Tell you when a job ends (standard library only). Off until you configure it.

  ./graft notify set https://ntfy.sh/<a-topic-only-you-know>     # ntfy: free phone/desktop push
  ./graft notify set https://hooks.example.com/abc --json        # any webhook that takes {"text": ...}
  ./graft notify test
  ./graft notify off
  ./graft notify job <run-name>        # what run.sh calls when a job ends
  ./graft notify say "<title>" "<text>"

The address is kept in notify.json. Only the job's name, kind, final state and duration are sent,
never data or model output. Sending never fails a job: errors are printed and ignored.
"""

import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "notify.json")


def config():
    try:
        with open(CONFIG) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def send(title, text, cfg=None):
    cfg = cfg or config()
    url = cfg.get("url")
    if not url:
        return "notifications are off"
    try:
        if cfg.get("json"):
            req = urllib.request.Request(url, data=json.dumps({"text": f"{title}\n{text}"}).encode(),
                                         headers={"Content-Type": "application/json"})
        else:   # ntfy: the body is the message, the title goes in a header
            req = urllib.request.Request(url, data=text.encode(),
                                         headers={"Title": title.encode("ascii", "replace").decode()})
        urllib.request.urlopen(req, timeout=10).read()
        return None
    except Exception as e:   # a job must never fail because a push could not be sent
        return f"could not send: {e}"


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


def job_message(name):
    try:
        with open(os.path.join(ROOT, "runs", name, "status.json")) as f:
            st = json.load(f)
    except (OSError, ValueError):
        return f"{name}: ended", "It ended without writing a status (it may not have started)."
    state, kind = st.get("state"), st.get("kind", "train")
    if state in ("loading", "training", "saving", "running"):
        state = "died"   # the process is gone but never reported: killed or out of memory
    took = fmt((st.get("finished") or st.get("updated") or 0) - st.get("started", 0)) if st.get("started") else "?"
    text = f"{kind} job, {took}"
    if kind == "train" and st.get("step"):
        text += f", step {st['step']}" + (f" of {st['max_steps']}" if st.get("max_steps") else "")
    if state == "failed" and st.get("error"):
        text += "\n" + st["error"].strip().splitlines()[0][:200]
    return f"{name}: {state}", text


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "set" and len(a) >= 2:
        if not a[1].startswith(("http://", "https://")):
            sys.exit("the address must start with http:// or https://")
        with open(CONFIG, "w") as f:
            json.dump({"url": a[1], "json": "--json" in a}, f)
        os.chmod(CONFIG, 0o600)
        print("saved; try it with: ./graft notify test")
    elif a[0] == "off":
        if os.path.exists(CONFIG):
            os.remove(CONFIG)
        print("notifications are off")
    elif a[0] == "test":
        err = send("Test from the training server", "Notifications work.")
        sys.exit(err) if err else print("sent")
    elif a[0] == "job" and len(a) == 2:
        if os.environ.get("NOTIFY_QUIET"):
            return
        err = send(*job_message(a[1]))
        if err and config().get("url"):
            print(err)
    elif a[0] == "say" and len(a) == 3:
        err = send(a[1], a[2])
        if err and config().get("url"):
            print(err)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
