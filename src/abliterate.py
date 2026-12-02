"""Remove a model's refusal behaviour with Heretic (automatic, optimized abliteration).

  ./run.sh base-abl abliterate                                  # the stock base model -> models/base-abl
  ./run.sh ft-abl   abliterate --model models/my-merged         # a merged fine-tune
  ./run.sh ft-abl   abliterate --model models/my-merged --trial 37 --overwrite   # export a different trial

Heretic searches for the edit that removes the most refusals while changing the model the least.
Each trial scores two things: refusals (out of 100 harmful test prompts) and KL divergence
(how far answers to harmless prompts drift from the original; lower is better, under ~0.1 is
barely noticeable). When the search ends, one trial is merged into a full 16-bit model.

Inkling 2 Mini does not go through Heretic (it cannot fit this card that way): the same command runs an
attention-only edit made for it instead, described in abliterate_inkling.py.

The search runs the model in 4-bit on the GPU (the whole card), then the chosen edit is merged
on the CPU in RAM (about 55 GB). An interrupted search continues where it stopped when you run
the same command again. The result is a normal 16-bit model: quantize it, or train on it.
"""

import argparse
import json
import os
import re
import sys

import modelenv
from jobs import BASE_MODEL, ROOT, Job, check_output, dir_bytes, prepare_output, require_free_gpu

VENV = os.path.join(ROOT, ".venv-heretic")
HERETIC = os.path.join(VENV, "bin", "heretic")

# Runs inside Heretic's environment: reads its Optuna study and prints the trials as JSON.
# With a second argument (a JSON object) it first stores those values in the study's saved settings.
# Heretic restores its settings from the study when it continues one, ignoring the command line,
# so this is how the export step is told which trial to save without its interactive menu.
STUDY_READER = r"""
import glob, json, os, re, sys
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState
optuna.logging.set_verbosity(optuna.logging.ERROR)
files = glob.glob(os.path.join(sys.argv[1], "*.jsonl"))
if not files:
    print("null"); sys.exit()
storage = JournalStorage(JournalFileBackend(files[0], lock_obj=JournalFileOpenLock(files[0])))
if not storage.get_all_studies():
    print("null"); sys.exit()
study = optuna.load_study(study_name="heretic", storage=storage)
if len(sys.argv) > 2:
    saved = json.loads(study.user_attrs["settings"])
    saved.update(json.loads(sys.argv[2]))
    study.set_user_attr("settings", json.dumps(saved))
shown = lambda t: {s["name"]: re.sub(r"\[/?[a-z0-9 ]*\]", "", s["score"]["rich_display"]) for s in t.user_attrs.get("scores", [])}
scores = lambda t: {s["name"]: s["score"]["value"] for s in t.user_attrs.get("scores", [])}
done = [t for t in study.trials if t.state == TrialState.COMPLETE and t.user_attrs.get("scores")]
# Same order Heretic uses for --trial-index: by every score, ascending.
front = sorted((t for t in study.best_trials if t.user_attrs.get("scores")),
               key=lambda t: tuple(s["score"]["value"] for s in t.user_attrs["scores"]))
print(json.dumps({
    "completed": len(done),
    "total": len(study.trials),  # includes interrupted trials; this is what Heretic counts against --n-trials
    "pareto": [{"index": i, "trial": t.user_attrs.get("index"), "scores": scores(t), "shown": shown(t)}
               for i, t in enumerate(front)],
}))
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Job name; the result goes to models/<name>")
    p.add_argument("--model", default=BASE_MODEL, help="Full-precision model: local directory or Hugging Face id")
    p.add_argument("--trials", type=int, default=None,
                   help="Search length. More trials = better result, more time. Default: 100 "
                        "(Inkling 2: all of its candidate edits, about 14)")
    p.add_argument("--max-kl", type=float, default=None,
                   help="Pick the trial with the fewest refusals among those at or below this KL divergence. "
                        "Default: 0.1 (Inkling 2: 0.15; its drift is measured differently, see abliterate_inkling.py)")
    p.add_argument("--prompts", type=int, default=64, help="Inkling 2 only: harmful test prompts scored per trial")
    p.add_argument("--trial", type=int, default=None,
                   help="Export this trial number instead of picking automatically (see the dashboard's trial table)")
    p.add_argument("--no-export", action="store_true", help="Only run the search; export later with --trial")
    p.add_argument("--output", help="Default: models/<name>")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing models/<name>")
    args = p.parse_args()

    # Inkling 2 cannot go through Heretic on this card; it has its own attention-only edit.
    inkling = modelenv.family(args.model) == "inkling"
    if inkling:
        import abliterate_inkling
        if args.model not in abliterate_inkling.STOCK and not os.path.isfile(
                os.path.join(args.model, abliterate_inkling.WEIGHTS)):
            abliterate_inkling.source_of(args.model)   # explains what it can work on, and exits
    else:
        args.trials = args.trials or 100
        args.max_kl = 0.1 if args.max_kl is None else args.max_kl
    if not inkling and not os.path.isfile(HERETIC):
        sys.exit("Heretic's environment (.venv-heretic) is not set up. Run ./setup.sh once.")
    if not inkling and os.path.isdir(args.model):
        args.model = os.path.abspath(args.model)  # Heretic runs from another directory
        if os.path.isfile(os.path.join(args.model, "adapter_config.json")):
            sys.exit(f"{args.model} is a LoRA adapter, not a model. Merge it first: ./run.sh <name> merge ...")
        if "quantization_config" in (json.load(open(os.path.join(args.model, "config.json")))):
            sys.exit(f"{args.model} is already quantized. Abliterate the 16-bit model, then quantize the result.")
    require_free_gpu()
    out = args.output or os.path.join(ROOT, "models", args.name)
    if not args.no_export:
        check_output(out, args.overwrite)
    job = Job(args.name, "abliterate", args)
    if not args.no_export:
        prepare_output(out)
        job.write(output=out)
    job.run(lambda: abliterate_inkling.run(job, args, out) if inkling else abliterate(job, args, out))


def read_study(job, study_dir, store=None):
    import subprocess
    r = subprocess.run([os.path.join(VENV, "bin", "python"), "-c", STUDY_READER, study_dir]
                       + ([json.dumps(store)] if store else []), capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        print(r.stderr[-2000:])
        return None


def pick(pareto, max_kl):
    """Fewest refusals among trials that stay close to the original; else the closest one."""
    ok = [t for t in pareto if t["scores"].get("KL divergence", 0) <= max_kl]
    if ok:
        return min(ok, key=lambda t: (t["scores"].get("Refusals", 0), t["scores"].get("KL divergence", 0)))
    return min(pareto, key=lambda t: t["scores"].get("KL divergence", 0))


def abliterate(job, args, out):
    study_dir = os.path.join(job.dir, "heretic")
    os.makedirs(study_dir, exist_ok=True)
    env = dict(os.environ, COLUMNS="200", NO_COLOR="1", PYTHONUNBUFFERED="1")
    common = [HERETIC, "--model", args.model, "--quantization", "bnb_4bit",
              "--study-checkpoint-dir", study_dir, "--checkpoint-action", "continue"]

    # ---- 1. search ----
    study = read_study(job, study_dir)
    if not study or study["total"] < args.trials:
        if not study:
            job.reset_metrics()
        job.phase("Loading the model in 4-bit (downloaded first if needed)", 0.01)
        state = {"trial": None, "row": {}, "menu": False}

        def on_line(line):
            # Unattended, Heretic ends the search by failing to draw its "which trial?" menu.
            # That error is expected; keep its long traceback out of the log.
            if "Optimization finished!" in line:
                state["menu"] = True
                print(line, end="")
                print("(search complete; choosing a trial)", flush=True)
            if state["menu"]:
                return False
            m = re.search(r"Running trial (\d+) of (\d+)", line)
            if m:
                state["trial"], total = int(m.group(1)), int(m.group(2))
                state["row"] = {}
                job.write(phase=f"Trial {state['trial']} of {total}", max_steps=total, step=state["trial"] - 1,
                          progress=0.03 + 0.87 * (state["trial"] - 1) / total)
                return
            m = re.match(r"\s*\* (Baseline )?(Refusals|KL divergence): (\S+)", line)
            if not m:
                return
            try:
                value = float(m.group(3).split("/")[0])
            except ValueError:
                return
            key = "refusals" if m.group(2) == "Refusals" else "kl_divergence"
            if m.group(1):
                if key == "refusals":
                    job.write(baseline_refusals=value, refusal_prompts=int(m.group(3).split("/")[1]))
            elif state["trial"]:
                state["row"][key] = value
                if len(state["row"]) == 2:
                    job.metric(step=state["trial"], **state["row"])
                    job.write(step=state["trial"])
                    state["row"] = {}

        # With no terminal attached Heretic stops at its "which trial?" menu once the search is done;
        # the exit code is not meaningful, the study file is.
        code = job.sh(common + ["--n-trials", args.trials, "--n-startup-trials", max(1, min(30, args.trials // 3))],
                      on_line=on_line, check=False, cwd=study_dir, env=env)
        study = read_study(job, study_dir)
        if not study or study["total"] < args.trials:
            raise RuntimeError(f"Heretic stopped after {study['total'] if study else 0} of {args.trials} trials "
                               f"(exit code {code}); see the log. Run the same command again to continue.")

    if not study["pareto"]:
        raise RuntimeError("the search produced no usable trial")

    # ---- 2. choose ----
    if args.trial is not None:
        chosen = next((t for t in study["pareto"] if t["trial"] == args.trial), None)
        if chosen is None:
            raise RuntimeError(f"trial {args.trial} is not one of the best trade-offs. Choose from: "
                               + ", ".join(str(t["trial"]) for t in study["pareto"]))
    else:
        chosen = pick(study["pareto"], args.max_kl)
    with open(os.path.join(job.dir, "trials.json"), "w") as f:
        json.dump({"pareto": study["pareto"], "chosen": None if args.no_export else chosen["trial"],
                   "completed": study["completed"]}, f)
    print("\nBest trade-offs (fewest refusals first):")
    for t in study["pareto"]:
        s = t["scores"]
        print(f"  trial {t['trial']:>3}: refusals {t['shown'].get('Refusals', '?')}, "
              f"KL divergence {s.get('KL divergence', 0):.4f}"
              + ("   <- chosen" if t is chosen and not args.no_export else ""))
    if args.trial is None and not args.no_export and chosen["scores"].get("KL divergence", 0) > args.max_kl:
        print(f"\nNote: no trial stayed within --max-kl {args.max_kl}, so the least-changed one was chosen. "
              "It may still refuse a lot. Run more --trials, or raise --max-kl.")
    if args.no_export:
        print(f"\nSearch finished. Export one with: ./run.sh {job.name} abliterate --model {args.model} --trial <n>")
        return

    # ---- 3. merge the chosen edit into the full model and save ----
    job.phase(f"Exporting trial {chosen['trial']}: merging into the 16-bit model in RAM", 0.92)
    read_study(job, study_dir, store={"trial_index": chosen["index"], "model_action": "save",
                                      "export_strategy": "merge"})
    def on_line(line):  # the export run measures the original model again; keep that for the dashboard
        m = re.match(r"\s*\* Baseline Refusals: (\d+)/(\d+)", line)
        if m:
            job.write(baseline_refusals=float(m.group(1)), refusal_prompts=int(m.group(2)))

    try:
        job.sh(common + ["--save-directory", out], on_line=on_line, cwd=study_dir, env=env)
    finally:  # leave the study as Heretic wrote it, so it can still be opened interactively
        read_study(job, study_dir, store={"trial_index": None, "model_action": None, "export_strategy": None})
    if not os.path.isfile(os.path.join(out, "config.json")):
        raise RuntimeError("Heretic finished without saving a model; see the log")
    job.write(output_bytes=dir_bytes(out), chosen_trial=chosen["trial"], chosen_shown=chosen["shown"])
    print(f"saved abliterated model to {out}")


if __name__ == "__main__":
    main()
