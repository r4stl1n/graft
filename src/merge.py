"""Merge a LoRA adapter into the full-precision model, giving a standalone 16-bit model.

  ./run.sh my-merged merge --run my-run                 # runs/my-run/lora  ->  models/my-merged
  ./run.sh my-merged merge --adapter runs/x/checkpoint-200 --base models/some-abliterated-model

Runs on the CPU in RAM (about 55 GB for the 27B model), so it does not need the GPU.
The result can be quantized (quantize.py), abliterated (abliterate.py) or served directly.

Inkling 2 Mini is the exception: it has no ordinary 16-bit release, so Unsloth rebuilds one while merging.
That needs the GPU and about 53 GB of disk, and the result can only be turned into GGUF (not abliterated,
not made into a 4-bit copy).
"""

import argparse
import os
import shutil
import sys

import modelenv

from jobs import (ROOT, Job, check_output, dir_bytes, full_precision_of, prepare_output, read_json, require_free_gpu,
                  save_tokenizer)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Job name; the result goes to models/<name>")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="Training run whose final adapter to merge (runs/<run>/lora)")
    g.add_argument("--adapter", help="Path to an adapter directory, e.g. runs/x/checkpoint-200")
    p.add_argument("--base", default=None,
                   help="Full-precision model to merge into: Hugging Face id or local directory. "
                        "Default: the 16-bit version of the model the adapter was trained on")
    p.add_argument("--output", help="Default: models/<name>")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    adapter = args.adapter or os.path.join(ROOT, "runs", args.run, "lora")
    if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
        sys.exit(f"no adapter in {adapter} (has the run finished saving?)")
    inkling = modelenv.family(adapter) == "inkling"
    if inkling:
        if args.base:
            sys.exit("An Inkling 2 adapter can only be merged into the model it was trained on; leave --base out.")
        require_free_gpu()
        free = shutil.disk_usage(os.path.join(ROOT, "models") if os.path.isdir(os.path.join(ROOT, "models")) else ROOT).free
        if free < 60 * 1024**3:
            sys.exit(f"Merging Inkling 2 Mini writes about 53 GB; only {free / 1024**3:.0f} GB of disk is free.")
    elif not args.base:
        trained_on = (read_json(os.path.join(adapter, "adapter_config.json")) or {}).get("base_model_name_or_path")
        args.base = full_precision_of(trained_on)
        if not args.base:
            sys.exit(f"Cannot tell which 16-bit model '{trained_on}' came from. Pass it with --base.")
        print(f"adapter was trained on {trained_on}; merging into {args.base}")
    out = args.output or os.path.join(ROOT, "models", args.name)
    check_output(out, args.overwrite)
    job = Job(args.name, "merge", args)
    prepare_output(out)
    job.write(output=out)
    job.run(lambda: merge_inkling(job, adapter, out) if inkling else merge(job, adapter, args.base, out))


def merge_inkling(job, adapter, out):
    from unsloth import FastModel

    job.phase("Loading the model and its adapter on the GPU", 0.05)
    model, tokenizer = FastModel.from_pretrained(model_name=adapter, max_seq_length=2048, load_in_4bit=True)
    job.phase("Rebuilding the 16-bit model with the adapter merged in (about 53 GB)", 0.2)
    try:
        model.save_pretrained_merged(out, tokenizer, save_method="merged_16bit")
    except Exception as e:
        # Unsloth (as of 2026-12-01) copies tokenizer.json out of the download cache, where it is read-only,
        # and then fails to save the tokenizer over it. That is its very last step: the weights are complete
        # once the index file exists, so make the copies writable and save the tokenizer ourselves.
        if "Permission denied" not in str(e) or not os.path.isfile(os.path.join(out, "model.safetensors.index.json")):
            raise
        for f in os.listdir(out):
            os.chmod(os.path.join(out, f), 0o644)
        tokenizer.save_pretrained(out)
        print("saved the tokenizer after making the copied files writable")
    index = read_json(os.path.join(out, "model.safetensors.index.json")) or {}
    shards = set((index.get("weight_map") or {}).values())
    if not shards or not all(os.path.isfile(os.path.join(out, f)) for f in shards):
        raise RuntimeError(f"the merge did not write a complete model to {out}")
    job.write(output_bytes=dir_bytes(out))
    print(f"saved merged model to {out}")


def merge(job, adapter, base, out):
    import torch
    import transformers
    from peft import PeftModel

    job.phase("Loading the full-precision model into RAM (downloaded first if needed)", 0.05)
    config = transformers.AutoConfig.from_pretrained(base)
    cls = getattr(transformers, (config.architectures or ["AutoModelForCausalLM"])[0])
    model = cls.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)

    job.phase("Applying the adapter", 0.5)
    model = PeftModel.from_pretrained(model, adapter)
    lora = [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "weight")]
    if not lora:
        raise RuntimeError("the adapter did not attach to any layer of this base model")
    probe_name, probe = lora[len(lora) // 2]
    before = probe.weight.detach().clone()
    model = model.merge_and_unload()
    changed = (dict(model.named_modules())[probe_name.replace("base_model.model.", "", 1)].weight - before
               ).float().abs().max().item()
    print(f"merged {len(lora)} adapted layers; largest change in {probe_name}: {changed:.3g}")
    if changed == 0:
        raise RuntimeError("merging changed nothing: the adapter weights are all zero")

    job.phase("Saving the merged model", 0.6)
    model.save_pretrained(out, max_shard_size="5GB")
    save_tokenizer((adapter, base), out)  # prefer the tokenizer + chat template saved with the adapter
    job.write(output_bytes=dir_bytes(out))
    print(f"saved merged model to {out}")


if __name__ == "__main__":
    main()
