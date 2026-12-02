"""Quantize a full-precision model.

  ./run.sh my-gguf quantize --model models/my-merged --gguf q4_k_m,q8_0   # for llama.cpp / Ollama / LM Studio
  ./run.sh my-4bit quantize --model models/my-merged --bnb4                # 4-bit, for train.py --model / chat.py

--model is a 16-bit model: a local directory (from merge.py or abliterate.py) or a Hugging Face id.
GGUF runs on the CPU. --bnb4 needs the GPU for a few minutes.
"""

import argparse
import os
import sys

import modelenv

from jobs import BASE_MODEL, ROOT, Job, check_output, dir_bytes, prepare_output, require_free_gpu, save_tokenizer

LLAMA = os.path.join(ROOT, "tools", "llama.cpp")
QUANTIZE_BIN = os.path.join(LLAMA, "build", "bin", "llama-quantize")
UNQUANTIZED = ("bf16", "f16", "f32")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Job name; the result goes to models/<name>")
    p.add_argument("--model", default=BASE_MODEL, help="Full-precision model: local directory or Hugging Face id")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--gguf", metavar="TYPES",
                   help="Comma-separated GGUF types, e.g. q4_k_m,q5_k_m,q8_0 (bf16 keeps the unquantized file)")
    g.add_argument("--bnb4", action="store_true", help="bitsandbytes 4-bit (NF4) model for training/inference here")
    p.add_argument("--output", help="Default: models/<name>")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if os.path.isfile(os.path.join(args.model, "adapter_config.json")):
        sys.exit(f"{args.model} is a LoRA adapter, not a model. Merge it first: ./run.sh <name> merge --adapter ...")
    if args.bnb4 and modelenv.family(args.model) == "inkling":
        sys.exit("A 4-bit copy of a merged Inkling 2 model cannot be made yet (Unsloth does not support it).\n"
                 "To chat with the result here, use the adapter (c on the training run) or make a GGUF.")
    if args.bnb4:
        require_free_gpu()
    out = args.output or os.path.join(ROOT, "models", args.name)
    check_output(out, args.overwrite)
    job = Job(args.name, "quantize", args)
    prepare_output(out)
    job.write(output=out)
    job.run(lambda: (bnb4 if args.bnb4 else gguf)(job, args, out))
    job.write(output_bytes=dir_bytes(out))


def ensure_llama_cpp(job):
    if os.path.isfile(QUANTIZE_BIN):
        return
    job.phase("Fetching and building llama.cpp (one time, a few minutes)", 0.02)
    job.sh(["bash", os.path.join(ROOT, "setup.sh"), "--llama-cpu"])   # one pinned version; see setup.sh


def gguf(job, args, out):
    types = [t.strip().lower() for t in args.gguf.split(",") if t.strip()]
    if not types:
        raise SystemExit("--gguf needs at least one type, e.g. q4_k_m")
    ensure_llama_cpp(job)

    model = args.model
    if not os.path.isdir(model):
        job.phase(f"Downloading {model}", 0.05)
        from huggingface_hub import snapshot_download
        model = snapshot_download(model)

    # One unquantized GGUF first; every requested type is cut from it.
    base_type = next((t for t in types if t in UNQUANTIZED), "bf16")
    base_file = os.path.join(out, f"{args.name}-{base_type.upper()}.gguf")
    job.phase(f"Converting to GGUF ({base_type})", 0.1)
    job.sh([sys.executable, os.path.join(LLAMA, "convert_hf_to_gguf.py"), model,
            "--outfile", base_file, "--outtype", base_type])

    todo = [t for t in types if t not in UNQUANTIZED]
    for i, t in enumerate(todo):
        job.phase(f"Quantizing to {t.upper()} ({i + 1} of {len(todo)})", 0.4 + 0.6 * i / len(todo))
        job.sh([QUANTIZE_BIN, base_file, os.path.join(out, f"{args.name}-{t.upper()}.gguf"), t.upper(),
                str(os.cpu_count() or 8)])
    if base_type not in types:
        os.remove(base_file)
    files = sorted(f for f in os.listdir(out) if f.endswith(".gguf"))
    # For Ollama: `ollama create <name> -f Modelfile` in this directory. The chat template travels inside
    # the GGUF file; Ollama reads it from there for the common model families.
    pick = next((f for f in files if "Q4_K_M" in f), files[0])
    with open(os.path.join(out, "Modelfile"), "w") as f:
        f.write(f"# ollama create {args.name} -f Modelfile     (run in this directory, on the machine with Ollama)\n"
                f"FROM ./{pick}\n")
    print("wrote: " + ", ".join(files) + ", Modelfile (for Ollama)")


def bnb4(job, args, out):
    import torch
    import transformers

    job.phase("Loading and quantizing to 4-bit on the GPU", 0.1)
    config = transformers.AutoConfig.from_pretrained(args.model)
    cls = getattr(transformers, (config.architectures or ["AutoModelForCausalLM"])[0])
    quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = cls.from_pretrained(args.model, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0})
    job.phase("Saving the 4-bit model", 0.8)
    model.save_pretrained(out)
    save_tokenizer((args.model,), out)
    print(f"saved 4-bit model to {out}\nTrain on it with:  ./run.sh <run> --model {os.path.relpath(out, ROOT)} --data ...")


if __name__ == "__main__":
    main()
