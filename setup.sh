#!/usr/bin/env bash
# Set Graft up on a machine. Safe to run again: it only adds what is missing.
#
#   ./setup.sh                    check the machine, then build the two Python environments (about 12 GB)
#   ./setup.sh --check            only check the machine; change nothing
#   ./setup.sh --llama            also fetch and build llama.cpp now (otherwise the first GGUF job does it)
#   ./setup.sh --download NAME    also download a model now: qwen, mistral, inkling, or any Hugging Face id
#                                 (otherwise the first job that needs a model downloads it)
#   ./setup.sh --no-heretic       skip the second environment (abliteration of Qwen / Mistral)
#
# What it installs, and why the versions are fixed:
#   .venv          everything except Heretic, exactly as listed in requirements/main.lock.txt: the set tested on
#                  2026-12-01 with Qwen3.8-27B, Mistral 7B and Inkling 2 Mini. Two entries are deliberate:
#                  transformers 5.24.0 (the first release that knows Inkling 2 Mini) and Unsloth at fixed
#                  GitHub commits (Inkling training is not in a numbered release yet). Unsloth's own metadata
#                  still says "transformers <= 5.18", which is why packages are installed without resolving.
#   .venv-heretic  Heretic 2.1.0 and its dependencies (requirements/heretic.lock.txt). It is a separate
#                  program with its own pins, so it gets its own environment.
#   tools/llama.cpp  one fixed commit, the one tested here for converting and running Inkling 2 GGUF files.
# PyTorch is the CUDA 13.2 build; the NVIDIA driver must support that (nvidia-smi shows "CUDA Version").
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

LLAMA_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_COMMIT=b80ec40d090c71399d9eb42eed17f4575ddef97c
TORCH_INDEX=https://download.pytorch.org/whl/cu132
NEED_CUDA=13.2

check_only=0; heretic=1; llama=""; downloads=()
while (($#)); do
  case "$1" in
    --check) check_only=1 ;;
    --no-heretic) heretic=0 ;;
    --llama) llama=full ;;
    --llama-cpu) llama=cpu ;;                     # what quantize.py calls when llama.cpp is missing
    --download) downloads+=("${2:?--download needs a name: qwen, mistral, inkling or a Hugging Face id}"); shift ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see ./setup.sh --help)" >&2; exit 1 ;;
  esac
  shift
done

ok()   { printf '  ok    %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; warnings=$((warnings + 1)); }
bad()  { printf '  MISSING  %s\n' "$*"; missing=$((missing + 1)); }
have() { command -v "$1" >/dev/null 2>&1; }
warnings=0; missing=0

check_machine() {
  echo "Checking this machine"
  if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    bad "Linux on x86_64 is required (this is $(uname -s) $(uname -m)): the pinned packages are built for it"
  fi
  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    local name mem cuda
    name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
    ok "GPU: $name, $(((mem + 512) / 1024)) GB"
    if [[ -z "$cuda" ]] || [[ "$(printf '%s\n%s\n' "$NEED_CUDA" "$cuda" | sort -V | head -1)" != "$NEED_CUDA" ]]; then
      warn "the NVIDIA driver supports CUDA ${cuda:-?}; the pinned PyTorch needs $NEED_CUDA or newer. Update the driver, or the GPU will not be usable"
    else
      ok "driver supports CUDA $cuda (needs $NEED_CUDA)"
    fi
    if ((mem < 22000)); then
      warn "$(((mem + 512) / 1024)) GB of GPU memory: the 27B Qwen model and Inkling 2 Mini need about 24 GB. Smaller models (e.g. Mistral 7B) work"
    elif ((mem > 26000)); then
      ok "more than 24 GB of GPU memory: everything fits; batch sizes and Inkling's limits scale up with it. Time estimates were measured on 24 GB and will be pessimistic"
    fi
  else
    bad "an NVIDIA GPU with a working driver (nvidia-smi does not run)"
  fi
  have uv   && ok "uv $(uv --version | awk '{print $2}')" || bad "uv, which builds the Python environments. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"
  have tmux && ok "tmux" || bad "tmux: every job runs in a tmux session. Install with your package manager (apt install tmux)"
  have git  && ok "git"  || bad "git: Unsloth and llama.cpp are fetched with it (apt install git)"
  if have cmake && (have c++ || have g++); then ok "cmake and a C++ compiler (for llama.cpp)"
  else warn "cmake or a C++ compiler is missing: needed only for GGUF files (apt install cmake build-essential)"; fi
  if have nvcc || ls /usr/local/cuda*/bin/nvcc >/dev/null 2>&1; then ok "CUDA compiler (GPU build of llama.cpp, for fast GGUF chat and serving)"
  else warn "no CUDA compiler (nvcc): GGUF files can still be made, but chatting with them uses the CPU and serving is unavailable"; fi
  local ram disk
  ram=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo 0)
  if ((ram >= 60)); then ok "$ram GB of RAM"
  else warn "$ram GB of RAM: merging a 27B model needs about 55 GB. Training, and smaller models, need far less"; fi
  disk=$(df -Pk . | awk 'NR==2 {printf "%d", $4 / 1048576}')
  if ((disk >= 150)); then ok "$disk GB of free disk here"
  else warn "$disk GB of free disk here: a 27B model is 17 GB in 4-bit and 55 GB in 16-bit, a merge writes 50 GB more, and models download to ~/.cache/huggingface"; fi
  echo
}

fetch_llama() {
  if [[ ! -f tools/llama.cpp/CMakeLists.txt ]]; then
    echo "Fetching llama.cpp (${LLAMA_COMMIT:0:7})"
    mkdir -p tools/llama.cpp
    git -C tools/llama.cpp init -q
    git -C tools/llama.cpp fetch -q --depth 1 "$LLAMA_REPO" "$LLAMA_COMMIT"
    git -C tools/llama.cpp checkout -q FETCH_HEAD
  fi
}

build_llama_cpu() {
  fetch_llama
  if [[ ! -x tools/llama.cpp/build/bin/llama-quantize ]]; then
    echo "Building llama.cpp for the CPU (a few minutes)"
    cmake -S tools/llama.cpp -B tools/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CUDA=OFF >/dev/null
    cmake --build tools/llama.cpp/build --target llama-quantize llama-cli -j "$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))" | tail -2
  fi
}

# quantize.py's entry point: nothing but llama.cpp
if [[ $llama == cpu ]]; then build_llama_cpu; exit 0; fi

check_machine
if ((check_only)); then
  echo "$missing missing, $warnings warnings. Nothing was changed."
  exit $((missing > 0))
fi
if ((missing)); then
  echo "Install what is marked MISSING above, then run ./setup.sh again." >&2
  exit 1
fi

echo "Building .venv from requirements/main.lock.txt (downloads about 6 GB the first time)"
uv venv .venv --python 3.13 --allow-existing -q
uv pip install -q -p .venv --no-deps --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match -r requirements/main.lock.txt
.venv/bin/python - <<'EOF'
import importlib.metadata as m
import torch
print(f"  ok    torch {torch.__version__}, transformers {m.version('transformers')}, unsloth {m.version('unsloth')}")
if torch.cuda.is_available():
    print(f"  ok    PyTorch sees the GPU: {torch.cuda.get_device_name(0)}")
else:
    print("  WARN  PyTorch cannot use the GPU. Check the NVIDIA driver (see the CUDA line above); nothing here runs on the CPU.")
EOF

if ((heretic)); then
  echo "Building .venv-heretic from requirements/heretic.lock.txt (about 6 GB the first time)"
  uv venv .venv-heretic --python 3.13 --allow-existing -q
  uv pip install -q -p .venv-heretic --no-deps -r requirements/heretic.lock.txt
  [[ -x .venv-heretic/bin/heretic ]] && echo "  ok    heretic $(.venv-heretic/bin/python -c 'import importlib.metadata as m; print(m.version("heretic-llm"))')"
fi

mkdir -p data runs models logs

if [[ $llama == full ]]; then
  build_llama_cpu
  if [[ ! -x tools/llama.cpp/build-cuda/bin/llama-cli ]]; then
    scripts/chat_gguf.sh --build-gpu || echo "  WARN  no GPU build of llama.cpp; the CPU build works"
  fi
fi

for name in ${downloads[@]+"${downloads[@]}"}; do
  case "$name" in
    qwen) repo=unsloth/Qwen3.8-27B-unsloth-bnb-4bit ;;
    mistral) repo=unsloth/mistral-7b-instruct-v0.3-bnb-4bit ;;
    inkling) repo=unsloth/Inkling-2-Mini-unsloth-bnb-4bit ;;
    *) repo="$name" ;;
  esac
  echo "Downloading $repo"
  .venv/bin/hf download "$repo" >/dev/null && echo "  ok    $repo"
done

cat <<'EOF'

Ready. Next:
  ./tui                                   the menu: press w for a guided first fine-tune
  ./run.sh first-run --data data/sample.jsonl --max-steps 30      or start a run directly
  ./graft boot install                       optional: dashboard on port 8080 after every boot, jobs resume
Put your own examples in data/ as .jsonl (see README, "Data"). Models download the first time they are used.
EOF
