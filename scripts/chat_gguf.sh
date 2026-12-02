#!/usr/bin/env bash
# Chat with a GGUF file you made, using llama.cpp. This tests the file you will actually ship.
#   ./graft chat_gguf models/my-gguf                 # picks the Q4_K_M file, or the only one
#   ./graft chat_gguf models/my-gguf/x-Q8_0.gguf
# Uses the GPU build in tools/llama.cpp/build-cuda if ./graft chat_gguf --build-gpu has made one,
# otherwise the CPU build (slow for large models: a few words per second on a 27B model).
set -euo pipefail
cd "$(dirname "$0")/.."
L=tools/llama.cpp
if [[ "${1:-}" == "--build-gpu" ]]; then
  [[ -f "$L/CMakeLists.txt" ]] || { echo "llama.cpp is not here yet. Fetch and build it with: ./setup.sh --llama" >&2; exit 1; }
  cuda=""
  if command -v nvcc >/dev/null; then cuda="$(dirname "$(dirname "$(command -v nvcc)")")"
  else for d in /usr/local/cuda /usr/local/cuda-*; do [[ -x "$d/bin/nvcc" ]] && cuda="$d"; done; fi
  [[ -n "$cuda" ]] || { echo "The CUDA compiler (nvcc) is not installed on this server, so a GPU build is not possible. The CPU build still works." >&2; exit 1; }
  echo "building with CUDA from $cuda"
  PATH="$cuda/bin:$PATH" cmake -S "$L" -B "$L/build-cuda" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CUDA=ON -DCUDAToolkit_ROOT="$cuda"
  PATH="$cuda/bin:$PATH" cmake --build "$L/build-cuda" --target llama-cli -j "$(( $(nproc) - 2 ))"
  echo "GPU build ready"; exit 0
fi
target="${1:?usage: ./graft chat_gguf <models/name | file.gguf> [llama-cli options]}"; shift
if [[ -d "$target" ]]; then
  file=$(ls "$target"/*Q4_K_M*.gguf 2>/dev/null | head -1 || true)
  [[ -n "$file" ]] || file=$(ls -S "$target"/*.gguf 2>/dev/null | tail -1 || true)
  [[ -n "$file" ]] || { echo "no .gguf file in $target" >&2; exit 1; }
else
  file="$target"
fi
if [[ -x "$L/build-cuda/bin/llama-cli" ]]; then
  bin="$L/build-cuda/bin/llama-cli"; extra=(-ngl auto); echo "using the GPU build"   # auto: as many layers on the GPU as fit
elif [[ -x "$L/build/bin/llama-cli" ]]; then
  bin="$L/build/bin/llama-cli"; extra=(); echo "using the CPU build (slow for large models)"
else
  echo "llama.cpp is not built yet; run a GGUF quantize job once first" >&2; exit 1
fi
echo "loading $file   (Ctrl-C to leave)"
exec "$bin" -m "$file" -t "$(( $(nproc) - 2 ))" -c 4096 "${extra[@]}" "$@"
