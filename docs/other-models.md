[Graft](../README.md) / [Documentation](../README.md#documentation)

# Other models

Qwen3.8-27B is the default, not a requirement. Pass any 4-bit model Unsloth can load:

    ./run.sh my-run --model unsloth/mistral-7b-instruct-v0.3-bnb-4bit --data data/train.jsonl

Where replies start is read from the model's own chat template (override with
`--instruction-part` / `--response-part`). `merge` works out the matching 16-bit model from the
adapter (`...-bnb-4bit` -> the same name without it); pass `--base` if it cannot. `quantize`,
`abliterate` and `./graft chat --base <model>` take any model too, and the menu lists every model
already downloaded plus a box to type another. Tested end to end with Mistral 7B Instruct v0.3
(train, chat, merge, GGUF, 4-bit, abliterate). The memory and timing numbers in these pages are
for the 27B Qwen model.

Limits: the model must be supported by the installed transformers (5.24) and have a normal
16-bit release. Inkling 2 Mini has no 16-bit release and is handled specially: see [Inkling 2 Mini](inkling.md).
