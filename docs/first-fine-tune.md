[Graft](../README.md) / [Documentation](../README.md#documentation)

# Your first fine-tune, start to finish

Every step below is also in [the menu](menu.md) (`./tui`, then `w` for the guided walkthrough). By hand:

**1. Put your examples in `data/`.** One JSON object per line, each a short conversation ending in the
reply you want the model to learn (see [Data](data.md)). `data/sample.jsonl` is a tiny example to try things with: 40 sums and 20 questions answered with a tool call.

    ./graft data_tool check data/my.jsonl          # how many usable examples, what is wrong, how long they are

**2. Start the dashboard** (optional; the menu shows the same information).

    ./graft boot                                   # starts it now, on port 8080 of this machine
    ./graft boot install                           # and after every reboot from now on

**3. Train.** The first run downloads the model: 17 GB for the default Qwen3.8-27B. For a quick first
try, Mistral 7B is 4 GB and trains the sample in under a minute.

    ./run.sh first-run --model unsloth/mistral-7b-instruct-v0.3-bnb-4bit --data data/sample.jsonl --max-steps 30
    ./run.sh my-run --data data/my.jsonl --eval-data data/my-eval.jsonl --epochs 2      # a real run, on Qwen

The job runs in the background and survives closing your terminal. Follow it with `tail -f logs/my-run.log`,
in the menu, or on the dashboard. Stop it with `tmux send-keys -t my-run C-c`; continue with `./run.sh my-run --resume`.

**4. Try it and check what changed.**

    ./graft chat --run my-run                                              # talk to the trained adapter
    ./graft compare --run my-run --data data/my-eval.jsonl --score 100     # same questions, before and after

**5. Turn it into a model file you can use anywhere.** Merging downloads the full 16-bit model the first
time (55 GB for Qwen3.8-27B) and writes a model of the same size; the GGUF is about a third of that.

    ./run.sh my-merged merge --run my-run
    ./run.sh my-gguf quantize --model models/my-merged --gguf q4_k_m
    rm -r models/my-merged                                              # no longer needed once the GGUF exists

**6. Use it.**

    ./graft chat_gguf models/my-gguf               # chat with the file itself
    ./graft serve start models/my-gguf             # or serve it as an OpenAI-compatible API on port 8081

The file is `models/my-gguf/my-gguf-Q4_K_M.gguf`. It is a standard GGUF file, so it can be copied to
another machine and run with llama.cpp or any program that reads GGUF; only llama.cpp was tried here.

Only one job can use the GPU at a time. A job that needs it refuses to start while another is running,
and serving a model holds the GPU until `./graft serve stop`.
