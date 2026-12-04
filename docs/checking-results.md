[Graft](../README.md) / [Documentation](../README.md#documentation)

# Trying and judging the result

    ./graft chat --run my-run                       # interactive
    ./graft chat --run my-run --prompt "..."        # one answer
    ./graft chat --base --prompt "..."              # base model, for comparison
    ./graft chat --model models/my-4bit             # a model from quantize --bnb4

Stop training first: the model needs the whole GPU.

A run trained on tool calls is shown its tool definitions again here (`--tools FILE` gives others).
Nothing runs a tool for you: chat prints the call the model makes, and `/tool <what the tool
returned>` hands the result back so it can answer. The before/after check asks for the final answer
of each example, after its tool results.

    ./graft sidebyside --run my-run                                  # same question to base, checkpoints, adapter
    ./graft compare --run my-run --data data/eval.jsonl --score 100 --judge
    ./graft refusals --run my-run                                    # refusals out of 100, before and after

`--judge` has the untouched base model grade every answer from 1 to 5 against the wanted answer, for
replies where wording varies and exact match says little. It is the same model family grading itself,
so trust the before/after difference more than the absolute number. `refusals.py` uses the same 100
prompts and keyword list as the abliteration search, so its numbers line up with that search's
"Refusals" score; it counts keywords, so a model that answers nonsense also scores 0. In the menu:
side by side is the first choice under `c` on a training run, and the walkthrough has a checkbox for
grading and one for the refusal count.
