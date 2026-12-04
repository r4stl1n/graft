[Graft](../README.md) / [Documentation](../README.md#documentation)

# Data

JSONL, one example per line: `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`
or `{"text": "<already templated>"}`. Only assistant replies are trained on unless `--all-tokens`.
Examples longer than `--max-seq-length` (default 2048 tokens) are cut off at the end; the
dashboard's Data tab shows how many. Examples with tool results are shortened there first, see below.

    ./graft data_tool check data/my.jsonl          # usable examples, problems, length histogram
    ./graft data_tool clean data/my.jsonl          # -> data/my.clean.jsonl
    ./graft data_tool import raw/faq.csv           # -> data/faq.jsonl

Import understands CSV/TSV with a question and an answer column, JSON lists, and the common JSONL
layouts (messages, conversations, instruction/output, prompt/completion). The menu's Data tab (`3`)
shows the same check for every file in `data/`; `k` cleans or converts, `t` trains on it. The
dashboard's Data files tab uploads a file from your browser straight into `data/`.

## Tool calls (retrieval traces)

An example can show the model calling a tool and answering from what came back. One line of the
file, spread out here for reading:

    {"tools": [{"type": "function", "function": {"name": "search_docs",
                "description": "Search the product documentation.",
                "parameters": {"type": "object",
                               "properties": {"query": {"type": "string"}}, "required": ["query"]}}}],
     "messages": [
       {"role": "system", "content": "Search the docs before answering product questions."},
       {"role": "user", "content": "How does the export service check who is calling it?"},
       {"role": "assistant", "content": "", "tool_calls": [
         {"type": "function", "function": {"name": "search_docs",
                                           "arguments": {"query": "export service authentication"}}}]},
       {"role": "tool", "name": "search_docs", "content": "[export/auth.md] The export service ..."},
       {"role": "assistant", "content": "The export service validates a signed service token ..."}]}

`data/sample.jsonl` ends with 20 such examples (an invented product and a `search_docs` tool), four of
them with an answer that says the docs do not cover the question.

- **Format.** Everything is written by the base model's own chat template, so training shows the
  model the same tool-calling format it meets at inference: Qwen's `<tool_call>` blocks, Mistral's
  `[TOOL_CALLS]`, Inkling's tool messages. Arguments may be an object or a JSON string, and call
  ids may be left out: both are put into the form the template needs.
- **Tool definitions.** `"tools"` on each example, or one file for the whole run with
  `--tools tools.json` (used for examples that carry none). The run remembers them
  (`runs/<name>/tools.json`), and chat, side by side and the before/after check show them to the
  model again.
- **What is trained.** The tool call and the final answer. The tool result, like the question, is
  context only. The trainer checks this for the model in use before it starts and stops if the
  model's template would get it wrong.
- **Length.** A retrieved passage can be long, and an example over the context limit loses its
  end, which here is the answer. So in such an example the tool results are shortened (longest
  first, marked with `…`) until it fits, and the log and the dashboard's data report say in how
  many examples that happened. `--max-tool-tokens N` cuts every tool result to N tokens whether
  or not the example fits. Raise `--max-seq-length` instead if the model leaves room: the
  default Qwen3.8-27B is at 20.8 GB of 24 at 2,048 tokens, a 7B model has plenty.
- `data_tool check` and `clean` keep these fields and report examples whose tool calls are
  malformed, whose tool result has no call before it, or that use tools without defining any.
- With Mistral, a system prompt is not in the training text at all: its template only writes
  one in front of the last user message of a prompt, and a training example ends with a reply.
