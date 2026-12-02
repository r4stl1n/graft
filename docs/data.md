[Graft](../README.md) / [Documentation](../README.md#documentation)

# Data

JSONL, one example per line: `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`
or `{"text": "<already templated>"}`. Only assistant replies are trained on unless `--all-tokens`.
Examples longer than `--max-seq-length` (default 2048 tokens) are cut off at the end; the
dashboard's Data tab shows how many.

    ./graft data_tool check data/my.jsonl          # usable examples, problems, length histogram
    ./graft data_tool clean data/my.jsonl          # -> data/my.clean.jsonl
    ./graft data_tool import raw/faq.csv           # -> data/faq.jsonl

Import understands CSV/TSV with a question and an answer column, JSON lists, and the common JSONL
layouts (messages, conversations, instruction/output, prompt/completion). The menu's Data tab (`3`)
shows the same check for every file in `data/`; `k` cleans or converts, `t` trains on it. The
dashboard's Data files tab uploads a file from your browser straight into `data/`.
