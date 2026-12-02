"""Get data into shape for train.py (standard library only).

  ./graft data_tool check  data/my.jsonl                 # report what is in a file and what is wrong
  ./graft data_tool clean  data/my.jsonl                 # -> data/my.clean.jsonl without the problems
  ./graft data_tool import raw/faq.csv --out data/faq.jsonl
  ./graft data_tool import raw/faq.csv --user question --assistant answer --system "You are ..."

import understands CSV/TSV (one question column, one answer column), a JSON list, and JSONL in the
common layouts: messages, conversations (from/value), instruction/input/output, prompt/completion,
question/answer. Column names are guessed; pass --user/--assistant when the guess is wrong.
"""

import argparse
import csv
import json
import os
import sys

USER_KEYS = ("user", "question", "prompt", "instruction", "input", "query", "q", "human", "text_in")
REPLY_KEYS = ("assistant", "answer", "completion", "output", "response", "reply", "a", "gpt", "text_out")
SYSTEM_KEYS = ("system", "system_prompt")
ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
         "system": "system", "model": "assistant"}


def to_messages(row, user=None, assistant=None, system=None):
    """One record in any supported layout -> a messages list, or None if it cannot be understood."""
    if not isinstance(row, dict):
        return None
    if isinstance(row.get("messages"), list):
        msgs = [{"role": ROLES.get(str(m.get("role", "")).lower(), m.get("role")), "content": str(m.get("content", ""))}
                for m in row["messages"] if isinstance(m, dict)]
    elif isinstance(row.get("conversations"), list):   # ShareGPT
        msgs = [{"role": ROLES.get(str(m.get("from", "")).lower(), "user"), "content": str(m.get("value", ""))}
                for m in row["conversations"] if isinstance(m, dict)]
    else:
        low = {str(k).strip().lower(): v for k, v in row.items()}
        def pick(forced, keys):
            keys = [forced.lower()] if forced else keys
            filled = next((low[k] for k in keys if k in low and low[k] is not None and str(low[k]).strip()), None)
            # a known column that is empty is a bad row ("" -> reported as an empty reply), not an unknown layout
            return filled if filled is not None else ("" if any(k in low for k in keys) else None)
        q, a = pick(user, USER_KEYS), pick(assistant, REPLY_KEYS)
        if q is None or a is None:
            return None
        if not user and "instruction" in low and str(low.get("input") or "").strip():   # Alpaca: instruction + input
            q = f"{low['instruction']}\n\n{low['input']}"
        msgs = [{"role": "user", "content": str(q).strip()}, {"role": "assistant", "content": str(a).strip()}]
        sys_text = pick(None, SYSTEM_KEYS)
        if sys_text:
            msgs.insert(0, {"role": "system", "content": str(sys_text).strip()})
    if system and not (msgs and msgs[0]["role"] == "system"):
        msgs.insert(0, {"role": "system", "content": system})
    return msgs or None


def read_records(path):
    """Yields (record, error) for every row of a CSV/TSV/JSON/JSONL file."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv"):
        with open(path, newline="", encoding="utf-8-sig") as f:
            sample = f.read(4096)
            f.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
            except csv.Error:
                dialect = csv.excel_tab if ext == ".tsv" else csv.excel
            for row in csv.DictReader(f, dialect=dialect):
                yield row, None
        return
    with open(path, encoding="utf-8-sig") as f:
        head = f.read(1)
        f.seek(0)
        if ext == ".json" or head == "[":
            try:
                data = json.load(f)
            except ValueError as e:
                yield None, f"not valid JSON: {e}"
                return
            for row in (data if isinstance(data, list) else data.get("data") or data.get("rows") or [data]):
                yield row, None
            return
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line), None
            except ValueError:
                yield None, f"line {i} is not valid JSON"


def problems_of(msgs):
    """Why an example would teach nothing or the wrong thing; empty list = fine."""
    out = []
    if not any(m["role"] == "user" and m["content"].strip() for m in msgs):
        out.append("no user message")
    if msgs[-1]["role"] != "assistant":
        out.append("does not end with an assistant reply")
    elif not msgs[-1]["content"].strip():
        out.append("the reply is empty")
    if any(m["role"] not in ("system", "user", "assistant") for m in msgs):
        out.append("unknown role")
    return out


def analyse(path, user=None, assistant=None, system=None):
    """Reads a file once and returns (good examples in order, report)."""
    good, seen, prompts = [], set(), {}
    rep = {"file": path, "rows": 0, "ok": 0, "unreadable": 0, "not_understood": 0, "problems": {},
           "duplicates": 0, "conflicting_answers": 0, "text_only": 0, "examples_of_problems": []}
    lengths = []
    for row, err in read_records(path):
        rep["rows"] += 1
        if err:
            rep["unreadable"] += 1
            continue
        if isinstance(row, dict) and "text" in row and "messages" not in row and len(row) == 1:
            rep["text_only"] += 1     # already templated text: train.py takes it as is
            key = json.dumps(row, sort_keys=True)
            if key in seen:
                rep["duplicates"] += 1
                continue
            seen.add(key)
            good.append(row)
            lengths.append(len(str(row["text"])) // 4)
            continue
        msgs = to_messages(row, user, assistant, system)
        if not msgs:
            rep["not_understood"] += 1
            if len(rep["examples_of_problems"]) < 3:
                rep["examples_of_problems"].append("columns not recognised: " + ", ".join(map(str, list(row)[:8]))
                                                   if isinstance(row, dict) else "not an object")
            continue
        bad = problems_of(msgs)
        if bad:
            for b in bad:
                rep["problems"][b] = rep["problems"].get(b, 0) + 1
            continue
        key = json.dumps(msgs, sort_keys=True)
        if key in seen:
            rep["duplicates"] += 1
            continue
        seen.add(key)
        prompt = json.dumps(msgs[:-1], sort_keys=True)
        if prompt in prompts and prompts[prompt] != msgs[-1]["content"]:
            rep["conflicting_answers"] += 1     # same question, different answer: kept, but worth a look
        prompts.setdefault(prompt, msgs[-1]["content"])
        good.append({"messages": msgs})
        lengths.append(sum(len(m["content"]) for m in msgs) // 4 + 8 * len(msgs))
    rep["ok"] = len(good)
    if lengths:
        srt = sorted(lengths)
        at = lambda p: srt[min(len(srt) - 1, int(p / 100 * len(srt)))]
        rep["tokens"] = {"mean": sum(srt) / len(srt), "p50": at(50), "p95": at(95), "max": srt[-1],
                         "over_2048": sum(x > 2048 for x in srt)}
        edges = [0, 64, 128, 256, 512, 1024, 2048, 4096, 10 ** 9]
        rep["histogram"] = [{"from": a, "to": b, "count": sum(a <= x < b for x in srt)}
                            for a, b in zip(edges, edges[1:]) if any(a <= x < b for x in srt)]
    return good, rep


def advice(rep):
    out = []
    n = rep["ok"]
    if n == 0:
        out.append("No usable examples. Check the column names (--user / --assistant) or the file format.")
    elif n < 50:
        out.append(f"{n} examples is very few; the model will mostly memorise them. Aim for a few hundred.")
    dropped = rep["rows"] - n
    if dropped:
        out.append(f"{dropped} of {rep['rows']} rows would be dropped (see above); 'clean' writes a file without them.")
    if rep["conflicting_answers"]:
        out.append(f"{rep['conflicting_answers']} questions appear with more than one answer; "
                   "the model cannot learn both.")
    t = rep.get("tokens")
    if t and t["over_2048"]:
        out.append(f"{t['over_2048']} examples are longer than about 2,048 tokens and would be cut off at the end "
                   f"with the default context limit; the longest is about {t['max']}.")
    return out


def print_report(rep):
    print(f"{rep['file']}: {rep['ok']} usable examples out of {rep['rows']} rows")
    for label, key in (("unreadable lines", "unreadable"), ("rows not understood", "not_understood"),
                       ("exact duplicates", "duplicates"), ("already-templated text rows", "text_only")):
        if rep[key]:
            print(f"  {rep[key]:>6}  {label}")
    for why, count in rep["problems"].items():
        print(f"  {count:>6}  {why}")
    for ex in rep["examples_of_problems"]:
        print(f"          e.g. {ex}")
    t = rep.get("tokens")
    if t:
        print(f"  length (rough tokens): typical {t['p50']}, 95% under {t['p95']}, longest {t['max']}")
        top = max(h["count"] for h in rep["histogram"])
        for h in rep["histogram"]:
            label = f"{h['from']}-{h['to']}" if h["to"] < 10 ** 9 else f"{h['from']}+"
            print(f"    {label:>10}  {'#' * max(1, round(30 * h['count'] / top))} {h['count']}")
    for line in advice(rep):
        print("  ! " + line)


def write_jsonl(rows, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("check", "clean", "import"))
    p.add_argument("file")
    p.add_argument("--out", help="clean: default <file>.clean.jsonl; import: default data/<name>.jsonl")
    p.add_argument("--user", help="column holding the question / prompt")
    p.add_argument("--assistant", help="column holding the answer")
    p.add_argument("--system", help="system prompt to put in front of every example")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    args = p.parse_args()
    if not os.path.isfile(args.file):
        sys.exit(f"no such file: {args.file}")
    good, rep = analyse(args.file, args.user, args.assistant, args.system)
    rep["advice"] = advice(rep)
    if args.action != "check":
        stem = os.path.splitext(os.path.basename(args.file))[0]
        out = args.out or (os.path.splitext(args.file)[0] + ".clean.jsonl" if args.action == "clean"
                           else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", stem + ".jsonl"))
        if os.path.abspath(out) == os.path.abspath(args.file):
            sys.exit("--out must be a different file from the input")
        if not good:
            print_report(rep)
            sys.exit("nothing usable to write")
        write_jsonl(good, out)
        rep["written"] = out
    if args.json:
        print(json.dumps(rep))
    else:
        print_report(rep)
        if rep.get("written"):
            print(f"wrote {rep['ok']} examples to {rep['written']}")


if __name__ == "__main__":
    main()
