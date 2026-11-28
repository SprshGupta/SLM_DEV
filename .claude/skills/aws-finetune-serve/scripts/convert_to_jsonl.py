#!/usr/bin/env python3
"""Convert raw client domain data (FAQ / Q&A / info) into training JSONL.

Stdlib only - no third-party deps, runs anywhere (Lambda, laptop, CI).

Accepted inputs (auto-detected by extension and content):
  .csv   - columns matched case-insensitively among these families:
             question | q | prompt | instruction      -> the ask
             answer   | a | completion | response | output -> the reply
             context  | input                            -> optional extra context
  .json  - a list of objects, or {"data": [...]}, each object using the keys above
  .jsonl - one such object per line
  .txt   - blocks separated by blank lines, each either:
             "Q: ...\nA: ..."   or   first line = question, rest = answer

Output dialects (--format):
  sagemaker (default) -> {"instruction": "...", "input": "", "output": "..."}
                         (Alpaca-style; also what this repo's data.py expects)
  bedrock             -> {"prompt": "...", "completion": "..."}
                         (Amazon Bedrock text fine-tuning schema)

Writes train.jsonl (+ validation.jsonl when --val-split > 0) to --out-dir and
prints row counts. Blank/duplicate pairs are dropped.

Example:
  python convert_to_jsonl.py --input faq.csv --out-dir ./out --format bedrock --val-split 0.1
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

Q_KEYS = ("question", "q", "prompt", "instruction")
A_KEYS = ("answer", "a", "completion", "response", "output")
C_KEYS = ("context", "input")


def _pick(d: dict, keys) -> str:
    """First non-empty value whose key matches (case-insensitively) one in keys."""
    lower = {str(k).strip().lower(): v for k, v in d.items()}
    for k in keys:
        v = lower.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def _records_from_rows(rows):
    for row in rows:
        q = _pick(row, Q_KEYS)
        a = _pick(row, A_KEYS)
        c = _pick(row, C_KEYS)
        if q and a:
            yield {"instruction": q, "input": c, "output": a}


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        yield from _records_from_rows(csv.DictReader(f))


def load_json(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("data", [data])
    yield from _records_from_rows(data)


def load_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    yield from _records_from_rows(rows)


def load_txt(path: Path):
    blocks = [b.strip() for b in path.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        q = a = ""
        if lines[0].lower().startswith(("q:", "question:")):
            q = lines[0].split(":", 1)[1].strip()
            ans = [ln.split(":", 1)[1].strip() if ln.lower().startswith(("a:", "answer:")) else ln
                   for ln in lines[1:]]
            a = " ".join(ans).strip()
        else:
            q, a = lines[0], " ".join(lines[1:]).strip()
        if q and a:
            yield {"instruction": q, "input": "", "output": a}


LOADERS = {".csv": load_csv, ".json": load_json, ".jsonl": load_jsonl, ".txt": load_txt}


def to_dialect(rec: dict, fmt: str) -> dict:
    instruction, context, output = rec["instruction"], rec["input"], rec["output"]
    if fmt == "bedrock":
        prompt = f"{instruction}\n\n{context}".strip() if context else instruction
        return {"prompt": prompt, "completion": output}
    # sagemaker / alpaca
    return {"instruction": instruction, "input": context, "output": output}


def dedupe(records):
    seen, out = set(), []
    for r in records:
        key = (r["instruction"], r["input"], r["output"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def write_jsonl(path: Path, rows, fmt):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(to_dialect(r, fmt), ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Convert raw client data to training JSONL.")
    ap.add_argument("--input", required=True, help="Path to .csv/.json/.jsonl/.txt")
    ap.add_argument("--out-dir", required=True, help="Directory to write train/validation jsonl")
    ap.add_argument("--format", choices=("sagemaker", "bedrock"), default="sagemaker")
    ap.add_argument("--val-split", type=float, default=0.0, help="Fraction held out for validation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path(args.input)
    loader = LOADERS.get(src.suffix.lower())
    if loader is None:
        sys.exit(f"Unsupported input '{src.suffix}'. Use .csv/.json/.jsonl/.txt")

    records = dedupe(list(loader(src)))
    if not records:
        sys.exit("No valid (question, answer) pairs found. Check column names / format.")

    random.Random(args.seed).shuffle(records)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_val = int(len(records) * args.val_split)
    val, train = records[:n_val], records[n_val:]

    write_jsonl(out_dir / "train.jsonl", train, args.format)
    print(f"Wrote {len(train)} rows -> {out_dir / 'train.jsonl'} (format: {args.format})")
    if n_val:
        write_jsonl(out_dir / "validation.jsonl", val, args.format)
        print(f"Wrote {len(val)} rows -> {out_dir / 'validation.jsonl'}")


if __name__ == "__main__":
    main()
