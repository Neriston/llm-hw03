"""Independent, fixed-subset reproduction check. Does not use test labels."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from score import norm_calls
from engine import read


def matches(a, b):
    return norm_calls(a["calls"]) == norm_calls(b["calls"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--file", type=Path, help="published prediction file for comparison")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--output", type=Path, default=Path("runs/replay.jsonl"))
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--hints", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--style", choices=("typed","json"))
    parser.add_argument("--fresh", action="store_true", help="64 unused test IDs, seed 23122026, batch 16")
    args = parser.parse_args()
    extra = ["--style", args.style] if args.style else []
    if args.hints is not None:
        extra.append("--hints" if args.hints else "--no-hints")
    rows = read("data/test_inputs.jsonl")
    if args.fresh:
        args.n = 64
        seen = {r["id"] for r in random.Random(2026).sample(rows, 24)}
        subset = random.Random(23122026).sample([r for r in rows if r["id"] not in seen], args.n)
    else:
        subset = random.Random(2026).sample(rows, args.n)
    if not args.compare_only:
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d)/"questions.jsonl"
            inp.write_text("".join(json.dumps(r)+"\n" for r in subset))
            subprocess.run([sys.executable, "predict.py", "--adapter", args.adapter, "--input", str(inp),
                            "--output", str(args.output), "--batch-size", "16" if args.fresh else "12", *extra], check=True)
    if args.file is not None:
        original = {row["id"]: row for row in read(args.file)}
        rerun = {row["id"]: row for row in read(args.output)}
        if set(rerun) != {row["id"] for row in subset}:
            raise ValueError("Incorrect subset")
        mismatches = [uid for uid in rerun if not matches(original[uid], rerun[uid])]
        print(f"Matched {args.n-len(mismatches)}/{args.n} ({1-len(mismatches)/args.n:.1%})")
        missing = sum(rerun[k]["calls"] is None and original[k]["calls"] is None for k in rerun)
        print("Both null:", missing)
        print("Different ids:", mismatches)


if __name__ == "__main__":
    main()
