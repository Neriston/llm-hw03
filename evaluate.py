"""Recreate the comparison from predictions, using the course scorer."""
import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path
from engine import read, write
from score import norm_calls, score

NAMES = ["base", "shots3", "attn8", "attn16", "full16", "dora16", "full16_long",
         "full16_long_hints", "signatures", "signatures_hints", "signatures_refine",
         "signatures_focus", "signatures_narrow", "complement", "complement_refine",
         "complement_focus", "complement_narrow"] + [
             model+"_"+mode+"_checked" for model in ("signatures","complement")
             for mode in ("refine","focus","narrow")]


NAMES.extend(["full16_t4","qlora16_t4","complement_longcalls","midpoint_raw","midpoint_hints","midpoint_checked",
              "midpoint_longcalls","midpoint_options"])


def check(predictions, inputs):
    if {r["id"] for r in inputs} != {r["id"] for r in predictions}:
        raise ValueError("Prediction IDs and input IDs differ")
    if any("calls" not in p or (p["calls"] is not None and norm_calls(p["calls"]) is None)
           for p in predictions):
        raise ValueError("Invalid calls field")
    return sum(norm_calls(p["calls"]) is not None for p in predictions) / len(inputs)


def contrast(current, previous):
    wins = sum(a and not b for a,b in zip(current,previous,strict=True))
    losses = sum(b and not a for a,b in zip(current,previous,strict=True))
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n,i) for i in range(min(wins,losses)+1)) / 2**n)
    return dict(wins=wins,losses=losses,p_value=p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    dev = read("data/dev.jsonl")
    experiments, summary = [], {}
    matched = {}
    for name in NAMES:
        rows = read(f"runs/{name}.jsonl")
        check(rows, dev)
        result = score(rows, dev)
        matched[name] = [d["correct"] for d in result["details"]]
        reasons = Counter(d["reason"] for d in result.pop("details") if not d["correct"])
        model_name = name.removesuffix("_checked").removesuffix("_hints").removesuffix("_refine").removesuffix("_focus").removesuffix("_narrow")
        if name.startswith("midpoint_"):
            model_name="midpoint"
        elif name=="complement_longcalls":
            model_name="complement"
        summary[name] = dict(result, errors=reasons, adapter=model_name,
                             vs_base=contrast(matched[name],matched["base"]))
        if name.endswith(("_hints","_refine","_focus","_narrow","_checked")):
            summary[name]["vs_no_hints"] = contrast(matched[name],matched["midpoint_raw" if model_name=="midpoint" else model_name])
        stats = (dict(trainable_params=0, train_minutes=0, peak_memory_gb="") if name in NAMES[:2]
                 else json.loads(Path(f"adapters/{model_name}/metrics.json").read_text()))
        experiments.append([name, stats["trainable_params"], round(stats["train_minutes"], 4),
                            stats["peak_memory_gb"] if name in NAMES[:2] else round(stats["peak_memory_gb"], 4),
                            round(result["accuracy"], 8)])
        print(name, f"{result['accuracy']:.3%}", reasons)
    summary["qlora16_t4"]["vs_full16_t4"]=contrast(matched["qlora16_t4"],matched["full16_t4"])
    best = max(NAMES[2:], key=lambda n: (summary[n]["accuracy"], -next(x[1] for x in experiments if x[0]==n)))
    summary[best]["vs_previous"] = contrast(matched[best],matched["signatures_refine"])
    summary[best]["vs_last_version"] = contrast(matched[best],matched["complement_refine_checked"])
    print("Selected by exact match, ties resolved by parameter count:", best)
    Path("runs/best.txt").write_text(best + "\n")
    with open("experiments.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"])
        out.writerows(experiments)
    if args.test:
        test = read("data/test_inputs.jsonl")
        for file in ("test_answers_base.jsonl", "test_answers.jsonl"):
            share = check(read(file), test)
            print(file, f"{share:.2%} valid JSON calls")
            summary[file] = {"valid_share": share, "n": len(test)}
            if file == "test_answers.jsonl" and share < .95:
                raise ValueError("Less than 95% valid calls in the adapter output")
    write("diagnostics.json", summary)


if __name__ == "__main__":
    main()
