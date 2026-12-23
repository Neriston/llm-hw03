"""Check the published dev results and test format without a GPU or model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from get_data import SHA256
from score import norm_calls, score


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]
    require(len(rows) == len({r["id"] for r in rows}) > 0, f"Empty file or duplicate IDs in {path}")
    return rows


def predictions(path, inputs):
    rows = read(path)
    require({r["id"] for r in rows} == {r["id"] for r in inputs}, f"Wrong IDs in {path}")
    for r in rows:
        require(set(r) == {"id", "calls"}, f"Wrong fields in {path}")
        require(r["calls"] is None or norm_calls(r["calls"]) is not None, f"Bad calls at {r['id']}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", action="store_true", help="Check all files in the extracted release")
    opt = parser.parse_args()
    checksums = {Path("data") / k: v for k, v in SHA256.items()}
    if opt.weights:
        checksums.update({Path(k): v for k, v in json.loads(
            Path("results/adapter_sha256.json").read_text()).items()})
    for path, digest in checksums.items():
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"SHA256 mismatch for {path}")
    dev = read("data/dev.jsonl")
    summary = json.loads(Path("diagnostics.json").read_text(encoding="utf-8"))
    training = json.loads(Path("results/training.json").read_text())
    with open("experiments.csv", newline="") as stream:
        variants = list(csv.DictReader(stream))
    names = {row["name"] for row in variants}
    require(len(variants) == len(names) and names == {k for k in summary if "adapter" in summary[k]},
            "Check experiment names")
    for row in variants:
        name = row["name"]
        result = score(predictions(f"results/{name}.jsonl", dev), dev)
        for key in ("accuracy", "valid_share", "name_accuracy", "missing", "duplicates", "extra_ids"):
            require(result[key] == summary[name][key], f"Wrong {key} for {name}")
        require(abs(result["accuracy"] - float(row["dev_accuracy"])) < 1e-8, f"Wrong dev score for {name}")
        if name not in ("base", "shots3"):
            run = training[summary[name]["adapter"]]
            for key in ("trainable_params", "train_minutes", "peak_memory_gb"):
                require(float(row[key]) == round(run[key], 4), f"Wrong {key} for {name}")
    print(f"Verified {len(variants)} experiments on {len(dev)} dev questions")
    test = read("data/test_inputs.jsonl")
    for path in ("test_answers_base.jsonl", "test_answers.jsonl"):
        rows = predictions(path, test)
        valid = sum(r["calls"] is not None for r in rows)
        require(valid/len(rows) == summary[path]["valid_share"], f"Wrong valid share for {path}")
        if path == "test_answers.jsonl":
            require(valid/len(rows) >= .95, "Too few valid calls")
        print(f"{path}  {valid}/{len(rows)} valid")
    if opt.weights:
        print("Release checksums verified")


if __name__ == "__main__":
    main()
