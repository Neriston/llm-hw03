"""Audit reranking on saved first and second pass predictions without loading Qwen."""
import json
from pathlib import Path

from engine import read
from grounding import Usage
from score import score


def main():
    rerank = Usage(read("data/train.jsonl"))
    dev = read("data/dev.jsonl")
    inputs = [dict(query=r["query"],tools=r["tools"]) for r in dev]
    for model in ("signatures","complement"):
        first = read(f"runs/{model}.jsonl")
        for mode in ("refine","focus","narrow"):
            second = read(f"runs/{model}_{mode}.jsonl")
            if not [x["id"] for x in first]==[x["id"] for x in second]==[x["id"] for x in dev]:
                raise ValueError("Check input order")
            output = [{"id":x["id"], "calls":rerank.choose(q,x["calls"],y["calls"])}
                      for q,x,y in zip(inputs,first,second,strict=True)]
            path = Path(f"runs/{model}_{mode}_checked.jsonl")
            path.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in output))
            print(path,score(output,dev)["accuracy"])

if __name__=="__main__":
    main()
