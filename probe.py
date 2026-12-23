"""Evaluate the second pass on an already computed first pass, for dev experiments."""
import argparse
import json
from pathlib import Path
from engine import read, tokenizer, model_for_inference, generate
from retrieval import ExampleIndex, focused_prompt
from task import compact_prompt, parse, refine
from score import score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--first", required=True)
    parser.add_argument("--mode", choices=["focus","narrow"], required=True)
    parser.add_argument("--backend", choices=["metal","torch"],default="torch")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    tok=tokenizer()
    rows=read("data/dev.jsonl")
    first=read(args.first)
    assert [r["id"] for r in rows]==[x["id"] for x in first]
    index=ExampleIndex(read("data/train.jsonl"))
    prompts={}
    for i,(r,p) in enumerate(zip(rows,first,strict=True)):
        if p["calls"]:
            q=focused_prompt(tok,r,p["calls"],index,args.mode)
            if q and q!=compact_prompt(tok,r):
                prompts[i]=q
    if args.backend=="metal":
        from metal import build, greedy as decode
        model=build(args.adapter)
        batch=160
    else:
        model=model_for_inference(args.adapter)
        decode=generate
        batch=12
    order=sorted(prompts,key=lambda j:len(prompts[j]))
    out=first.copy()
    for pos in range(0,len(order),batch):
        ids=order[pos:pos+batch]
        raw=decode(model,tok,[prompts[j] for j in ids],160)
        for j,t in zip(ids,raw,strict=True):
            out[j]={"id":rows[j]["id"],"calls":refine(first[j]["calls"],parse(t))}
    args.output.write_text("".join(json.dumps(p,ensure_ascii=False)+"\n" for p in out))
    result=score(out,rows)
    print(args.mode,args.adapter,len(order),result["accuracy"],result["by_group"],flush=True)

if __name__=="__main__":
    main()
