"""Loading the text-only Qwen checkpoint and batched, resumable decoding."""
import argparse
import json
import os
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SOURCE = os.environ.get("QWEN_PATH", MODEL)


def read(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ids = [row["id"] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: empty data or repeated id")
    return rows


def write(path, obj):
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def tokenizer():
    tok = AutoTokenizer.from_pretrained(SOURCE, revision=REVISION, padding_side="left")
    tok.padding_side = "left"
    return tok


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_for_training():
    # Keep master weights in fp32, use AMP on T4.
    return AutoModelForCausalLM.from_pretrained(SOURCE, revision=REVISION, dtype=torch.float32)


def model_for_inference(adapter):
    model = model_for_training()
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    if device() == "cuda":
        model.half()
    return model.to(device()).eval()


@torch.inference_mode()
def generate(model, tok, prompts, max_tokens, k=1):
    batch = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
    params = dict(do_sample=False)
    if k > 1:
        params = dict(do_sample=True, num_return_sequences=k, temperature=0.8, top_p=0.95, top_k=0)
    out = model.generate(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                         max_new_tokens=max_tokens, pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id, use_cache=True, **params)
    return tok.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)


def predict(make_prompts, format_result, limit, refine):
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="none, adapter directory or Hub id")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--backend", choices=["torch", "metal"], default="torch")
    parser.add_argument("--resume", action="store_true", help="reuse a matching partial run")
    parser.add_argument("--style", choices=("json","typed"), help="Default: json for base, typed for final adapter")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--hints", action=argparse.BooleanOptionalAction, default=None,
                       help="Single pass with or without retrieved examples")
    modes.add_argument("--refine", action="store_true", help="Two passes with function agreement")
    modes.add_argument("--focus", choices=["focus", "narrow"], help="Refine only the functions selected on the first pass")
    parser.add_argument("--grounded", action=argparse.BooleanOptionalAction, default=None,
                        help="Check schema, literals and frequent parameters before accepting a revision")
    parser.add_argument("--options", action=argparse.BooleanOptionalAction, default=None,
                        help="Consult documented argument choices for the final adapter")
    parser.add_argument("--shots", type=int, choices=[0, 3], default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    set_seed(42)
    rows = read(args.input)
    tok = tokenizer()
    style = args.style or ("json" if args.adapter == "none" else "typed")
    focus = args.focus
    two_pass = bool(focus) or args.refine or (style == "typed" and args.hints is None and args.adapter != "none")
    check = args.grounded if args.grounded is not None else (two_pass and not args.refine and not focus)
    options = args.options if args.options is not None else (check and not args.refine and not focus)
    if options:
        if not check or focus:
            parser.error("--options requires grounded two-pass decoding without --focus")
        from options import select, option_prompt
        from retrieval import ExampleIndex
        option_index = ExampleIndex(read("data/train.jsonl"))
    if check and not two_pass:
        parser.error("--grounded requires two passes")
    if check:
        from grounding import Usage
        usage = Usage(read("data/train.jsonl"))
    if focus:
        from retrieval import ExampleIndex, focused_prompt
        index = ExampleIndex(read("data/train.jsonl"))
    if args.shots and (style != "json" or args.hints or two_pass):
        parser.error("--shots 3 uses the original JSON prompt without retrieval")
    prompts = make_prompts(tok, rows, args.shots, style, args.hints)
    second = ([None]*len(rows) if focus else make_prompts(tok, rows, 0, style, True)) if two_pass else None
    import hashlib
    run_id = hashlib.sha256(json.dumps([args.adapter, args.backend, limit, prompts, second, focus, check, options,
                                        [r["id"] for r in rows]]).encode()).hexdigest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temp = args.output.with_name(args.output.name + "." + run_id[:12] + ".partial")
    done = {}
    if args.resume and temp.exists() and temp.stat().st_size:
        done = {r["id"]: r for r in read(temp)}
    order = sorted((i for i in range(len(rows)) if rows[i]["id"] not in done),
                   key=lambda i: len(prompts[i]))
    if args.backend == "metal":
        from metal import build, greedy as decode
        model = build(args.adapter)
    else:
        model = model_for_inference(args.adapter)
        decode = generate
    start = time.monotonic()
    with temp.open("a" if args.resume else "w", encoding="utf-8") as f:
        for i in range(0, len(order), args.batch_size):
            ids = order[i:i+args.batch_size]
            texts = decode(model, tok, [prompts[j] for j in ids], limit)
            predictions = {j: format_result(t) for j,t in zip(ids, texts, strict=True)}
            if two_pass:
                if focus:
                    for j in ids:
                        if predictions[j]["calls"]:
                            second[j] = focused_prompt(tok, rows[j], predictions[j]["calls"], index, focus)
                retry = [j for j in ids if predictions[j]["calls"] and second[j] and second[j] != prompts[j]]
                if retry:
                    alternatives = decode(model, tok, [second[j] for j in retry], limit)
                    for j, text in zip(retry, alternatives, strict=True):
                        first, other = predictions[j]["calls"], format_result(text)["calls"]
                        predictions[j]["calls"] = (usage.choose(rows[j], first, other)
                                                   if check else refine(first, other))
                        if options:
                            chosen = predictions[j]["calls"]
                            for variant in (first,other):
                                chosen = select(rows[j],chosen,variant,usage)
                            predictions[j]["calls"] = chosen
                if options:
                    extra = {}
                    for j in ids:
                        if predictions[j]["calls"]:
                            p = option_prompt(tok,rows[j],predictions[j]["calls"],option_index)
                            if p:
                                extra[j] = p
                    if extra:
                        answers = decode(model, tok, list(extra.values()), limit)
                        for j,text in zip(extra,answers,strict=True):
                            predictions[j]["calls"] = select(rows[j],predictions[j]["calls"],
                                                             format_result(text)["calls"],usage)
            for j in ids:
                key = rows[j]["id"]
                done[key] = {"id": key, **predictions[j]}
                print(json.dumps(done[key], ensure_ascii=False, allow_nan=False), file=f)
            f.flush()
            print(f"{args.output} {len(done)}/{len(rows)}  {time.monotonic()-start:.1f}s", flush=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(done[row["id"]], ensure_ascii=False), file=f)
    temp.unlink()
