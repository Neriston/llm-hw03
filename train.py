"""Supervised LoRA/DoRA. Only the assistant suffix, including EOS, contributes to CE."""
import argparse
import json
import math
import platform
import random
import resource
import time
from pathlib import Path

import torch
from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from transformers import get_cosine_schedule_with_warmup, set_seed

from engine import MODEL, REVISION, device, model_for_training, read, tokenizer, write
from task import complementary_rows, compact, compact_prompt, prompt, training_rows

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
        "in_proj_b", "in_proj_a", "out_proj"]
FULL = ATTN + ["gate_proj", "up_proj", "down_proj"]
VARIANTS = {
    "attn8": (8, ATTN, False),
    "attn16": (16, ATTN, False),
    "full16": (16, FULL, False),
    "dora16": (16, FULL, True),
}


def encode(tok, row, render=prompt):
    prefix = tok.encode(render(tok, row), add_special_tokens=False)
    suffix = tok.encode(compact(row["answers"]), add_special_tokens=False) + [tok.eos_token_id]
    return prefix + suffix, len(prefix)


def batch_loss(model, rows, pad_id, dev):
    # Right padding is causal. Avoid allocating B x prompt_length x 248320 logits.
    width = max(len(ids) for ids, _ in rows)
    inputs, positions, targets = [], [], []
    for i, (ids, start) in enumerate(rows):
        inputs.append(ids + [pad_id] * (width - len(ids)))
        positions.extend(i * width + j for j in range(start - 1, len(ids) - 1))
        targets.extend(ids[start:])
    base = model.get_base_model()
    hidden = base.model(input_ids=torch.tensor(inputs, device=dev), use_cache=False).last_hidden_state
    selected = hidden.flatten(0, 1).index_select(0, torch.tensor(positions, device=dev))
    logits = base.get_output_embeddings()(selected)
    return torch.nn.functional.cross_entropy(logits.float(), torch.tensor(targets, device=dev))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="full16")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8, choices=range(1, 25))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("adapters/final"))
    parser.add_argument("--compact", action="store_true", help="Use typed signatures without defaults")
    parser.add_argument("--nf4", action="store_true", help="Quantize frozen linear weights for QLoRA on GPU")
    parser.add_argument("--continue-from", type=Path, help="Full signatures adapter for complementary training")
    args = parser.parse_args()
    if args.batch_size < 1 or args.accum < 1:
        parser.error("Batch size and accumulation must be positive.")
    set_seed(args.seed)
    dev = device()
    tok = tokenizer()
    train = read("data/train.jsonl")
    parent = None
    if args.continue_from:
        parent = json.loads((args.continue_from/"metrics.json").read_text())
        if (parent.get("parent") or not parent["compact"] or parent["samples"] != len(train)
                or args.seed != parent["seed"] or parent["variant"] != "full16"):
            parser.error("Use a full signatures run and its original seed")
        args.compact, args.layers, args.variant = True, parent["layers"], "full16"
        rows = complementary_rows(train, args.seed)
    else:
        rows = training_rows(train, args.samples, args.seed)
    encoded = sorted([encode(tok, row, compact_prompt if args.compact else prompt) for row in rows], key=lambda item: len(item[0]))
    batches = [encoded[i:i+args.batch_size] for i in range(0, len(encoded), args.batch_size)]
    random.Random(args.seed).shuffle(batches)
    steps = math.ceil(len(batches) / args.accum)
    rank, targets, dora = VARIANTS[args.variant]
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2 * rank,
                        target_modules=targets, layers_to_transform=list(range(24-args.layers, 24)),
                        use_dora=dora, lora_dropout=0., bias="none")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if args.nf4:
        if dev!="cuda" or parent or dora:
            parser.error("--nf4 requires CUDA and a fresh LoRA run.")
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        from engine import SOURCE
        quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        base=AutoModelForCausalLM.from_pretrained(SOURCE,revision=REVISION,dtype=torch.float32,
                   quantization_config=quant,device_map={"":0})
        base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
    else:
        base = model_for_training()
    if dev=="cuda":
        set_seed(args.seed)
    model = (PeftModel.from_pretrained(base, args.continue_from, is_trainable=True)
             if parent else get_peft_model(base, config)).to(dev).train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all("lora_" in k for k, v in model.named_parameters() if v.requires_grad)
    nparams = sum(p.numel() for p in params)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    schedule = get_cosine_schedule_with_warmup(opt, max(1, round(steps * .08)), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda", init_scale=8)
    start = time.monotonic()
    history = []
    skipped=0
    for step, i in enumerate(range(0, len(batches), args.accum), start=1):
        block = batches[i:i+args.accum]
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.
        for batch in block:
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = batch_loss(model, batch, tok.pad_token_id, dev) / len(block)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is not finite at step {step}")
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            schedule.step()
        else:
            skipped+=1
        history.append(loss_sum)
        print(f"{step}/{steps}  loss={loss_sum:.4f}  {time.monotonic()-start:.1f}s", flush=True)
    elapsed = time.monotonic() - start
    if dev == "cuda":
        peak = torch.cuda.max_memory_allocated() / (1024**3)
        hardware = torch.cuda.get_device_name()
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**(3 if platform.system()=="Darwin" else 2))
        hardware = f"CPU, {torch.get_num_threads()} threads"
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REVISION
    model.save_pretrained(args.out, safe_serialization=True, save_embedding_layers=False)
    (args.out / "README.md").write_text(
        f"---\nbase_model: {MODEL}\nlibrary_name: peft\n---\n\n"
        f"PEFT adapter for {MODEL}. Load with AutoModelForCausalLM.\n")
    write(args.out / "metrics.json", dict(variant=args.variant, rank=rank, alpha=2*rank,
          layers=args.layers, trainable_params=nparams, train_minutes=elapsed/60+(parent["train_minutes"] if parent else 0),
          stage_minutes=elapsed/60, parent=args.continue_from.name if parent else None,
          peak_memory_gb=max(peak, parent["peak_memory_gb"] if parent else 0), stage_peak=peak,
          hardware=hardware, samples=len(rows), steps=steps, lr=args.lr, seed=args.seed,
          negatives=sum(not r["answers"] for r in rows), batch_size=args.batch_size, accum=args.accum,
          compact=args.compact, nf4=args.nf4, skipped_steps=skipped, losses=history))


if __name__ == "__main__":
    main()
