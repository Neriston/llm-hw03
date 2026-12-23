"""Optional Apple Silicon backend. Convert a merged HF text model in memory, no quantization."""
import gc


def convert(torch_model):
    import mlx.core as mx
    from mlx_lm.models.qwen3_5 import Model, ModelArgs
    import torch

    # Load through AutoModelForCausalLM on both platforms. This keeps LoRA keys identical.
    config = torch_model.config.to_dict()
    model = Model(ModelArgs(model_type="qwen3_5", text_config=config))
    weights = {}
    for key, tensor in torch_model.state_dict().items():
        if key == "lm_head.weight":
            if not config["tie_word_embeddings"]:
                raise ValueError("This conversion expects Qwen3.5-0.8B with tied embeddings.")
            continue
        dtype = torch.float32 if tensor.ndim == 1 else torch.float16
        weights["language_model." + key] = mx.array(tensor.detach().to(dtype=dtype, device="cpu").numpy())
    weights = model.sanitize(weights)
    weights = [(k, v if k.endswith("A_log") else v.astype(mx.float16)) for k, v in weights.items()]
    model.load_weights(weights, strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def build(adapter):
    from engine import model_for_inference
    import mlx.core as mx
    mx.set_cache_limit(256 * 1024**2)
    model = convert(model_for_inference(adapter))
    gc.collect()
    mx.clear_cache()
    return model


def greedy(model, tok, prompts, max_tokens):
    from mlx_lm.generate import batch_generate
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    import mlx.core as mx
    encoded = tok(prompts, add_special_tokens=False)["input_ids"]
    # The system prompt and demonstrations are identical across each batch.
    # BatchGenerator copies these read-only prefix states into independent caches.
    from os.path import commonprefix
    common = commonprefix(encoded)[:-1]
    caches = None
    if len(common) >= 32 and len(encoded)>1:
        cache = model.make_cache()
        model(mx.array([common]), cache=cache)
        mx.eval([layer.state for layer in cache])
        caches = [cache] * len(encoded)
        encoded = [ids[len(common):] for ids in encoded]
    out = batch_generate(model, TokenizerWrapper(tok), encoded, max_tokens=max_tokens,
                         prompt_caches=caches,
                         return_token_ids=True, completion_batch_size=32, prefill_batch_size=4,
                         prefill_step_size=512)
    print(f"Metal: {out.stats.generation_tps:.0f} tokens/s, {mx.get_peak_memory()/2**30:.2f} GiB", flush=True)
    return tok.batch_decode(out.token_ids, skip_special_tokens=True)
