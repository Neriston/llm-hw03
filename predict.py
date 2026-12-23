from engine import predict, read
from task import compact, compact_prompt, demonstrations, parse, prompt, refine
from retrieval import ExampleIndex


def make_prompts(tokenizer, rows, shots=0, style="json", hints=False):
    train = read("data/train.jsonl") if shots or hints else []
    index = ExampleIndex(train) if hints else None
    examples = demonstrations(train) if shots else []
    result = []
    for row in rows:
        selected = index.find(row) if index else examples
        if style == "typed":
            extra = [x["query"] + "\n" + compact(x["answers"]) for x in selected]
            result.append(compact_prompt(tokenizer, row, extra))
        else:
            result.append(prompt(tokenizer, row, selected))
    return result


if __name__ == "__main__":
    predict(make_prompts, lambda text: {"calls": parse(text)}, limit=160, refine=refine)
