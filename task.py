"""Представление вызовов и построение отрицательных примеров из train."""
import json
import random

SYSTEM = (
    'Select the functions that directly satisfy the request. Return ONLY a JSON array '
    'of calls in the form [{"name":"function_name","arguments":{"parameter":"value"}}]. '
    'Use the exact names and parameter types. Omit unspecified optional arguments. '
    'If no listed function can do the task, return []. No explanation or markdown.'
)
SHOTS = ("tr_4298", "tr_2124", "tr_1839")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def without_tool(row):
    required = {call["name"] for call in row["answers"]}
    available = [t for t in row["tools"] if t["name"] not in required]
    if not available or len(available) == len(row["tools"]):
        raise ValueError(f"{row['id']} cannot be turned into a negative example")
    return dict(row, tools=available, answers=[])


def demonstrations(train):
    by_id = {row["id"]: row for row in train}
    first, second, third = (by_id[key] for key in SHOTS)
    return [first, without_tool(second), third]


def prompt(tokenizer, row, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for item in [*examples, row]:
        question = "Functions: " + compact(item["tools"]) + "\nRequest: " + item["query"]
        messages.append({"role": "user", "content": question})
        if item is not row:
            messages.append({"role": "assistant", "content": compact(item["answers"])})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def training_rows(train, count, seed):
    if not 1 <= count <= len(train):
        raise ValueError("Check the number of training examples")
    rng = random.Random(seed)
    selected = rng.sample(train, count)
    eligible = [i for i, row in enumerate(selected)
                if {t["name"] for t in row["tools"]} - {c["name"] for c in row["answers"]}]
    negatives = set(rng.sample(eligible, min(len(eligible), round(count * 0.20))))
    return [without_tool(row) if i in negatives else row for i, row in enumerate(selected)]


def invalid_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def parse(text):
    from score import norm_calls
    text = text.strip()
    if text.startswith("\x60\x60\x60") and text.endswith("\x60\x60\x60"):
        text = text[3:-3].removeprefix("json").strip()
    try:
        calls = json.loads(text, parse_constant=invalid_constant)
        compact(calls)  # Reject non-finite floats.
        return calls if norm_calls(calls) is not None else None
    except (ValueError, TypeError, RecursionError):
        return None


def signature(tool):
    params = ", ".join(f"{key}: {value['type']}" for key, value in tool["parameters"].items())
    return f"{tool['name']}({params}) - {tool['description']}"


def compact_prompt(tokenizer, row, hints=()):
    system = ('Return a JSON array of {"name":"function","arguments":{...}} calls. '
              'Match argument types, skip unspecified options. If no function fits, return [].')
    tools = "\n".join(signature(t) for t in row["tools"])
    body = f"Functions:\n{tools}\nRequest: {row['query']}"
    if hints:
        body = "Examples from other requests:\n" + "\n".join(hints) + "\n\n" + body
    messages = [{"role": "system", "content": system}, {"role": "user", "content": body}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def refine(first, second):
    """Use a complete second model response only if it preserves function multiplicities."""
    if not first or not second:
        return first
    if sorted(x["name"] for x in first) != sorted(x["name"] for x in second):
        return first
    return second


def complementary_rows(train, seed):
    """Teach all 1,000 previously removed targets, plus a disjoint set of new refusals."""
    previous = training_rows(train, len(train), seed)
    hidden = {x["id"] for x in previous if not x["answers"]}
    positives = [x for x in train if x["id"] in hidden]
    candidates = [x for x in train if x["id"] not in hidden and
                  {t["name"] for t in x["tools"]} - {c["name"] for c in x["answers"]}]
    removed = random.Random(seed+1).sample(candidates, len(positives)//4)
    return positives + [without_tool(x) for x in removed]
