"""Find short usage examples in train by function signature and query similarity."""
from collections import Counter, defaultdict
from math import log, sqrt
import re

from task import compact


def terms(text):
    return set(re.findall(r"[a-z]+|[0-9]+", text.lower()))


def key(tool):
    return (tool["name"], tuple(sorted(tool["parameters"])))


class ExampleIndex:
    def __init__(self, train):
        freq = Counter()
        self.by_tool = defaultdict(list)
        for row in train:
            words = terms(row["query"])
            freq.update(words)
            tools = {t["name"]: key(t) for t in row["tools"]}
            targets = {c["name"] for c in row["answers"]}
            if len(targets) != 1:
                continue
            name = next(iter(targets))
            if name in tools and len(row["query"]) + len(compact(row["answers"])) <= 550:
                self.by_tool[tools[name]].append((words, row))
        self.idf = {w: log((len(train)+1)/(n+1)) for w, n in freq.items()}

    def find(self, row, count=2):
        query = terms(row["query"])
        matches = []
        for tool in row["tools"]:
            for words, example in self.by_tool.get(key(tool), ()):
                if example["query"] == row["query"]:
                    continue
                common = sorted(query & words)
                value = sum(self.idf[w]**2 for w in common)
                size = sum(self.idf[w]**2 for w in sorted(words))
                sim = value / sqrt(max(1, size))
                if sim > 1:
                    matches.append((-sim, example["id"], example))
        # Rerank only by query and schema. Never read an answer from the target row.
        return [r for _, _, r in sorted(matches, key=lambda x: x[:2])[:count]]


def focused_prompt(tok, row, calls, index, mode="focus"):
    """Build the argument prompt from the proposed API names and input schemas."""
    from task import compact_prompt
    counts = Counter(c["name"] for c in calls)
    tools = [t for t in row["tools"] if t["name"] in counts]
    if not tools:
        return None
    exemplars = []
    docs = []
    for t in tools:
        matches = index.find({"query":row["query"],"tools":[t]}, count=4)
        matches.sort(key=lambda r: abs(len(r["answers"]) - counts[t["name"]]))
        for x in matches[:(2 if len(tools)==1 else 1)]:
            exemplars.append(x["query"] + "\n" + compact(x["answers"]))
        notes = []
        for name, spec in t["parameters"].items():
            text = spec.get("description", "")
            text = re.split(r"\bdefaults?\b", text, flags=re.I)[0].strip()
            if text:
                notes.append(name + ": " + text[:128])
        if mode == "focus" and notes:
            t = {**t, "description": t["description"]+"\n"+"\n".join(notes)}
        docs.append(t)
    return compact_prompt(tok, dict(query=row["query"],tools=docs), exemplars)
