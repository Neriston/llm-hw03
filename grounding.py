"""Rerank whole generated calls using the provided schema and literal evidence."""
import re
from task import compact, refine


def fits(value, tag):
    kind = tag.split(",")[0].strip().lower()
    if kind == "str":
        return isinstance(value, str)
    if kind == "int":
        return type(value) is int or (type(value) is float and value.is_integer())
    if kind in {"number","float"}:
        return type(value) in (float,int)
    if kind == "bool":
        return type(value) is bool
    if kind.startswith(("list", "tuple")):
        return type(value) is list
    if kind.startswith("dict"):
        return type(value) is dict
    return True


def layout(arguments):
    return tuple(sorted((k,type(v).__name__) for k,v in arguments.items()))


class Usage:
    """Compare support for complete parameter sets at identical API signatures."""
    def __init__(self,train):
        from collections import Counter, defaultdict
        from retrieval import key
        self.shapes=defaultdict(Counter)
        for r in train:
            by_name={t["name"]:key(t) for t in r["tools"]}
            for c in r["answers"]:
                if c["name"] in by_name:
                    self.shapes[by_name[c["name"]]][layout(c["arguments"])]+=1

    def quality(self, row, calls):
        from retrieval import key
        schemas = {t["name"]:t for t in row["tools"]}
        query = row["query"]
        invalid = 0
        literals = 0
        hints = 0
        for c in calls:
            tool = schemas.get(c["name"])
            if tool is None:
                continue
            spec = tool["parameters"]
            counts = self.shapes[key(tool)]
            for k,v in c.get("arguments",{}).items():
                if k not in spec or not fits(v,spec[k]["type"]):
                    invalid += 1
                    continue
                if isinstance(v,(list,dict)) and compact(v) in re.sub(r"\s+","",query):
                    literals += 1
                if isinstance(v,str) and len(v)>1 and v in query:
                    if re.search(r"\d",v) or " " in v or "'"+v+"'" in query or '"'+v+'"' in query:
                        literals += 1
                    elif re.search(r"\b"+re.escape(k)+r"\b",query,re.I):
                        hints += 1
                # Give credit for frequently used fields, estimated only on train.
                if sum(counts.values()) >= 4:
                    hits = sum(n for fields,n in counts.items() if (k,type(v).__name__) in fields)
                    hints += int(hits >= .75*sum(counts.values()))
        return -invalid, literals, hints

    def choose(self, row, first, second):
        candidate = refine(first,second)
        if candidate is first or candidate == first:
            return first
        if self.quality(row,first) > self.quality(row,candidate):
            return first
        return candidate
