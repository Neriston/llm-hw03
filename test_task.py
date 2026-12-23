import json
import unittest
from task import compact, parse, training_rows, demonstrations
from score import norm_calls


class TestToolTask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open("data/train.jsonl") as stream:
            cls.train = [json.loads(line) for line in stream]

    def test_roundtrip(self):
        for row in self.train:
            self.assertEqual(parse(compact(row["answers"])), row["answers"])

    def test_negatives(self):
        selected = training_rows(self.train, 256, 42)
        self.assertEqual(selected, training_rows(self.train, 256, 42))
        source = {r["id"]:r for r in self.train}
        empty = [r for r in selected if not r["answers"]]
        self.assertEqual(len(empty), 51)
        for row in empty:
            self.assertTrue(row["tools"])
            self.assertFalse({t["name"] for t in row["tools"]} &
                             {t["name"] for t in source[row["id"]]["answers"]})
        self.assertEqual([len(x["answers"]) for x in demonstrations(self.train)], [1,0,2])

    def test_bad_output(self):
        for text in ("", "{}", "null", "skip", "[1]", '[{"name":"f","arguments":[]}]',
                     '[{"name":"f","arguments":{"x":NaN}}]'):
            self.assertIsNone(parse(text))
        self.assertEqual(parse("[]"), [])

    def test_types(self):
        def as_call(value):
            return norm_calls([{"name":"f", "arguments":{"x":value}}])
        self.assertNotEqual(as_call("5"), as_call(5))
        self.assertNotEqual(as_call(True), as_call(1))
        self.assertEqual(as_call(1.0), as_call(1))


class TestSignatures(unittest.TestCase):
    def test_signature(self):
        from task import signature
        tool = {"name":"f","description":"Test", "parameters":{
            "limit":{"type":"int","default":"123"}, "area":{"type":"str, optional"}}}
        self.assertEqual(signature(tool), "f(limit: int, area: str, optional) - Test")

    def test_retrieval_never_uses_target_labels(self):
        from retrieval import ExampleIndex
        with open("data/train.jsonl") as stream:
            train = [json.loads(line) for line in stream]
        index = ExampleIndex(train)
        with open("data/dev.jsonl") as stream:
            dev = [json.loads(line) for line in stream]
        seen = 0
        for item in dev:
            predicted = index.find(item)
            clean = dict(query=item["query"],tools=item["tools"])
            self.assertEqual(predicted, index.find(clean))
            self.assertTrue(all(x["id"].startswith("tr_") for x in predicted))
            self.assertLessEqual(len(predicted), 2)
            seen += bool(predicted)
        self.assertGreater(seen, 0)


class TestRefinement(unittest.TestCase):
    def test_decision_is_preserved(self):
        from task import refine
        a = [{"name":"f","arguments":{"q":"1"}}]
        b = [{"name":"f","arguments":{"q":1}}]
        self.assertIs(refine(a, b), b)
        self.assertIs(refine(a, b+b), a)
        self.assertIs(refine(a, [{"name":"g","arguments":{}}]), a)
        self.assertIs(refine(a, []), a)
        self.assertIs(refine(a, None), a)
        self.assertEqual(refine([], a), [])
        self.assertIsNone(refine(None, a))


class TestComplement(unittest.TestCase):
    def test_partition(self):
        from task import complementary_rows
        with open("data/train.jsonl") as stream:
            train=list(map(json.loads,stream))
        first=training_rows(train,len(train),42)
        second=complementary_rows(train,42)
        hidden={x["id"] for x in first if not x["answers"]}
        self.assertEqual(hidden,{x["id"] for x in second if x["answers"]})
        self.assertEqual(len(set(x["id"] for x in second)),1250)
        self.assertEqual(sum(not x["answers"] for x in second),250)


class TestRanking(unittest.TestCase):
    def test_select_whole_response(self):
        from grounding import Usage
        schema={"name":"example","parameters":{"s":{"type":"str"}}}
        row={"query":"Use 'Test 5'","tools":[schema]}
        a=[{"name":"example","arguments":{"s":"Test 5"}}]
        b=[{"name":"example","arguments":{"s":5}}]
        c=[{"name":"another","arguments":{"s":"Test 5"}}]
        index=Usage([])
        self.assertIs(index.choose(row,a,b),a)
        self.assertIs(index.choose(row,b,a),a)
        self.assertIs(index.choose(row,a,c),a)
        self.assertEqual(index.choose(row,[],a),[])

    def test_invalid_is_never_repaired(self):
        from grounding import Usage
        index=Usage([])
        row={"query":"q","tools":[]}
        self.assertIsNone(index.choose(row,None,[{"name":"f","arguments":{}}]))


class TestOptions(unittest.TestCase):
    def test_explicit_option(self):
        from options import select
        from grounding import Usage
        row=dict(query='Get distance in miles',tools=[dict(name='distance',parameters={
            'unit':dict(type='str',description="Choose 'mi' or 'km'.")})])
        a=[dict(name='distance',arguments={'unit':'km'})]
        b=[dict(name='distance',arguments={'unit':'mi'})]
        c=[dict(name='other',arguments={'unit':'mi'})]
        self.assertIs(select(row,a,b,Usage([])),b)
        self.assertIs(select(row,b,a,Usage([])),b)
        self.assertIs(select(row,a,c,Usage([])),a)
        self.assertIsNone(select(row,None,b,Usage([])))
        self.assertEqual(select(row,[],b,Usage([])),[])

    def test_documented_frequency(self):
        from options import support
        row=dict(query='Show weekly stats',tools=[dict(name='stats',parameters={
            'freq':dict(type='str',description="'M' for monthly or 'W' for weekly")})])
        self.assertEqual(support(row,[dict(name='stats',arguments={'freq':'W'})]),1)
        self.assertEqual(support(row,[dict(name='stats',arguments={'freq':'M'})]),0)
