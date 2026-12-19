# sanity check for the judge: feed it sentences where we already know the right verdict
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.chunking import load_docs, chunk_docs
from rag.text import normalize, split_sentences, tokenize, is_number
from eval.judge import sentence_supported


def bump(s):
    return re.sub(r"\d+(?:\.\d+)?", lambda m: str(int(float(m.group())) + 7), s)


def negate(s):
    return re.sub(r"\b(is|are|must|can)\b", r"\1 not", s, count=1)


def run(docs_dir="data/docs", qpath="data/questions.jsonl"):
    docs = load_docs(docs_dir)
    chunks = chunk_docs(docs, 60)
    ids = sorted(docs)
    by_doc = {d: [c for c in chunks if c.doc_id == d] for d in ids}
    qs = [json.loads(l) for l in open(qpath)]
    # every list holds True when the judge got that case right
    res = {"faithful (should pass)": [], "number corrupted (should fail)": [],
           "from wrong document (should fail)": [], "negated (should fail)": []}
    for q in qs:
        if q["unanswerable"] or len(q["gold_docs"]) != 1:
            continue
        d = q["gold_docs"][0]
        sent = next((s for s in split_sentences(docs[d][1])
                     if any(normalize(g) in normalize(s) for g in q["answer_must_include"])), None)
        if not sent:
            continue
        ctx = by_doc[d]
        other = ids[(ids.index(d) + 1) % len(ids)]
        wrong = split_sentences(docs[other][1])[0]
        res["faithful (should pass)"].append(sentence_supported(sent, ctx))
        if any(is_number(t) for t in tokenize(sent)):
            res["number corrupted (should fail)"].append(not sentence_supported(bump(sent), ctx))
        res["from wrong document (should fail)"].append(not sentence_supported(wrong, ctx))
        if negate(sent) != sent:
            res["negated (should fail)"].append(not sentence_supported(negate(sent), ctx))
    return {k: (sum(v), len(v)) for k, v in res.items()}


if __name__ == "__main__":
    for k, (a, n) in run().items():
        print(f"{k:38s} {a}/{n} = {a/n:.0%}")
