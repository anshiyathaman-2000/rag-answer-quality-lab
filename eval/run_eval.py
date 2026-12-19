# usage: python eval/run_eval.py [--generator claude]
import argparse, csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag import RAG
from rag.text import normalize
from eval.judge import faithfulness
from eval import judge_selftest

QS = [json.loads(l) for l in open(ROOT / "data/questions.jsonl")]
DOCS = str(ROOT / "data/docs")
pct = lambda x: f"{100*x:.0f}%"


def retrieval_metrics(rag):
    ans = [q for q in QS if not q["unanswerable"]]
    hit = {1: 0, 3: 0, 5: 0}; rr = 0.0
    for q in ans:
        res = rag.retrieve(q["question"], 10)
        gold = set(q["gold_docs"])
        for k in hit:
            hit[k] += gold <= {c.doc_id for c, _ in res[:k]}
        rr += next((1 / (r + 1) for r, (c, _) in enumerate(res) if c.doc_id in gold), 0.0)
    n = len(ans)
    return {f"hit@{k}": v / n for k, v in hit.items()} | {"mrr": rr / n}


def end_to_end(rag):
    rows = []
    for q in QS:
        out = rag.answer(q["question"])
        gold = set(q["gold_docs"])
        retrieved = {c.doc_id for c in out["contexts"]}
        correct = (not out["abstained"]) and all(normalize(g) in normalize(out["answer"]) for g in q["answer_must_include"])
        faith = None if out["abstained"] else faithfulness(out["answer"], out["contexts"])
        if q["unanswerable"]:
            status = "ok_abstain" if out["abstained"] else "FAIL_hallucinated_answer"
        elif out["abstained"]:
            status = "FAIL_false_abstain" if gold <= retrieved else "FAIL_retrieval_miss"
        elif correct:
            status = "ok"
        else:
            status = "FAIL_retrieval_miss" if not gold <= retrieved else "FAIL_wrong_or_incomplete_answer"
        rows.append(dict(id=q["id"], question=q["question"], unanswerable=q["unanswerable"], gold_docs="|".join(q["gold_docs"]),
                         retrieved_docs="|".join(c.doc_id for c in out["contexts"]), answer=out["answer"],
                         abstained=out["abstained"], correct=correct, faithfulness=faith, status=status))
    ans = [r for r in rows if not r["unanswerable"]]; un = [r for r in rows if r["unanswerable"]]
    given = [r for r in rows if r["faithfulness"] is not None]
    summ = {"answer_correctness": sum(r["correct"] for r in ans) / len(ans),
            "faithfulness": sum(r["faithfulness"] for r in given) / max(1, len(given)),
            "abstain_on_unanswerable": sum(r["abstained"] for r in un) / len(un),
            "false_abstain_rate": sum(r["abstained"] for r in ans) / len(ans)}
    return summ, rows


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="extractive", choices=["extractive", "claude"])
    ap.add_argument("--retriever", default="hybrid"); ap.add_argument("--chunk-size", type=int, default=60)
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--min-coverage", type=float, default=0.5)
    a = ap.parse_args()
    md, js = [], {}

    # retrieval grid
    grid = []
    for r in ["tfidf", "bm25", "lsa", "hybrid"]:
        for cs in [30, 60, 120]:
            m = retrieval_metrics(RAG(DOCS, r, cs))
            grid.append([r, cs, pct(m["hit@1"]), pct(m["hit@3"]), pct(m["hit@5"]), f"{m['mrr']:.2f}"])
            js[f"retrieval/{r}/{cs}"] = m
    md += ["## 1. Retrieval hit-rate (39 answerable questions; hit@k = all gold docs in top-k chunks)", "",
           table(["retriever", "chunk words", "hit@1", "hit@3", "hit@5", "MRR"], grid), ""]

    # end to end with the chosen config
    rag = RAG(DOCS, a.retriever, a.chunk_size, a.k, a.generator, a.min_coverage)
    summ, rows = end_to_end(rag)
    js["end_to_end"] = summ
    md += [f"## 2. End-to-end ({a.generator} generator, {a.retriever}, chunk={a.chunk_size}, k={a.k}, min_coverage={a.min_coverage})", "",
           table(["metric", "value"], [[k, pct(v)] for k, v in summ.items()]), ""]
    fails = {}
    for r in rows:
        fails.setdefault(r["status"], []).append(r["id"])
    md += ["Outcome breakdown:", "", table(["status", "count", "question ids"], [[s, len(i), ", ".join(i)] for s, i in sorted(fails.items())]), ""]

    # threshold sweep (extractive only)
    if a.generator == "extractive":
        sw = []
        for t in [0.0, 0.3, 0.5, 0.7, 0.9]:
            s, _ = end_to_end(RAG(DOCS, a.retriever, a.chunk_size, a.k, "extractive", t))
            sw.append([t, pct(s["answer_correctness"]), pct(s["abstain_on_unanswerable"]), pct(s["false_abstain_rate"]), pct(s["faithfulness"])])
        md += ["## 3. Abstention-threshold sweep (note: tuned on the same 45 questions, so treat as illustrative)", "",
               table(["min_coverage", "correct", "abstains on unanswerable", "false abstain", "faithfulness"], sw), ""]

    # judge self test
    st = judge_selftest.run(DOCS, str(ROOT / "data/questions.jsonl"))
    md += ["## 4. Faithfulness-judge self-test (known-answer cases; % judged correctly)", "",
           table(["case", "judged correctly", "rate"], [[k, f"{x}/{n}", pct(x / n)] for k, (x, n) in st.items()]), ""]
    js["judge_selftest"] = st

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/results.md").write_text("# Results\n\n" + "\n".join(md))
    (ROOT / "results/results.json").write_text(json.dumps(js, indent=2))
    with open(ROOT / "results/per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
