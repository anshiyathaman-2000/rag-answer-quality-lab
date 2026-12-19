# python ask.py "How long is paid parental leave?" [--generator claude]
import argparse
from rag import RAG

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--generator", default="extractive")
a = ap.parse_args()

out = RAG(generator=a.generator).answer(a.question)
print("ANSWER:", out["answer"])
for c, s in zip(out["contexts"], out["scores"]):
    print(f"  - [{c.doc_id}] ({s:.3f}) {c.text[:90]}...")
