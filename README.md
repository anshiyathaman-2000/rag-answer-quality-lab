# RAG Answer Quality Lab

A small retrieval-augmented Q&A system over **26 documents** (a fictional company handbook + product docs for
"Tessel Robotics"), plus an **evaluation harness** that measures retrieval hit-rate, answer correctness,
answer **faithfulness**, and abstention behaviour. The harness runs fully offline in ~10 seconds, with no API key.

The corpus is fictional on purpose: an LLM can't answer from memorised knowledge, so any correct answer must come from retrieval.

## Run it

```bash
git clone <your-repo-url> && cd rag-answer-quality-lab
pip install -r requirements.txt
python ask.py "How long is paid parental leave for a secondary caregiver?"
python eval/run_eval.py          # writes results/results.md, results.json, per_question.csv
python eval/judge_selftest.py    # sanity-checks the faithfulness judge itself
pytest -q
```

Optional LLM generator: `pip install anthropic`, set `ANTHROPIC_API_KEY`, then add `--generator claude` to `ask.py` or
`run_eval.py`. (Implemented but **not run** for the results below; there was no API key in the build environment.)

## Layout

| path | what |
|---|---|
| `data/docs/` | 26 markdown documents (~80 words each, dense with specific facts, several deliberately confusable pairs such as T1/T2 specs, PTO/sick/parental leave, API tiers/support tiers) |
| `data/questions.jsonl` | 45 questions: 33 single-fact, 6 multi-fact/multi-hop, 6 unanswerable. Each has gold docs + required answer strings |
| `rag/` | sentence-aligned chunking, 4 retrievers (TF-IDF, BM25, LSA, BM25+LSA hybrid via RRF), extractive and Claude generators |
| `eval/run_eval.py` | the harness; `judge.py` is the faithfulness judge; `judge_selftest.py` validates it |
| `results/` | generated tables and per-question outcomes |
| `WRITEUP.md` | one-page analysis of what failed and why |

## Metrics

- **Retrieval hit@k**: fraction of answerable questions whose *all* gold docs appear in the top-k chunks. Also MRR.
- **Answer correctness**: answer contains every required gold string (after lowercasing and removing thousands separators).
- **Faithfulness**: share of answer sentences supported by a single retrieved chunk (≥75% content-token overlap and every number present). Lexical and deterministic. Validated with a known-answer self-test.
- **Abstention**: correct "I don't know" rate on unanswerable questions, and false-abstain rate on answerable ones.

## Results (default config: hybrid retriever, 60-word chunks, k=3, extractive generator)

| metric | value |
|---|---|
| Retrieval hit@1 / hit@3 / hit@5 | 92% / 97% / 100% |
| Answer correctness (39 answerable) | 90% |
| Faithfulness (of non-abstained answers) | 100% |
| Abstains correctly on unanswerable (6) | 67% |
| False-abstain rate on answerable | 8% |

Full retrieval grid (4 retrievers × 3 chunk sizes), the abstention-threshold sweep, and the judge self-test are in
[`results/results.md`](results/results.md). Read [`WRITEUP.md`](WRITEUP.md) before trusting any number above.

## Honest limitations

- **Small, self-authored eval set (45 questions).** One question is 2.2 points; differences of a few points between retrievers are noise.
- **Retrieval saturates** on 26 short docs, so the grid can't separate retrievers well. A realistic test needs a larger, messier corpus.
- **Faithfulness is 100% by construction** for the extractive generator (it copies sentences). The number only becomes informative with an abstractive generator; the judge is built and self-tested for that, but the LLM run is untested here.
- The abstention threshold was swept on the same questions it is evaluated on.
