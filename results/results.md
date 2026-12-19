# Results

## 1. Retrieval hit-rate (39 answerable questions; hit@k = all gold docs in top-k chunks)

| retriever | chunk words | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| tfidf | 30 | 95% | 97% | 100% | 1.00 |
| tfidf | 60 | 92% | 100% | 100% | 0.97 |
| tfidf | 120 | 92% | 100% | 100% | 0.97 |
| bm25 | 30 | 95% | 97% | 97% | 0.98 |
| bm25 | 60 | 92% | 97% | 97% | 0.97 |
| bm25 | 120 | 92% | 97% | 97% | 0.97 |
| lsa | 30 | 95% | 100% | 100% | 1.00 |
| lsa | 60 | 92% | 100% | 100% | 0.97 |
| lsa | 120 | 92% | 100% | 100% | 0.99 |
| hybrid | 30 | 95% | 97% | 100% | 0.99 |
| hybrid | 60 | 92% | 97% | 100% | 0.97 |
| hybrid | 120 | 92% | 97% | 100% | 0.97 |

## 2. End-to-end (extractive generator, hybrid, chunk=60, k=3, min_coverage=0.5)

| metric | value |
|---|---|
| answer_correctness | 90% |
| faithfulness | 100% |
| abstain_on_unanswerable | 67% |
| false_abstain_rate | 8% |

Outcome breakdown:

| status | count | question ids |
|---|---|---|
| FAIL_false_abstain | 2 | q06, q35 |
| FAIL_hallucinated_answer | 2 | u04, u05 |
| FAIL_retrieval_miss | 1 | q34 |
| FAIL_wrong_or_incomplete_answer | 1 | q37 |
| ok | 35 | q01, q02, q03, q04, q05, q07, q08, q09, q10, q11, q12, q13, q14, q15, q16, q17, q18, q19, q20, q21, q22, q23, q24, q25, q26, q27, q28, q29, q30, q31, q32, q33, q36, q38, q39 |
| ok_abstain | 4 | u01, u02, u03, u06 |

## 3. Abstention-threshold sweep (note: tuned on the same 45 questions, so treat as illustrative)

| min_coverage | correct | abstains on unanswerable | false abstain | faithfulness |
|---|---|---|---|---|
| 0.0 | 95% | 0% | 0% | 100% |
| 0.3 | 92% | 33% | 5% | 100% |
| 0.5 | 90% | 67% | 8% | 100% |
| 0.7 | 67% | 100% | 33% | 100% |
| 0.9 | 54% | 100% | 46% | 100% |

## 4. Faithfulness-judge self-test (known-answer cases; % judged correctly)

| case | judged correctly | rate |
|---|---|---|
| faithful (should pass) | 37/37 | 100% |
| number corrupted (should fail) | 30/32 | 94% |
| from wrong document (should fail) | 37/37 | 100% |
| negated (should fail) | 0/17 | 0% |
