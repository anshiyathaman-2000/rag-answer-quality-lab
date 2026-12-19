# What failed and why

**Setup.** 26 fictional docs, 45 questions (39 answerable, 6 unanswerable), BM25+LSA hybrid retrieval, an extractive generator, and a lexical faithfulness judge. Results: hit@3 97%, correctness 90%, faithfulness 100%, correct abstention 67%. Retrieval was not the bottleneck; abstention, multi-fact questions and the faithfulness metric were.

## 1. Unanswerable questions got confident answers (u04, u05)
"What is the T1's top speed?" returned battery sentences; "vacation days in Germany?" returned the generic PTO policy. The right *topic* was retrieved, but it had no answer, and the lexical coverage check let it through. Relevance is not answerability. Raising the threshold to 0.7 abstains on all unanswerable questions but also wrongly refuses 33% of answerable ones, so no single cutoff works. The fix is a real answerability check (LLM or NLI).

## 2. Vocabulary mismatch (q06, q34)
"Above what *amount*..." vs the doc's "over $25" caused a false "I don't know". "How much more does the T2 *cost*..." vs "retails for" caused a retrieval miss. LSA on 26 tiny docs learns almost no synonyms. Real embeddings would probably help, but I couldn't download a model here, so that is a hypothesis, not a result.

## 3. Multi-fact questions (q34, q35, q37)
The generator scores one sentence at a time. q35 (IP67 rating *and* runtime) needs two sentences, so no single one covered enough and it abstained with the right doc at rank 1. q37 returned an irrelevant second sentence because the question says "paid" and the doc says "stipend". q34 also needs arithmetic, which an extractive generator can't do.

## 4. Faithfulness and its blind spot
100% faithfulness is true by construction, since the generator copies sentences. It also says nothing about u04/u05, which are faithful to their context yet answer the wrong question. Faithfulness and correctness are separate axes. In a known-answer self-test the judge accepted 100% of true sentences and caught 94% of number changes and 100% of wrong-document sentences, but **0% of negations**. The two number misses were coincidences (10 and 2026 appear elsewhere in the chunk). A lexical judge is a smoke test, not a safety net.

## Next steps
1. Add an answerability classifier and test it on far more than 6 unanswerable questions.
2. Use dense embeddings on a larger, noisier corpus; retrieval saturates here (100% hit@5).
3. Run the Claude generator, where hallucination is actually possible, and compare it to this baseline.
4. Split dev/test so the threshold isn't tuned on the data it is scored on.
