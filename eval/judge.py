from rag.text import tokenize, split_sentences, is_number


def sentence_supported(sentence, chunks, thr=0.75):
    # supported = one chunk has >= thr of the sentence's tokens AND all its numbers
    toks = set(tokenize(sentence))
    if not toks:
        return True
    nums = {t for t in toks if is_number(t)}
    for c in chunks:
        ctx = set(tokenize(c.index_text))
        if nums <= ctx and len(toks & ctx) / len(toks) >= thr:
            return True
    return False


def faithfulness(answer, chunks, thr=0.75):
    sents = split_sentences(answer)
    if not sents:
        return None
    return sum(sentence_supported(s, chunks, thr) for s in sents) / len(sents)
