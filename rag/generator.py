import collections
import math
from .text import tokenize

ABSTAIN = "I don't know based on the provided documents."


class ExtractiveGenerator:
    # no LLM: pick the retrieved sentences that cover the most question terms,
    # say "don't know" if even the best one covers less than min_coverage
    def __init__(self, chunks, min_coverage=0.5, max_sentences=2):
        df = collections.Counter(t for c in chunks for t in set(tokenize(c.index_text)))
        n = len(chunks)
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}
        self.min_coverage = min_coverage
        self.max_sentences = max_sentences

    def generate(self, question, chunks):
        q = set(tokenize(question))
        mass = sum(self.idf.get(t, 1.0) for t in q) or 1.0
        cands = []
        for rank, c in enumerate(chunks):
            title = set(tokenize(c.title))
            for s in c.sentences:
                words = set(tokenize(s)) | title
                cov = sum(self.idf.get(t, 1.0) for t in q if t in words) / mass
                cands.append((cov - 0.01 * rank, cov, s))
        cands.sort(key=lambda x: -x[0])
        if not cands or cands[0][1] < self.min_coverage:
            return None
        out = []
        for _, cov, s in cands:
            if cov >= self.min_coverage and s not in out:
                out.append(s)
            if len(out) == self.max_sentences:
                break
        return " ".join(out)


class ClaudeGenerator:
    # needs `pip install anthropic` and ANTHROPIC_API_KEY. not tested yet
    def __init__(self, model="claude-sonnet-5-5"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def generate(self, question, chunks):
        ctx = "\n\n".join(f"[{i+1}] ({c.title}) {c.text}" for i, c in enumerate(chunks))
        prompt = (f"Answer the question using ONLY the context. Keep it to 1-2 sentences. "
                  f"If the context doesn't have the answer, reply exactly: {ABSTAIN}\n\n"
                  f"Context:\n{ctx}\n\nQuestion: {question}")
        r = self.client.messages.create(model=self.model, max_tokens=300,
                                        messages=[{"role": "user", "content": prompt}])
        text = r.content[0].text.strip()
        return None if text.startswith("I don't know") else text
