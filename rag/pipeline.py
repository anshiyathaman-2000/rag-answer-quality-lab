from .chunking import load_docs, chunk_docs
from .retrievers import RETRIEVERS, search
from .generator import ExtractiveGenerator, ClaudeGenerator, ABSTAIN


class RAG:
    def __init__(self, docs_dir="data/docs", retriever="hybrid", chunk_size=60, k=3,
                 generator="extractive", min_coverage=0.5):
        self.docs = load_docs(docs_dir)
        self.chunks = chunk_docs(self.docs, size=chunk_size)
        self.retriever = RETRIEVERS[retriever]([c.index_text for c in self.chunks])
        self.k = k
        self.gen = (ClaudeGenerator() if generator == "claude"
                    else ExtractiveGenerator(self.chunks, min_coverage=min_coverage))

    def retrieve(self, question, k=None):
        return [(self.chunks[i], s) for i, s in search(self.retriever, question, k or self.k)]

    def answer(self, question):
        hits = self.retrieve(question)
        ans = self.gen.generate(question, [c for c, _ in hits])
        return dict(question=question, answer=ans or ABSTAIN, abstained=ans is None,
                    contexts=[c for c, _ in hits], scores=[s for _, s in hits])
