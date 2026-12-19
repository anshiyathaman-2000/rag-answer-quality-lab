from dataclasses import dataclass, field
from pathlib import Path
from .text import split_sentences


@dataclass
class Chunk:
    doc_id: str
    idx: int
    title: str
    text: str
    sentences: list = field(default_factory=list)

    @property
    def index_text(self):
        # prepend the title, otherwise "It covers 1,200 m2" has no idea it's the T2
        return f"{self.title}. {self.text}"


def load_docs(docs_dir):
    out = {}
    for p in sorted(Path(docs_dir).glob("*.md")):
        lines = p.read_text().strip().splitlines()
        title = lines[0].lstrip("# ").strip()
        out[p.stem] = (title, " ".join(l.strip() for l in lines[1:] if l.strip()))
    return out


def chunk_docs(docs, size=60, overlap=1):
    chunks = []
    for doc_id, (title, body) in docs.items():
        sents = split_sentences(body)
        i, ci = 0, 0
        while i < len(sents):
            cur, words, j = [], 0, i
            while j < len(sents) and (not cur or words + len(sents[j].split()) <= size):
                cur.append(sents[j])
                words += len(sents[j].split())
                j += 1
            chunks.append(Chunk(doc_id, ci, title, " ".join(cur), cur))
            ci += 1
            if j >= len(sents):
                break
            i = max(j - overlap, i + 1)
    return chunks
