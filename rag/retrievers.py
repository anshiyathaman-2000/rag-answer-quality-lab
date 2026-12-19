import collections
import math
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2norm
from .text import tokenize


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [tokenize(t) for t in texts]
        self.N = len(self.docs)
        self.avgdl = sum(map(len, self.docs)) / self.N
        self.k1, self.b = k1, b
        df = collections.Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + .5) / (n + .5)) for t, n in df.items()}
        self.tf = [collections.Counter(d) for d in self.docs]

    def scores(self, query):
        s = np.zeros(self.N)
        qt = tokenize(query)
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            for t in qt:
                f = tf.get(t, 0)
                if f:
                    norm = 1 - self.b + self.b * len(d) / self.avgdl
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * norm)
        return s


class TfidfRetriever:
    def __init__(self, texts):
        self.vec = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        self.X = self.vec.fit_transform(texts)

    def scores(self, query):
        return (self.X @ self.vec.transform([query]).T).toarray().ravel()


class LSARetriever:
    # cheap stand-in for embeddings (no model download needed)
    def __init__(self, texts, dims=40):
        self.vec = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        X = self.vec.fit_transform(texts)
        n = min(dims, X.shape[1] - 1, X.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=n, random_state=0)
        self.Z = l2norm(self.svd.fit_transform(X))

    def scores(self, query):
        q = l2norm(self.svd.transform(self.vec.transform([query])))
        return (self.Z @ q.T).ravel()


class Hybrid:
    # reciprocal rank fusion of bm25 + lsa
    def __init__(self, texts, rrf_k=60):
        self.parts = [BM25(texts), LSARetriever(texts)]
        self.rrf_k = rrf_k

    def scores(self, query):
        total = 0
        for p in self.parts:
            ranks = np.argsort(np.argsort(-p.scores(query)))
            total = total + 1.0 / (self.rrf_k + ranks + 1)
        return total


RETRIEVERS = {"tfidf": TfidfRetriever, "bm25": BM25, "lsa": LSARetriever, "hybrid": Hybrid}


def search(retriever, query, k):
    s = retriever.scores(query)
    idx = np.argsort(-s, kind="stable")[:k]
    return [(int(i), float(s[i])) for i in idx]
