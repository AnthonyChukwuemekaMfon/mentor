"""Finding the right passages: BM25 + TF-IDF fused with reciprocal-rank fusion. Works offline, no model download.

Also gives a support estimate (does the material actually cover this question?), which is what lets the tutor say
"that is not in your materials" instead of making something up."""
import math
import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .ingest import Chunk

STOP = set("""a an the and or but if then than so of to in on at by for with from as is are was were be been being am do does did
doing have has had having it its this that these those i you he she we they me my your his her our their them what which who whom
whose when where why how can could should would will shall may might must not no nor too very just also about into over under
again further once here there all any both each few more most other some such only own same s t don now explain tell give show me
please define describe meaning mean means example examples difference between calculate compute work works used use using called find get make made let step steps""".split())

_IRREG = {"data": "data", "analyses": "analysis", "ties": "tie"}


def stem(w: str) -> str:
    if w in _IRREG:
        return _IRREG[w]
    for suf, rep, minlen in (("ization", "ize", 7), ("isation", "ise", 7), ("ational", "ate", 8), ("ies", "y", 4),
                             ("sses", "ss", 5), ("ing", "", 5), ("edly", "", 6), ("ed", "", 4), ("ly", "", 5), ("es", "", 5),
                             ("s", "", 4)):
        if w.endswith(suf) and len(w) >= minlen:
            w = w[: len(w) - len(suf)] + rep
            break
    return w


def tokens(text: str, keep_stop: bool = False) -> list:
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return [stem(w) for w in words if keep_stop or (w not in STOP and len(w) > 1)]


def _analyzer(text: str) -> list:
    t = tokens(text)
    return t + [f"{a}_{b}" for a, b in zip(t, t[1:])]


@dataclass
class Hit:
    chunk: Chunk
    score: float          # fused rank score
    bm25: float
    cosine: float


class Index:
    K1, B = 1.5, 0.75

    def __init__(self):
        self.chunks: list = []
        self._built = False
        self.embedder = None          # optional tutor.embed.GeminiEmbedder
        self.dense_state = "off"      # off | on | failed

    def add(self, chunks: list) -> None:
        self.chunks += chunks
        self._built = False
        self._dense_n = -1

    def remove_doc(self, doc: str) -> None:
        self.chunks = [c for c in self.chunks if c.doc != doc]
        self._built = False
        self._dense_n = -1

    def docs(self) -> list:
        return list(dict.fromkeys(c.doc for c in self.chunks))

    def _build(self) -> None:
        texts = [f"{c.heading} {c.heading} {c.text}" for c in self.chunks]      # headings count double: they name the topic
        self.cv = CountVectorizer(analyzer=tokens)
        tf = self.cv.fit_transform(texts).tocsc().astype(np.float32)
        n = tf.shape[0]
        df = np.asarray((tf > 0).sum(0)).ravel()
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.dl = np.asarray(tf.sum(1)).ravel()
        self.avgdl = max(float(self.dl.mean()), 1.0)
        self.tf = tf
        self.tv = TfidfVectorizer(analyzer=_analyzer, sublinear_tf=True)
        self.mat = self.tv.fit_transform(texts)
        self._built = True

    def _bm25(self, q: list) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        vocab = self.cv.vocabulary_
        for term in set(q):
            j = vocab.get(term)
            if j is None:
                continue
            col = self.tf[:, j]
            rows, vals = col.indices, col.data
            denom = vals + self.K1 * (1 - self.B + self.B * self.dl[rows] / self.avgdl)
            scores[rows] += self.idf[j] * vals * (self.K1 + 1) / denom
        return scores

    def _dense(self, query: str):
        """Cosine similarity of every passage to the question by meaning, or None (no embedder, or it failed: keyword search carries on)."""
        if self.embedder is None or self.dense_state == "failed":
            return None
        try:
            if getattr(self, "_dense_n", -1) != len(self.chunks) or getattr(self, "_dense_for", None) is not self.embedder:
                self._dm = self.embedder.docs([f"{c.heading}\n{c.text}" for c in self.chunks])
                self._dense_n, self._dense_for = len(self.chunks), self.embedder
            sims = self._dm @ self.embedder.query(query)
            self.dense_state = "on"
            sims = np.where(sims > 0.35, sims, 0.0)                  # ignore weak semantic matches so noise cannot enter the ranking
            return sims if sims.max() > 0 else None
        except Exception as e:                                       # offline, bad key, quota: fall back quietly
            self.dense_state = "failed"
            self.embedder.error = str(e)[:120]
            return None

    def search(self, query: str, k: int = 5, docs: list | None = None) -> list:
        if not self.chunks:
            return []
        if not self._built:
            self._build()
        q = tokens(query)
        if not q:
            return []
        bm = self._bm25(q)
        cos = (self.mat @ self.tv.transform([query]).T).toarray().ravel()
        allowed = np.array([docs is None or c.doc in docs for c in self.chunks])
        bm_rank = np.argsort(-bm)
        cos_rank = np.argsort(-cos)
        lists = [(bm_rank, bm), (cos_rank, cos)]
        dense = self._dense(query)
        if dense is not None:
            lists.append((np.argsort(-dense), dense))
        rrf = np.zeros(len(self.chunks))
        for ranks, scores in lists:
            for r, i in enumerate(ranks[:50]):
                if scores[i] > 0:
                    rrf[i] += 1.0 / (60 + r)
        rrf[~allowed] = 0
        order = [i for i in np.argsort(-rrf) if rrf[i] > 0][:k]
        return [Hit(self.chunks[i], float(rrf[i]), float(bm[i]), float(cos[i])) for i in order]


def coverage(query: str, hits: list) -> float:
    """Share of the question's key terms that appear somewhere in the retrieved passages (0..1)."""
    q = set(tokens(query))
    if not q or not hits:
        return 0.0
    have = set()
    for h in hits[:3]:
        have |= set(tokens(f"{h.chunk.heading} {h.chunk.text}"))
    return len(q & have) / len(q)


def support(query: str, hits: list) -> tuple:
    """('high'|'medium'|'low'|'none', score). Tuned on the sample materials in tests/eval_retrieval.py."""
    if not hits:
        return "none", 0.0
    cov = coverage(query, hits)
    top = hits[0]
    s = 0.6 * cov + 0.4 * min(1.0, top.cosine / 0.35)
    label = "high" if s >= 0.75 and cov >= 0.6 else "medium" if s >= 0.5 and cov >= 0.4 else "low" if s >= 0.3 else "none"
    return label, round(s, 3)


_FOLLOW = re.compile(r"^(and |but |so |ok |okay |then )?(what about|how about|why|why is that|explain (it|that|this|more)|more|again|"
                     r"say (it|that) again|simpler|simplify|in simple terms|give (me )?an example|example|elaborate|go on|continue|"
                     r"and (the )?(next|rest)|what (does|do) (it|that|this|they) mean|how (does|do) (it|that|this) work|"
                     r"i (don't|do not) understand|i('m| am) confused)\b")


def contextualize(query: str, last_question: str | None) -> str:
    """A short follow-up ("explain more", "why?") is searched together with the previous question."""
    q = query.strip()
    short = len(tokens(q)) <= 1
    if last_question and (short or _FOLLOW.match(q.lower()) or re.search(r"\b(it|this|that|they|these|those)\b", q.lower()) and len(q.split()) <= 8):
        return f"{last_question} {q}"
    return q


def topic_of(chunk: Chunk) -> str:
    """A readable topic name for tracking progress: the page or slide heading, else the first few key words."""
    if chunk.heading:
        return chunk.heading
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]+", chunk.text) if w.lower() not in STOP and len(w) > 3]
    return " ".join(dict.fromkeys(w.lower() for w in words[:4])) or chunk.doc


def headings(index: Index) -> list:
    """(heading, doc) pairs for a 'teach me' menu, in reading order, without repeats."""
    seen, out = set(), []
    for c in index.chunks:
        if c.heading and (c.heading.lower(), c.doc) not in seen:
            seen.add((c.heading.lower(), c.doc))
            out.append((c.heading, c.doc))
    return out
