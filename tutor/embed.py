"""Meaning-based search (embeddings), optional. With a Gemini key, passages and questions are turned into vectors so that
"how do models memorise noise?" finds the overfitting page even though it shares no words. Without a key Mentora uses keyword search only."""
import hashlib
import json
import os
import urllib.error
import urllib.request

import numpy as np

BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiEmbedder:
    def __init__(self, key: str, model: str = "gemini-embedding-001", base: str | None = None, dims: int = 256, timeout: float = 30.0):
        self.key, self.model, self.dims, self.timeout = key, model, dims, timeout
        self.base = (base or os.environ.get("MENTORA_GEMINI_BASE") or BASE).rstrip("/")
        self.cache: dict = {}                       # text hash -> vector, kept for the session so each passage is embedded once
        self.error: str | None = None

    def _post(self, texts: list, task: str) -> list:
        body = {"requests": [{"model": f"models/{self.model}", "content": {"parts": [{"text": t[:6000]}]},
                              "taskType": task, "outputDimensionality": self.dims} for t in texts]}
        req = urllib.request.Request(f"{self.base}/models/{self.model}:batchEmbedContents", data=json.dumps(body).encode(),
                                     headers={"x-goog-api-key": self.key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        vecs = [np.asarray(e["values"], dtype=np.float32) for e in data["embeddings"]]
        if len(vecs) != len(texts):
            raise ValueError("embedding count mismatch")
        return [v / (np.linalg.norm(v) or 1.0) for v in vecs]

    def docs(self, texts: list) -> np.ndarray:
        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [(k, t) for k, t in dict.fromkeys(zip(keys, texts)) if k not in self.cache]
        for i in range(0, len(missing), 50):
            batch = missing[i:i + 50]
            for (k, _), v in zip(batch, self._post([t for _, t in batch], "RETRIEVAL_DOCUMENT")):
                self.cache[k] = v
        return np.vstack([self.cache[k] for k in keys])

    def query(self, text: str) -> np.ndarray:
        return self._post([text], "RETRIEVAL_QUERY")[0]
