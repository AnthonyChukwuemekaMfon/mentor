import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from conftest import FakeLLM
from tutor import summarize
from tutor.llm import GeminiLLM


def test_doc_pages_keep_labels_and_order(idx):
    pages = summarize.doc_pages(idx, "Photosynthesis_Slides.pptx")
    assert [p[0] for p in pages] == ["slide 1", "slide 2", "slide 3", "slide 4"]
    assert [p[0] for p in summarize.doc_pages(idx, "Machine_Learning_Basics.pdf", 2, 3)] == ["p. 2", "p. 3"]


def test_offline_summary_is_extractive_with_pages(idx):
    r = summarize.summarize(idx, "Machine_Learning_Basics.pdf", None, "points")
    assert r.mode == "extractive" and "[p. " in r.text and r.warnings


def test_ai_summary_is_map_reduce_and_invented_pages_are_removed(idx):
    llm = FakeLLM("- Overfitting memorises noise [p. 2]\n- Something else [p. 99]\n- Gradient descent [p. 3]")
    r = summarize.summarize(idx, "Machine_Learning_Basics.pdf", llm, "short")
    assert r.mode == "ai" and "[p. 2]" in r.text and "[p. 3]" in r.text and "[p. 99]" not in r.text and "Something else" not in r.text
    assert len(llm.calls) >= 2                                   # one pass over the pages, one to write the final style


def test_ai_failure_falls_back_to_extract(idx):
    r = summarize.summarize(idx, "Study_Tips.txt", FakeLLM(boom=True), "points")
    assert r.mode == "extractive" and "did not respond" in r.warnings[0]


def test_long_documents_are_sampled_not_silently_cut(idx):
    pages = [(f"p. {i}", i, "word " * 400) for i in range(1, 200)]
    b = summarize._batches(pages)
    assert len(b) > summarize.MAX_BATCHES


class G(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, obj, sse=False):
        data = (("data: " + json.dumps(obj) + "\n\n") if sse else json.dumps(obj)).encode()
        self.send_response(200); self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        self._send({"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last_body = body
        cand = {"content": {"parts": [{"text": "What has changed: a new edition appeared in 2025."}]},
                "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://example.org/a", "title": "example.org"}},
                                                          {"web": {"uri": "https://example.org/a", "title": "example.org"}}]}}
        self._send({"candidates": [cand]}, sse=True)

    def log_message(self, *a):
        pass


def test_latest_update_uses_google_search_and_returns_sources():
    srv = __import__("http.server", fromlist=["x"]).ThreadingHTTPServer(("127.0.0.1", 0), G)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        g = GeminiLLM("K", base=f"http://127.0.0.1:{srv.server_port}")
        r = summarize.latest_update("machine learning", "Notes about overfitting.", g)
        assert r["ok"] and "2025" in r["text"] and r["sources"] == [{"title": "example.org", "url": "https://example.org/a"}]
        assert srv.last_body["tools"] == [{"google_search": {}}]            # Google Search grounding was actually requested
    finally:
        srv.shutdown()


def test_latest_update_without_gemini_is_clear():
    r = summarize.latest_update("x", "y", None)
    assert not r["ok"] and "Gemini" in r["why"]


def test_summary_citing_only_invented_pages_is_discarded(idx):
    r = summarize.summarize(idx, "Machine_Learning_Basics.pdf", FakeLLM("- All invented [p. 90]\n- Also invented [p. 91]"), "points")
    assert r.mode == "extractive" and "do not exist" in r.warnings[0]


def test_topic_summary_is_organised_by_topic_without_noise(idx):
    from tutor import summarize
    for d in idx.docs():
        txt = summarize.topic_summary(idx, d)
        assert "covers" in txt and "###" in txt or "not enough" in txt
        assert "Learning Objectives" not in txt and "http" not in txt
        sents = [l for l in txt.split("\n") if l and not l.startswith(("#", "-", "**"))]
        assert len(sents) == len(set(sents))
