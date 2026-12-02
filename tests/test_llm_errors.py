import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tutor import llm


def serve(codes):
    calls = {"n": 0}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            code = codes[min(calls["n"], len(codes) - 1)]
            calls["n"] += 1
            if code == 200:
                body = ("data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}) + "\n\n").encode()
            else:
                body = json.dumps({"error": {"message": "quota"}}).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls


def client(srv):
    g = llm.GeminiLLM("k", model="gemini-2.5-flash", base=f"http://127.0.0.1:{srv.server_port}")
    g.RETRY_WAITS = (0.01, 0.01)
    g._think_ok["gemini-2.5-flash"] = None
    return g


def test_busy_server_is_retried_then_succeeds():
    srv, calls = serve([503, 429, 200])
    assert "".join(client(srv).stream([{"role": "user", "content": "hi"}])) == "hello"
    assert calls["n"] == 3
    srv.shutdown()


def test_persistent_quota_error_raises_with_plain_explanation():
    srv, calls = serve([429])
    try:
        list(client(srv).stream([{"role": "user", "content": "hi"}]))
        raise AssertionError("should have raised")
    except urllib.error.HTTPError as e:
        assert e.code == 429 and "quota" in e.detail
        assert "free limit" in llm.explain(e)
    srv.shutdown()


def test_explanations_cover_common_codes():
    for code, word in [(403, "rejected the key"), (404, "model"), (503, "overloaded")]:
        e = urllib.error.HTTPError("u", code, "x", {}, None)
        assert word in llm.explain(e)
    assert "network" in llm.explain(TimeoutError())
