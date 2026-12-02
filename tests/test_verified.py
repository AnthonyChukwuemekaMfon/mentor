import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from conftest import FakeLLM
from tutor import answer, verify
from tutor.embed import GeminiEmbedder
from tutor.index import Index

SRC = "Overfitting happens when a model learns the training data too closely, including its noise, so it performs well on training data but poorly on new data."


def plan_for(idx, q="what is overfitting"):
    return answer.plan(idx, q, [], "student", True, let_model_judge=True)


def reply(items, **kw):
    return FakeLLM(json.dumps({"in_notes": True, "answer": items, "analogy": kw.get("analogy", ""), "check": kw.get("check", "")}))


GOOD = {"claim": "Overfitting is when a model memorises its training data, noise included, and then does badly on new data.", "source": 1, "quote": SRC}


def src_no(p, text="Overfitting happens"):
    return next(i for i, h in enumerate(p.hits, 1) if text in h.chunk.text)


def test_quote_must_really_be_in_the_source():
    assert verify.quote_in_source("learns the training data too closely, including its noise", SRC)
    assert verify.quote_in_source("Learns the TRAINING data too closely including its noise", SRC)          # case/punctuation are fine
    assert not verify.quote_in_source("overfitting means the model is too simple to learn anything at all", SRC)
    assert not verify.quote_in_source("too short", SRC)


def test_claims_cannot_add_numbers_or_flip_meaning():
    q = "The test set is used only once at the end for an honest final score."
    assert verify.claim_follows("The test set is used just once, at the end.", q)[0]
    assert not verify.claim_follows("The test set is used 3 times at the end.", q)[0]
    assert not verify.claim_follows("The test set is not used at the end for a final score.", q)[0]
    assert not verify.claim_follows("Gradient descent updates neural network weights using backpropagation.", q)[0]


def test_verified_answer_keeps_good_claims_and_labels_analogy(idx):
    p = plan_for(idx)
    n = src_no(p)
    good = dict(GOOD, source=n)
    rec = verify.run_verified(p, reply([good], analogy="Like memorising past exam answers instead of learning the subject.", check="Why is memorising noise a problem?"))
    assert rec["verification"]["mode"] == "verified" and rec["verification"]["kept"] == 1
    assert f"[{n}]" in rec["text"] and "Analogy (not from your notes)" in rec["text"] and rec["text"].rstrip().endswith("?")
    assert rec["sources"][0][0] == n


def test_invented_facts_are_dropped(idx):
    p = plan_for(idx); n = src_no(p)
    bad = [{"claim": "Overfitting was discovered in 1995 by Vapnik.", "source": n, "quote": "Overfitting was discovered in 1995 by Vapnik and colleagues at AT&T"},   # fake quote
           {"claim": "Overfitting happens after 500 epochs.", "source": n, "quote": SRC},                                                                          # number not in quote
           {"claim": "Overfitting never hurts new data.", "source": n, "quote": SRC},                                                                              # negation flipped
           {"claim": "Overfitting is something.", "source": 99, "quote": SRC}]                                                                                     # source 99 does not exist
    rec = verify.run_verified(p, reply(bad + [dict(GOOD, source=n)]))
    assert rec["verification"]["kept"] == 1 and rec["verification"]["removed"] >= 4
    assert "1995" not in rec["text"] and "500" not in rec["text"] and "never hurts" not in rec["text"]


def test_all_claims_invalid_means_no_answer_not_a_guess(idx):
    p = plan_for(idx)
    rec = verify.run_verified(p, reply([{"claim": "Made up.", "source": 1, "quote": "this sentence is not anywhere in the notes at all"}]))
    assert rec["verification"]["mode"] == "nothing_verified" and "won't guess" in rec["text"]


def test_model_can_decline_and_retry_happens_once(idx):
    p = plan_for(idx)
    assert verify.run_verified(p, FakeLLM('{"in_notes": false, "answer": []}'))["verification"]["mode"] == "model_says_not_in_notes"
    llm = reply([{"claim": "x y z.", "source": 1, "quote": "nothing like the source text here at all"}])
    verify.run_verified(p, llm)
    assert len(llm.calls) == 2 and "rejected" in llm.calls[1][-1]["content"]


def test_unusable_model_falls_back_to_quoting_notes(idx):
    p = plan_for(idx)
    for llm in (FakeLLM(boom=True), FakeLLM("not json at all")):
        rec = verify.run_verified(p, llm)
        assert "Overfitting happens" in rec["text"] and rec["verification"]["mode"] == "model_unavailable"


def test_weak_match_is_refused_without_a_model_but_judged_with_one(idx):
    q = "how do models memorise noise in training"
    assert answer.plan(idx, q, [], "student", True).mode in ("grounded", "abstain")
    p = answer.plan(idx, "who invented the telephone", [], "student", True, let_model_judge=True)
    assert p.mode == "abstain" or p.level_label == "low"           # off-topic questions never get a confident answer


def test_off_topic_question_through_model_cannot_pass_verification(idx):
    p = answer.plan(idx, "what is the Calvin cycle", [], "student", True, let_model_judge=True)
    lie = {"claim": "The Calvin cycle was named after Melvin Calvin in 1961.", "source": 1, "quote": "The Calvin cycle was named after Melvin Calvin in 1961 by the Nobel committee"}
    assert verify.run_verified(p, reply([lie]))["verification"]["kept"] == 0


# ---- embeddings against a local fake of the Gemini API ---------------------------------------------------------------

def fake_vec(text):
    rng = np.random.default_rng(int(hashlib.sha1(text.lower().encode()).hexdigest()[:8], 16))
    return rng.standard_normal(8)


class H(BaseHTTPRequestHandler):
    fail = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if H.fail or self.headers.get("x-goog-api-key") != "K":
            self.send_response(403); self.end_headers(); return
        out = [{"values": fake_vec(r["content"]["parts"][0]["text"]).tolist()} for r in body["requests"]]
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"embeddings": out}).encode())

    def log_message(self, *a):
        pass


def serve():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_embedder_caches_and_normalises():
    srv, url = serve()
    try:
        e = GeminiEmbedder("K", base=url)
        m = e.docs(["a b c", "d e f", "a b c"])
        assert m.shape == (3, 8) and np.allclose(np.linalg.norm(m, axis=1), 1) and len(e.cache) == 2
        assert abs(float(e.query("a b c") @ e.query("a b c")) - 1) < 1e-5
    finally:
        srv.shutdown()


def test_dense_search_works_and_failure_falls_back_to_keywords(idx):
    srv, url = serve()
    try:
        ix = Index(); ix.add(list(idx.chunks))
        ix.embedder = GeminiEmbedder("K", base=url)
        # a question that IS a passage's text embeds identically, so the dense list must rank that passage first
        target = ix.chunks[3]
        d = ix._dense(f"{target.heading}\n{target.text}")
        assert d is not None and int(np.argmax(d)) == 3 and ix.dense_state == "on"
        H.fail = True
        ix2 = Index(); ix2.add(list(idx.chunks)); ix2.embedder = GeminiEmbedder("K", base=url)
        assert ix2.search("what is overfitting", 3)[0].chunk.cite.endswith("p. 2") and ix2.dense_state == "failed"
    finally:
        H.fail = False; srv.shutdown()


def test_second_attempt_returning_null_does_not_crash(idx):
    import json
    from tutor import answer, verify
    p = answer.plan(idx, "what is overfitting", [], "student", True, use_llm=True)
    first = p.hits[0].chunk.text.split(". ")[0]
    good = json.dumps({"in_notes": True, "answer": [{"claim": first, "source": 1, "quote": first},
                                                    {"claim": "Invented 1997 MIT fact.", "source": 1, "quote": "made up quote"}]})
    class L:
        n = 0
        def stream(self, *a, **k):
            L.n += 1
            yield good if L.n == 1 else "null"
    r = verify.run_verified(p, L())
    assert r["verification"]["mode"] == "verified"
