"""The compressed copy kept in the student's browser: round trip, size, and refusing anything damaged or hostile."""
import base64
import json
import zlib
from datetime import datetime, timedelta, timezone

import pytest

from tutor import ingest, learner, snapshot


def pages(n=6, words=180, name="Notes.pdf"):
    return [ingest.Page(name, i, "page", ("Sentence about economics and scarcity. " * (words // 6)) + f" page {i}.", f"Topic {i}") for i in range(1, n + 1)]


def make(**kw):
    L = learner.new()
    learner.observe_text(L, "I don't understand this")
    args = dict(view="Chat", history=[{"role": "user", "content": "teach me"}, {"role": "assistant", "content": "Part 1 [1]", "support": "high", "ctl": (2, 5),
                                                                              "sources": [(1, object())], "verification": {"kept": 3}}],
                course={"doc": "Notes.pdf", "i": 2, "parts": ["big object"]}, tracker_json='{"v":1,"topics":{}}', L=L, docs={"Notes.pdf": pages()})
    args.update(kw)
    return snapshot.build(**args)


def test_round_trip_keeps_what_matters_and_leaves_out_document_objects():
    blob, dropped = snapshot.pack(make())
    assert blob.startswith("m1.") and dropped == []
    u = snapshot.unpack(blob)
    assert [m["content"] for m in u["h"]] == ["teach me", "Part 1 [1]"]
    assert u["h"][1]["ctl"] == (2, 5) and u["h"][1]["support"] == "high" and "sources" not in u["h"][1]
    assert u["course"] == {"doc": "Notes.pdf", "i": 2}
    assert u["L"]["cues"] == {"confused": 1} and u["tr"]
    assert len(u["docs"]["Notes.pdf"]) == 6 and u["docs"]["Notes.pdf"][0].heading == "Topic 1"
    assert snapshot.preview(u) == "Notes, part 3" and snapshot.when(u) == "earlier today"


def test_it_is_small():
    long_pages = pages(n=120, words=300)
    raw = sum(len(p.text) for p in long_pages)
    blob, _ = snapshot.pack(make(docs={"Notes.pdf": long_pages}))
    assert len(blob) < raw / 3                         # repetitive text compresses a lot, real text roughly 2-3x
    assert len(blob) < snapshot.MAX_PACKED


def test_files_that_do_not_fit_are_dropped_and_reported_the_rest_still_works():
    import random
    rnd = random.Random(1)
    noisy = [ingest.Page("Big.pdf", i, "page", " ".join("".join(rnd.choice("abcdefghijklmnop") for _ in range(7)) for _ in range(4000)), "h") for i in range(1, 60)]
    blob, dropped = snapshot.pack(make(docs={"Big.pdf": noisy, "Small.pdf": pages(name="Small.pdf")}))
    assert "Big.pdf" in dropped and len(blob) <= snapshot.MAX_PACKED
    u = snapshot.unpack(blob)
    assert u is not None and "Small.pdf" in u["docs"] and "Big.pdf" not in u["docs"] and u["h"]


@pytest.mark.parametrize("bad", [None, 5, "", "hello", "m1.", "m1.!!!notbase64", "m2." + "A" * 20, ["m1."]])
def test_garbage_is_ignored(bad):
    assert snapshot.unpack(bad) is None


def test_a_truncated_value_is_refused():
    blob, _ = snapshot.pack(make())
    assert snapshot.unpack(blob[:-10]) is None and snapshot.unpack(blob[: len(blob) // 2]) is None


def forge(obj) -> str:
    return "m1." + base64.urlsafe_b64encode(zlib.compress(json.dumps(obj).encode())).decode()


def ts(days=0):
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_old_or_future_or_wrong_version_values_are_refused():
    assert snapshot.unpack(forge({"v": 1, "ts": ts(0), "h": []})) is not None
    assert snapshot.unpack(forge({"v": 1, "ts": ts(61), "h": []})) is None
    assert snapshot.unpack(forge({"v": 1, "ts": ts(-5), "h": []})) is None
    assert snapshot.unpack(forge({"v": 2, "ts": ts(0), "h": []})) is None
    assert snapshot.unpack(forge({"v": 1, "ts": "yesterday", "h": []})) is None


def test_a_zip_bomb_is_refused():
    bomb = "m1." + base64.urlsafe_b64encode(zlib.compress(b"[" + b"0," * 8_000_000 + b"0]", 9)).decode()
    assert len(bomb) < snapshot.MAX_PACKED
    assert snapshot.unpack(bomb) is None


def test_hostile_content_is_cleaned_not_trusted():
    evil = {"v": 1, "ts": ts(0), "view": "Admin", "lvl": "god", "h": [{"r": "a", "c": "x" * 99_999, "s": "<script>", "l": ["a", "b"], "m": 5}, "junk", {"c": 5}, None],
            "docs": {"a.pdf": {"k": "evil", "p": [[1, "h", "t"]]}, "b.pdf": {"k": "page", "p": [[1, "h", ""], "x", [999999999, "h" * 500, "ok text"]]}, "../../etc/passwd": {"k": "page", "p": [[1, "", "hi"]]}},
            "course": {"doc": ["x"], "i": "no"}, "L": {"level": "lots"}, "tr": 5, "extra": "ignored"}
    u = snapshot.unpack(forge(evil))
    assert u["view"] == "Chat" and u["lvl"] == "student"
    assert len(u["h"]) == 1 and len(u["h"][0]["content"]) == snapshot.MAX_CHARS and "support" not in u["h"][0] and "ctl" not in u["h"][0]
    assert "a.pdf" not in u["docs"]                                       # unknown page kind
    assert [p.text for p in u["docs"]["b.pdf"]] == ["ok text"] and len(u["docs"]["b.pdf"][0].heading) <= 100 and u["docs"]["b.pdf"][0].number <= 100_000
    assert u["course"] is None and u["tr"] is None and u["L"]["level"] == 0


def test_signature_ignores_the_clock():
    a, b = make(), make()
    b["ts"] = "2000-01-01T00:00:00Z"
    assert snapshot.signature(a) == snapshot.signature(b)
    assert snapshot.signature(a) != snapshot.signature(make(history=[{"role": "user", "content": "other"}]))


def test_old_messages_are_trimmed_to_a_limit():
    hist = [{"role": "user", "content": f"m{i}"} for i in range(200)]
    u = snapshot.unpack(snapshot.pack(make(history=hist))[0])
    assert len(u["h"]) == snapshot.MAX_MESSAGES and u["h"][-1]["content"] == "m199"
