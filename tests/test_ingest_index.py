import io

import pytest

from tutor import ingest
from tutor.index import contextualize, support, topic_of


def test_pdf_pages_slides_sections_keep_numbers(idx):
    cites = {c.cite for c in idx.chunks}
    assert any(c.startswith("Machine_Learning_Basics.pdf, p. 4") for c in cites)
    assert any("slide 3" in c for c in cites)
    assert any("section 2" in c and "elasticity" in c.lower() for c in cites)


def test_chunks_never_cross_pages_and_have_headings(idx):
    for c in idx.chunks:
        assert c.words > 0 and c.text.strip()
    assert any(c.heading == "Overfitting and underfitting" for c in idx.chunks)


def test_unsupported_and_empty_files():
    with pytest.raises(ingest.IngestError):
        ingest.load("movie.mp4", b"x")
    pages, warns = ingest.load("blank.txt", b"   \n  ")
    assert pages == [] and "No readable text" in warns[0]


def test_corrupt_pdf_gives_a_clear_error():
    with pytest.raises(ingest.IngestError):
        ingest.load("bad.pdf", b"not a pdf at all")


def test_unwrap_joins_lines_of_a_paragraph_but_keeps_headings():
    t = ingest.unwrap("1. Title\nThis is a long line that runs across the page and keeps going on and on\nand continues here.\nNext.")
    assert "Title\n" in t and "going on and on and continues here." in t


def test_wanted_passage_is_in_top_three(idx):
    cases = {"what is overfitting": "p. 2", "how is precision calculated": "p. 4", "calvin cycle": "slide 3",
             "law of demand": "section 1", "what is spaced repetition": "Study_Tips", "what is inflation": "section 3"}
    for q, where in cases.items():
        assert any(where in h.chunk.cite for h in idx.search(q, 3)), q


def test_out_of_scope_questions_are_not_supported(idx):
    for q in ["who is the president of France", "how do I bake bread", "what is the capital of Nigeria", "best football team in england"]:
        label, _ = support(q, idx.search(q, 3))
        assert label in ("none", "low"), (q, label)


def test_in_scope_questions_are_supported(idx):
    for q in ["what is overfitting", "what is the Calvin cycle", "explain price elasticity of demand"]:
        label, _ = support(q, idx.search(q, 3))
        assert label in ("medium", "high"), (q, label)


def test_search_can_be_limited_to_chosen_files(idx):
    hits = idx.search("what is overfitting", 5, docs=["Study_Tips.txt"])
    assert all(h.chunk.doc == "Study_Tips.txt" for h in hits)


def test_follow_up_uses_previous_question():
    assert "overfitting" in contextualize("explain more", "what is overfitting")
    assert contextualize("what is the Calvin cycle", "what is overfitting") == "what is the Calvin cycle"


def test_topic_name_is_readable(idx):
    assert all(topic_of(c) and "_" not in topic_of(c) for c in idx.chunks)
