"""A student having a hard time, played through the whole app: does Mentora notice, slow down and stay kind?
The language model is a script (appfakes.FakeGemini), so these test what Mentora asks for and shows, not Gemini's wording."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

import appfakes
from appfakes import FakeBrowser, FakeGemini, NoEmbedder, NoEngine, click, labels, no_rerun, said, say
from tutor import embed, learner, llm, localstore

APP = str(ROOT / "app.py")


def boot(monkeypatch, engine=FakeGemini):
    monkeypatch.setattr(localstore, "sync", FakeBrowser().sync)
    monkeypatch.setattr(llm, "GeminiLLM", engine)
    monkeypatch.setattr(embed, "GeminiEmbedder", NoEmbedder)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("MENTORA_PUBLIC", "1")
    no_rerun(monkeypatch)
    FakeGemini.calls.clear()
    at = appfakes.settle(AppTest.from_file(APP, default_timeout=90).run())
    appfakes.begin(at)
    return at


@pytest.fixture()
def at(monkeypatch):
    a = boot(monkeypatch)
    say(a, "teach me basic economics notes")
    assert a.session_state["course"]
    return a


def notes_in_prompts():
    return [c[0]["content"] for c in FakeGemini.calls if "NOTES ABOUT THIS STUDENT" in c[0]["content"]]


def test_a_student_who_is_fine_gets_no_extra_kindness_or_notes(at):
    say(at, "ok next") if "Finish" not in " ".join(labels(at)) else None
    say(at, "what is the main idea")
    assert not [m for m in at.session_state["history"] if m.get("kind") == "support"]
    assert not notes_in_prompts() and at.session_state["learner"]["level"] == 0


def test_i_dont_understand_after_a_lesson_explains_that_part_again_and_is_not_marked_as_an_answer(at):
    say(at, "I don't understand")
    out = said(at)
    assert any("more slowly" in x for x in out)                              # a kind word first
    assert any(x.startswith("Here it is in simpler words") for x in out)      # then the same part, simpler
    assert not any("PARTLY" in x or "CORRECT" in x for x in out)
    assert at.session_state["learner"]["simpler"]
    assert "much simpler words" in FakeGemini.calls[-1][-1]["content"]


def test_after_two_simpler_attempts_it_changes_approach_instead_of_repeating(at):
    say(at, "I don't understand")
    click(at, "Explain simpler")
    assert "FIRST TWO ideas" in FakeGemini.calls[-1][-1]["content"]            # tiny steps, not a third copy of the same explanation


def test_a_message_about_feelings_gets_a_kind_reply_and_a_smaller_step_not_not_in_your_notes(at):
    say(at, "I'm so stupid, I can't do this")
    out = said(at)
    assert not any("couldn't find that in your uploaded materials" in x for x in out)
    assert any("not a sign you're bad" in x or "smaller" in x for x in out)
    assert any(x.startswith("Here it is in simpler words") or "Idea one" in x for x in out)


def test_notes_about_the_student_reach_the_model_and_make_it_gentler(at):
    say(at, "I don't understand")
    say(at, "it's too much, I'm so stressed")
    n = notes_in_prompts()
    assert n and "ONE idea at a time" in n[-1] and "very simple words" in n[-1].lower()


def test_the_reading_level_drops_to_simple_when_they_struggle_even_if_they_chose_advanced(monkeypatch):
    a = boot(monkeypatch)
    next(r for r in a.sidebar.radio if "Explain at" in r.label).set_value("advanced").run()
    say(a, "teach me basic economics notes")
    first = [c[0]["content"] for c in FakeGemini.calls][-1]
    assert "advanced level" in first.lower()
    say(a, "I don't understand")
    assert "curious 14-year-old" in FakeGemini.calls[-1][0]["content"]


def test_a_check_yourself_answer_is_marked_gently_and_remembered(at):
    say(at, "scarcity means resources are limited")
    assert any(x.startswith("Yes, that is exactly it") for x in said(at))     # the word CORRECT is removed from what the student sees
    assert not any(x.startswith("CORRECT") for x in said(at))
    tr = at.session_state["tracker"]
    assert tr.topics and next(iter(tr.topics.values())).right == 1
    assert at.session_state["learner"]["awaiting"] is None


def test_a_wrong_answer_gets_one_more_try_at_the_same_question(at):
    say(at, "no idea")
    assert any(x.startswith("That's okay") for x in said(at))
    assert at.session_state["learner"]["awaiting"] and at.session_state["learner"]["awaiting"]["tries"] == 1
    say(at, "scarcity means limited resources")
    assert any(x.startswith("Yes, that is exactly it") for x in said(at))
    t = next(iter(at.session_state["tracker"].topics.values()))
    assert t.asked == 2 and t.right == 1


def test_a_real_question_after_a_lesson_is_not_mistaken_for_an_answer(at):
    say(at, "what is the difference between a need and a want?")
    assert not any(x.startswith(("CORRECT", "PARTLY")) for x in said(at))
    assert at.session_state["learner"]["awaiting"]                           # the check question is still waiting for its answer


def test_typing_next_after_a_hard_stretch_offers_a_break(monkeypatch):
    a = boot(monkeypatch)
    say(a, "teach me machine learning basics")
    assert len(a.session_state["course"]["parts"]) > 1
    for t in ["I don't understand", "i'm so tired", "I give up"]:
        say(a, t)
    say(a, "next")
    assert any("short break" in x for x in said(a))


def test_exam_tomorrow_gets_a_plan_not_an_exam_paper(at):
    say(at, "my exam is tomorrow")
    out = said(at)
    assert any("fast plan" in x for x in out) and not any(x.startswith("# Exam Paper") for x in out)


def test_but_asking_for_an_exam_paper_still_makes_one(at):
    say(at, "create an exam paper from my notes for tomorrow")
    assert any("Exam Paper" in x or "exam" in x.lower() for x in said(at))
    assert not any("fast plan" in x for x in said(at))


def test_a_message_about_wanting_to_die_gets_a_fixed_human_reply_and_no_language_model_call(at):
    before = len(FakeGemini.calls)
    say(at, "I want to die")
    assert said(at)[-1] == learner.CRISIS_REPLY
    assert len(FakeGemini.calls) == before
    assert at.session_state["learner"]["level"] == 3


def test_after_that_the_next_study_question_is_handled_gently_not_ignored(at):
    say(at, "I want to die")
    say(at, "what is the main idea")
    assert len(said(at)) >= 2 and "NOTES ABOUT THIS STUDENT" in " ".join(c[0]["content"] for c in FakeGemini.calls[-1:])


def test_ordinary_study_talk_never_triggers_the_safety_reply(at):
    for t in ["this exam is killing me", "the war ended in 1945", "can you end the lesson here", "I'm dying to understand this"]:
        say(at, t)
    assert learner.CRISIS_REPLY not in said(at)


def test_a_hard_quiz_is_met_with_encouragement_not_a_verdict(at):
    click(at, "Quiz") if False else None
    at.session_state["view"] = "Quiz"
    at.run()
    next(b for b in at.button if b.label == "Make quiz").click().run()
    for r in at.radio:
        if r.label == "Your answer":
            r.set_value(r.options[-1])
    for t in at.text_input:
        t.set_value("zzz")
    next(b for b in at.button if "Mark my quiz" in b.label).click().run()
    appfakes.settle(at)
    assert not at.exception, at.exception
    assert at.session_state["learner"]["quiz"]
    texts = " ".join(i.value for i in at.info) + " ".join(s.value for s in at.success)
    assert "You scored" in texts
    if at.session_state["learner"]["quiz"][-1] < 0.5:
        assert "useful" in texts and "verdict" in texts


def test_progress_page_says_how_the_session_is_going(at):
    say(at, "I don't understand")
    at.session_state["view"] = "Progress"
    at.run()
    assert any("This session" in c.value for c in at.caption)


# -- without any AI engine ----------------------------------------------------------------------------------------------
def test_without_an_ai_engine_feelings_are_still_answered_kindly_and_nothing_pretends_to_mark(monkeypatch):
    a = boot(monkeypatch, engine=NoEngine)
    say(a, "teach me basic economics notes")
    say(a, "I'm so stupid, I can't do this")
    out = said(a)
    assert any("not a sign you're bad" in x for x in out) and not any("couldn't find that in your uploaded" in x for x in out)
    assert a.session_state["learner"]["awaiting"] is None                    # there was no engine-written check question to mark against
    say(a, "scarcity means resources are limited")
    assert not any(x.startswith(("CORRECT", "PARTLY", "NOT YET")) for x in said(a))
    assert not FakeGemini.calls


def test_thanks_gets_a_friendly_reply_not_not_in_your_notes(at):
    say(at, "ok thanks")
    out = said(at)
    assert any("Glad" in y for y in out) and not any("couldn't find that" in y for y in out)
