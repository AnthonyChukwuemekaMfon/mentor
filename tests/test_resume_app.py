"""End to end: study, close the tab, come back and carry on from the same lesson part (browser storage faked)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

import appfakes
from appfakes import FakeBrowser, FakeGemini, NoEmbedder, click, labels, no_rerun, say
from tutor import embed, llm, localstore, snapshot

APP = str(ROOT / "app.py")


@pytest.fixture()
def browser(monkeypatch):
    b = FakeBrowser()
    monkeypatch.setattr(localstore, "sync", b.sync)
    monkeypatch.setattr(llm, "GeminiLLM", FakeGemini)
    monkeypatch.setattr(embed, "GeminiEmbedder", NoEmbedder)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("MENTORA_PUBLIC", "1")                # a shared site: the server keeps nothing, so the browser must
    no_rerun(monkeypatch)
    FakeGemini.calls.clear()
    return b


def start():
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception, at.exception
    return appfakes.settle(at)


def study(at):
    appfakes.begin(at)
    say(at, "teach me basic economics notes")
    assert any("Part 1 of" in m.value for m in at.markdown) or at.session_state["course"]
    return at


def test_nothing_is_written_before_there_is_anything_to_keep(browser):
    start()
    assert browser.writes == 0


def test_the_lesson_is_saved_and_a_new_visit_offers_to_continue(browser):
    at = study(start())
    click(at, "Next part") if "Next part ▶" in labels(at) else None
    assert browser.writes >= 1 and browser.value.startswith("m1.")
    place = at.session_state["course"]["i"]
    fresh = start()                                           # the tab was closed and opened again: a new session, same browser
    assert "Continue where I stopped" in labels(fresh)
    assert "Welcome back" in appfakes.transcript(fresh)
    click(fresh, "Continue where I stopped")
    assert not fresh.exception, fresh.exception
    assert fresh.session_state["course"]["i"] == place
    assert fresh.session_state["index"].docs()                # the notes themselves came back from the browser
    assert "Next part ▶" in labels(fresh) or "Finish ✓" in labels(fresh)
    assert "Welcome back. We were on part" in appfakes.transcript(fresh)


def test_the_restored_lesson_can_carry_on(browser):
    study(start())
    fresh = start()
    click(fresh, "Continue where I stopped")
    before = fresh.session_state["course"]["i"]
    n = len(fresh.session_state["course"]["parts"])
    if before + 1 < n:
        click(fresh, "Next part")
        assert fresh.session_state["course"]["i"] == before + 1
    say(fresh, "what is scarcity")
    assert not fresh.exception


def test_what_the_student_found_hard_survives_too(browser):
    at = study(start())
    say(at, "I don't understand this at all")
    say(at, "it's too much, I'm so stressed")
    level = at.session_state["learner"]["level"]
    assert level >= 1
    fresh = start()
    click(fresh, "Continue where I stopped")
    assert fresh.session_state["learner"]["level"] == level
    assert fresh.session_state["learner"]["cues"]["confused"] == 1


def test_start_fresh_keeps_the_saved_copy_but_does_not_load_it(browser):
    study(start())
    fresh = start()
    click(fresh, "Start fresh")
    assert not fresh.session_state["index"].chunks and "Continue where I stopped" not in labels(fresh)
    assert browser.value is not None


def test_forget_removes_it_from_the_browser_and_nothing_is_saved_afterwards(browser):
    study(start())
    fresh = start()
    click(fresh, "Forget it on this device")
    assert browser.value is None and browser.clears == 1
    appfakes.begin(fresh)
    assert browser.value is None                              # stays forgotten for the rest of this visit
    assert "Continue where I stopped" not in labels(start())


def test_the_sidebar_switch_turns_saving_off(browser):
    at = start()
    next(t for t in at.sidebar.toggle if "Remember" in t.label).set_value(False).run()
    appfakes.begin(at)
    say(at, "teach me basic economics notes")
    assert browser.writes == 0


def test_a_damaged_or_hostile_value_is_ignored_and_the_app_still_works(browser):
    for bad in ("m1.garbage", "not even ours", "m1." + "A" * 50):
        browser.value = bad
        at = start()
        assert not at.exception and "Continue where I stopped" not in labels(at)
        appfakes.begin(at)
        assert not at.exception


def test_files_too_big_for_the_browser_are_reported(browser, monkeypatch):
    monkeypatch.setattr(snapshot, "MAX_PACKED", 3000)
    at = start()
    appfakes.begin(at)
    assert at.session_state["dropped"]
    at.run()                                                  # the sidebar is drawn before the copy is built, so the note shows on the next run
    assert any("Too big to keep" in c.value for c in at.sidebar.caption)


def test_on_your_own_computer_files_stay_in_the_local_database_not_the_browser(browser, monkeypatch, tmp_path):
    monkeypatch.setenv("MENTORA_PUBLIC", "0")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "samples").symlink_to(ROOT / "samples")
    at = appfakes.settle(AppTest.from_file(APP, default_timeout=90).run())
    appfakes.begin(at)
    say(at, "teach me basic economics notes")
    snap = snapshot.unpack(browser.value)
    assert snap is not None and snap["docs"] == {} and snap["tr"] is None and snap["course"]
    assert (tmp_path / "data" / "mentora.db").exists()
    fresh = appfakes.settle(AppTest.from_file(APP, default_timeout=90).run())
    assert fresh.session_state["index"].docs()                # library came back from the database
    click(fresh, "Continue where I stopped")
    assert fresh.session_state["course"]


def test_when_the_notes_did_not_fit_the_student_is_told_to_upload_them_again(browser):
    from tutor import learner
    snap = snapshot.build("Chat", [{"role": "user", "content": "teach me"}, {"role": "assistant", "content": "Part 2", "ctl": (1, 4)}],
                          {"doc": "Big_Textbook.pdf", "i": 1}, None, learner.new(), docs=None)
    browser.value = snapshot.pack(snap)[0]                    # what the browser holds when the notes were too big to keep
    at = start()
    click(at, "Continue where I stopped")
    assert any("Upload" in i.value and "Big_Textbook.pdf" in i.value and "part 2" in i.value for i in at.info)
    assert not at.session_state["index"].chunks
