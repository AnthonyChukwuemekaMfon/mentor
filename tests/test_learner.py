"""How Mentora notices a student who is lost, tired or losing heart, and what it changes. Pure logic, no Streamlit."""
import pytest

from tutor import learner


def feed(*lines):
    L = learner.new()
    for t in lines:
        learner.observe_text(L, t)
    return L


def test_ordinary_messages_raise_no_concern():
    L = feed("what is opportunity cost", "give me a quiz on inflation", "next", "thanks")
    assert L["level"] == 0 and L["S"] < 1.5


@pytest.mark.parametrize("text,cue", [
    ("I don't understand this at all", "confused"), ("i'm so lost", "confused"), ("this makes no sense", "confused"),
    ("it's too much", "overwhelmed"), ("I'm so stressed", "overwhelmed"), ("i'm so stupid", "selfdoubt"),
    ("i can't do this", "selfdoubt"), ("I'm exhausted", "tired"), ("i give up", "giveup"), ("exam tomorrow", "pressure")])
def test_worrying_phrases_are_noticed(text, cue):
    assert cue in learner.cues(text)


@pytest.mark.parametrize("text", ["I'm not stressed at all", "I never give up", "that is not confusing", "not tired, keep going", "I don't mind the exam"])
def test_negated_phrases_are_not_counted(text):
    f = learner.cues(text)
    assert not (set(f) - {"gotit"})


def test_a_few_bad_messages_raise_the_level_and_it_fades_slowly():
    L = feed("I don't understand", "it's too much", "i can't do this")
    assert L["level"] >= 2
    learner.observe_text(L, "what is gdp")
    assert L["level"] >= 1                         # it eases one step per turn, never in a single reply
    for _ in range(12):
        learner.observe_text(L, "ok next")
    assert L["level"] == 0


def test_saying_they_got_it_eases_things_at_once():
    L = feed("I don't understand", "it's too much")
    assert L["level"] >= 1
    learner.observe_text(L, "ok I get it now, that makes sense")
    assert L["level"] == 0


def test_clicking_simpler_on_the_same_part_means_it_did_not_land():
    L = learner.new()
    learner.observe_event(L, "simpler", "n.pdf", 2)
    assert not learner.stuck(L, "n.pdf", 2)
    learner.observe_event(L, "simpler", "n.pdf", 2)
    assert learner.stuck(L, "n.pdf", 2) and not learner.stuck(L, "n.pdf", 3)
    assert L["level"] >= 1


def test_a_bad_quiz_adds_worry_and_a_good_one_removes_it():
    L = learner.new()
    learner.observe_quiz(L, 1, 5)
    assert L["level"] >= 1
    learner.observe_quiz(L, 5, 5)
    learner.observe_quiz(L, 5, 5)
    assert L["level"] <= 1 and L["quiz"][-1] == 1.0


def test_tone_follows_the_level():
    calm, shaky = learner.new(), feed("I don't understand", "it's too much")
    assert learner.effective_level(calm, "advanced") == "advanced"
    assert learner.effective_level(shaky, "advanced") == "simple"
    assert learner.llm_notes(calm) == ""
    notes = learner.llm_notes(shaky)
    assert "one idea at a time" in notes.lower() and "NOTES ABOUT THIS STUDENT" in notes


def test_exam_pressure_changes_the_notes_but_not_the_mood():
    L = feed("my exam is tomorrow")
    assert L["level"] == 0 and "exam or deadline" in learner.llm_notes(L)


def test_kind_line_is_given_once_not_every_turn():
    L = learner.new()
    f1 = learner.observe_text(L, "I'm so stressed")
    assert learner.support_line(L, f1)
    f2 = learner.observe_text(L, "it's too much")
    assert learner.support_line(L, f2) is None
    assert learner.support_line(L, {}) is None


def test_break_is_offered_only_when_struggling_and_not_repeatedly():
    L = learner.new()
    assert not learner.wants_break(L)
    for t in ["I don't understand", "i'm so tired", "i give up"]:
        learner.observe_text(L, t)
    assert learner.wants_break(L)
    assert not learner.wants_break(L)


@pytest.mark.parametrize("text", ["I want to die", "i'm going to kill myself", "I wish I was dead", "I can't go on", "no reason to live"])
def test_danger_is_flagged_for_a_fixed_human_reply(text):
    assert "crisis" in learner.cues(text)


@pytest.mark.parametrize("text", ["this exam is killing me", "I'm dying to know the answer", "end of chapter 3", "the war ended in 1945", "can you end the lesson here"])
def test_ordinary_figures_of_speech_are_not_danger(text):
    assert "crisis" not in learner.cues(text)


def test_after_a_crisis_message_the_tone_stays_gentle_for_a_while():
    L = feed("I want to die")
    assert L["level"] == 3
    for _ in range(3):
        learner.observe_text(L, "what is gdp")
    assert L["level"] >= 2
    for _ in range(12):
        learner.observe_text(L, "next")
    assert L["level"] <= 1
    assert "emergency number" in learner.CRISIS_REPLY.lower() and "someone you trust" in learner.CRISIS_REPLY.lower()


def test_trajectory():
    L = learner.new()
    L["lv"] = [0, 0, 0, 2, 2, 3]
    assert learner.trajectory(L) == "worsening"
    L["lv"] = [3, 2, 2, 0, 0, 0]
    assert learner.trajectory(L) == "easing"
    L["lv"] = [1, 1, 1, 1]
    assert learner.trajectory(L) == "steady"


# -- the 'Check yourself' question ------------------------------------------------------------------------------------
LESSON = "### Quick recap\n- a\n- b\n\n### Check yourself\nIn your own words, what is opportunity cost? [2]\n"


def test_the_check_question_is_pulled_out_of_a_lesson():
    assert learner.extract_check(LESSON) == "In your own words, what is opportunity cost?"
    assert learner.extract_check("Check yourself: Why does supply slope up?") == "Why does supply slope up?"
    assert learner.extract_check("no question here") is None


@pytest.mark.parametrize("text,expected", [
    ("I think it's the value of the next best choice", True), ("it is what you give up", True), ("maybe the cost of something", True),
    ("next", False), ("what is inflation?", False), ("explain it simpler", False), ("ok", False), ("make a quiz on this", False),
    ("is it the price of the choice", True)])
def test_a_reply_that_reads_like_an_answer_is_told_apart_from_a_command(text, expected):
    assert learner.looks_like_answer(text) is expected


def test_the_models_marking_word_is_read_and_removed():
    assert learner.parse_verdict("CORRECT: Yes, well done [1].") == (1.0, "Yes, well done [1].")
    assert learner.parse_verdict("Partly - you missed cost [1]")[0] == 0.5
    assert learner.parse_verdict("NOT YET: close, see [1]")[0] == 0.0
    assert learner.parse_verdict("Great answer!") == (None, "Great answer!")


def test_marking_prompt_names_the_question_and_the_answer():
    t = learner.mark_instruction("What is X?", "it is Y")
    assert "What is X?" in t and "it is Y" in t and "NOT YET" in t


def test_a_hard_check_answer_adds_worry_a_right_one_removes_it():
    L = learner.new()
    learner.observe_check(L, 0)
    s1 = L["S"]
    learner.observe_check(L, 1)
    assert L["S"] < s1


# -- saving -----------------------------------------------------------------------------------------------------------
def test_sanitize_accepts_its_own_output_and_survives_garbage():
    L = feed("I don't understand", "it's too much")
    L["awaiting"] = {"q": "What is X?", "doc": "a.pdf", "i": 2, "title": "T"}
    again = learner.sanitize(L)
    assert again["level"] == L["level"] and again["awaiting"]["i"] == 2 and again["cues"] == L["cues"]
    for bad in (None, "x", 5, [], {"level": "high", "S": "NaN", "cues": {"evil": 9, "tired": "x"}, "simpler": [1], "awaiting": {"q": 3}, "quiz": "no"}):
        out = learner.sanitize(bad)
        assert out["level"] in (0, 1, 2, 3) and out["awaiting"] is None and set(out["cues"]) <= set(learner._CUES)
    huge = learner.sanitize({"S": 1e9, "n": 10 ** 12, "level": 99})
    assert huge["S"] <= 30 and huge["n"] <= 10_000 and huge["level"] == 3


@pytest.mark.parametrize("text,expected", [("I get it now", True), ("thanks", True), ("ok thanks", True), ("that makes sense", True),
                                           ("thanks, but I still don't understand", False), ("what is inflation?", False), ("great, now explain demand curves in detail please", False)])
def test_thanks_and_got_it_are_not_questions(text, expected):
    assert learner.positive_only(text, learner.cues(text)) is expected


@pytest.mark.parametrize("text,expected", [("I'm so stupid, I can't do this", True), ("i give up", True), ("I'm exhausted", True),
                                           ("I don't understand why prices rise when supply falls?", False), ("what is gdp", False), ("my exam is tomorrow", False)])
def test_messages_about_feelings_are_told_apart_from_questions(text, expected):
    assert learner.emotional_only(text, learner.cues(text)) is expected


def test_exam_tomorrow_is_a_statement_but_make_me_an_exam_is_a_request():
    for text, exp in [("my exam is tomorrow", True), ("exam tomorrow", True), ("create an exam paper for tomorrow's exam", False), ("I'm so stressed, exam tomorrow", False)]:
        assert learner.pressure_only(text, learner.cues(text)) is exp, text
