import json
import time

from conftest import FakeLLM
from tutor import answer, quiz
from tutor.progress import DAY, Store, Tracker


def test_grounded_plan_puts_numbered_sources_in_prompt(idx):
    p = answer.plan(idx, "what is overfitting", [], "simple", True)
    sysmsg = p.messages[0]["content"]
    assert p.mode == "grounded" and "[1] (" in sysmsg and "ONLY the sources" in sysmsg and "14-year-old" in sysmsg


def test_strict_mode_abstains_without_calling_model(idx):
    llm = FakeLLM("should never be used")
    p = answer.plan(idx, "who is the president of France", [], "student", True)
    out = "".join(answer.run(p, llm))
    assert p.mode == "abstain" and not llm.calls and "couldn't find" in out


def test_open_mode_uses_general_prompt_and_labels_it(idx):
    p = answer.plan(idx, "who is the president of France", [], "student", False)
    assert p.mode == "general" and "isn't in your uploaded materials" in p.messages[0]["content"]
    rec = answer.finish(p, "This isn't in your uploaded materials, so this is general knowledge: ...")
    assert rec["support"] == "general" and rec["sources"] == []


def test_model_cited_numbers_that_do_not_exist_are_removed(idx):
    p = answer.plan(idx, "what is overfitting", [], "student", True)
    rec = answer.finish(p, "Overfitting means memorising noise [1]. It is bad [9].")
    assert "[9]" not in rec["text"] and rec["cited"] == [1] and rec["sources"][0][0] == 1


def test_uncited_long_answer_lowers_confidence(idx):
    p = answer.plan(idx, "what is overfitting", [], "student", True)
    assert p.level_label == "high"
    rec = answer.finish(p, "word " * 40)
    assert rec["support"] == "medium"


def test_llm_failure_falls_back_to_the_notes(idx):
    p = answer.plan(idx, "what is overfitting", [], "student", True)
    out = "".join(answer.run(p, FakeLLM(boom=True)))
    assert "Overfitting happens" in out


def test_extractive_answer_cites_and_leads_with_definition(idx):
    p = answer.plan(idx, "what is overfitting", [], use_llm=False)
    out = answer.extractive(p)
    assert out.split("\n\n", 1)[1].startswith("Overfitting happens") and "[" in out


def test_teach_me_adds_lesson_structure(idx):
    p = answer.plan(idx, "teach me gradient descent", [], "student", True)
    assert "Check yourself" in p.messages[0]["content"] and "the one mistake" in p.messages[0]["content"]


# ---- quizzes --------------------------------------------------------------------------------------

def test_parse_json_survives_code_fences_and_chatter():
    assert quiz.parse_json('Sure!\n```json\n[{"a": 1}]\n```\nHope that helps') == [{"a": 1}]
    assert quiz.parse_json("no json here") is None


def test_model_questions_are_validated(idx):
    good = [{"type": "mcq", "q": "Which set is used only once at the end?", "options": ["training", "validation", "test", "cross"],
             "answer": "test", "explain": "x", "source": 1, "topic": "Splits"},
            {"type": "mcq", "q": "Answer not among the options here?", "options": ["a", "b", "c"], "answer": "z", "source": 1},
            {"type": "tf", "q": "Overfitting is when a model fits noise.", "answer": "true", "source": 1},
            {"type": "essay", "q": "Not an allowed type for quiz", "answer": "x"}]
    chunks = [c for c in idx.chunks if "test set" in c.text][:1]
    qs = quiz._clean(good, chunks)
    assert [q.type for q in qs] == ["mcq", "tf"] and qs[1].answer == "True"
    lie = [{"type": "short", "q": "Who invented the technique first?", "answer": "Geoffrey Hinton in 1986", "source": 1}]
    assert quiz._clean(lie, chunks) == []               # an answer that is not in the notes is dropped


def test_quiz_with_model_and_offline_fallback(idx):
    items = [{"type": "short", "q": f"Explain point number {i} from the notes?", "answer": "model answer", "source": 1} for i in range(5)]
    qs = quiz.generate(idx, FakeLLM(json.dumps(items)), 5, seed=1)
    assert len(qs) == 5 and all(q.cite for q in qs)
    off = quiz.generate(idx, FakeLLM("garbage"), 4, seed=2)         # bad model output -> offline questions
    assert len(off) >= 3 and all(q.type in ("mcq", "short") for q in off)


def test_offline_mcq_has_answer_among_options_and_blank(idx):
    for q in quiz.generate(idx, None, 8, seed=4):
        assert "_____" in q.q
        if q.type == "mcq":
            assert q.answer in q.options and len(set(q.options)) == len(q.options)


def test_grading():
    mcq = quiz.Question("mcq", "q?", "test", ["a", "test"], "because")
    assert quiz.grade(mcq, "test")[0] == 1 and quiz.grade(mcq, "a")[0] == 0
    short = quiz.Question("short", "What is precision?", "true positives divided by all predicted positives")
    assert quiz.grade(short, "true positives divided by predicted positives")[0] == 1
    assert quiz.grade(short, "")[0] == 0
    assert quiz.grade(short, "banana", FakeLLM('{"score": 0.5, "feedback": "half"}'))[0] == 0.5   # model marks it
    assert quiz.grade(short, "banana", FakeLLM("not json"))[0] == 0                                  # falls back to keywords


def test_exam_export(idx):
    items = quiz.exam_paper(idx, None, n=4)
    md = quiz.exam_markdown("T", items, True)
    assert "Total marks" in md and "Marking guide" in md
    assert quiz.exam_docx("T", items)[:2] == b"PK"


# ---- progress -----------------------------------------------------------------------------------------

def test_leitner_boxes_and_weak_topics():
    t, now = Tracker(), 1_000_000.0
    t.record("Overfitting", 0, now=now); t.record("Overfitting", 0, now=now)
    assert t.topics["overfitting"].box == 1 and [x.name for x in t.weak()] == ["Overfitting"]
    for _ in range(3):
        t.record("Calvin cycle", 1, now=now)
    c = t.topics["calvin cycle"]
    assert c.box == 4 and c.due == now + 7 * DAY and not [x for x in t.weak() if x.name == "Calvin cycle"]
    t.record("Calvin cycle", 0, now=now)
    assert t.topics["calvin cycle"].box == 1


def test_one_slip_is_not_a_weakness():
    t = Tracker(); t.record("X", 0)
    assert t.weak() == []


def test_improving_topic_leaves_weak_list():
    t = Tracker()
    for r in (0, 0, 1, 1, 1, 1):
        t.record("X", r)
    assert t.weak() == []


def test_due_and_plan_order():
    t, now = Tracker(), 1_000_000.0
    t.record("Hard", 0, now=now); t.record("Hard", 0, now=now)
    t.record("Easy", 1, now=now)
    plan = t.plan(now=now + 2 * DAY)
    assert plan[0][0] == "Hard" and any(n == "Easy" for n, _ in plan)


def test_progress_roundtrip_and_store(tmp_path):
    t = Tracker(); t.record("A", 1); t.note_question("B")
    t2 = Tracker.from_json(t.to_json())
    assert t2.topics["a"].right == 1 and "b" in t2.asked_about
    assert Tracker.from_json("garbage").topics == {}
    s = Store(str(tmp_path / "m.db")); s.save_progress(t); s.save_file("n.txt", b"hello")
    assert s.load_progress().topics["a"].asked == 1 and s.files() == [("n.txt", b"hello")]
    s.delete_file("n.txt"); assert s.files() == []
