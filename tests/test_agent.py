from conftest import FakeLLM
from tutor import agent

DOCS = ["Machine_Learning_Basics.pdf", "Photosynthesis_Slides.pptx", "Basic_Economics_Notes.docx", "Study_Tips.txt"]


def r(text, docs=DOCS):
    return agent.route(text, docs)


def test_summaries_pick_file_pages_and_style():
    i = r("summarise the photosynthesis slides in simple words")
    assert (i.kind, i.doc, i.style) == ("summary", "Photosynthesis_Slides.pptx", "simple")
    i = r("give me a short summary of machine learning basics pages 3 to 5")
    assert (i.kind, i.doc, i.first, i.last, i.style) == ("summary", "Machine_Learning_Basics.pdf", 3, 5, "short")


def test_summary_without_a_named_file_among_many_asks_which():
    assert r("summarise it").kind == "need_doc"
    assert r("summarise it", ["Only_File.pdf"]).doc == "Only_File.pdf"


def test_quizzes_and_exams():
    q = r("quiz me on gradient descent")
    assert (q.kind, q.topic) == ("quiz", "gradient descent")
    assert r("make 10 multiple choice questions from the economics notes").n == 10
    e = r("create an exam paper with 8 questions on inflation with a marking guide")
    assert (e.kind, e.n, e.topic, e.exam_kind) == ("exam", 8, "inflation", "exam paper")
    assert r("write an assignment on elasticity").exam_kind == "assignment"
    assert r("test me").kind == "quiz"


def test_free_form_instructions_are_followed_not_treated_as_questions():
    for t in ["turn the economics notes into a table", "explain overfitting in Pidgin", "write a study timetable for these notes",
              "compare precision and recall", "give me flashcards for chapter 2", "outline an essay on inflation"]:
        assert r(t).kind == "instruct", t


def test_plain_questions_stay_questions():
    for t in ["what is overfitting", "why does demand fall when price rises", "how does the Calvin cycle work", "define elasticity"]:
        assert r(t).kind == "qa", t


def test_gather_uses_named_file_or_best_passages(idx):
    i = agent.route("turn the whole photosynthesis slides into a table", idx.docs())
    ch = agent.gather(idx, "turn the whole photosynthesis slides into a table", i)
    assert ch and all(c.doc == "Photosynthesis_Slides.pptx" for c in ch)
    i = agent.route("compare precision and recall", idx.docs())
    assert any("p. 4" in c.cite for c in agent.gather(idx, "compare precision and recall", i))


def test_instruct_prompt_has_sources_rules_and_checks_citations(idx):
    i = agent.route("make a table of the types of inflation", idx.docs())
    ch = agent.gather(idx, "make a table of the types of inflation", i)
    m = agent.instruct_messages("make a table of the types of inflation", ch, "student", True, [])
    assert "SOURCES:" in m[0]["content"] and "Use ONLY the sources" in m[0]["content"] and m[-1]["content"].startswith("make a table")
    rec = agent.finish_instruct("| Type | Cause |\n| Demand-pull | demand exceeds supply [1] |\n| Fake | made up [40] |", ch)
    assert "[40]" not in rec["text"] and rec["cited"] == [1] and rec["bad_cites"] == 1


def test_teach_the_file_is_a_course_but_a_topic_is_a_question():
    one = ["Lecture_3.pdf"]
    for t in ["pls teach me my slides that ive uploaded", "teach me the whole document", "walk me through my notes", "explain everything in the file"]:
        assert agent.route(t, one).kind == "teach", t
    assert agent.route("teach me gradient descent", one).kind == "qa"
    assert agent.route("explain it in Pidgin", one).kind == "instruct"
    assert agent.route("teach me my notes", DOCS).kind == "need_doc"
    assert agent.route("teach me the photosynthesis slides", DOCS).kind == "teach"
    assert agent.CONTINUE.match("next") and agent.CONTINUE.match("Okay, continue!") and not agent.CONTINUE.match("next quarter results")


def test_course_parts(idx):
    from tutor import course
    for d in idx.docs():
        parts = course.plan_course(idx, d)
        assert parts and sum(len(p.chunks) for p in parts) == sum(1 for c in idx.chunks if c.doc == d)
        assert all(p.words <= course.MAXW + 600 for p in parts)
        assert "1." in course.outline_md(parts) and "Teach me part 1" in course.part_instruction(0, len(parts), parts[0])
    assert course.good_heading("Overfitting and underfitting") and not course.good_heading("Centre (0,0): w(0,0) ∝ exp(−(0² + 0²)/(2×1²)) = exp(0) = 1.0")


def test_bare_teach_requests_start_a_course():
    one = ["Lecture_3.pdf"]
    for t in ["teach me", "pls teach me", "explain", "let's start", "teach me what I uploaded"]:
        assert agent.route(t, one).kind == "teach", t
    assert agent.route("teach me", DOCS).kind == "need_doc"
    assert agent.route("teach me overfitting", one).kind == "qa"


def test_teach_prompt_is_a_tutor_prompt_with_labelled_extras(idx):
    d = idx.docs()[0]
    ch = [c for c in idx.chunks if c.doc == d][:3]
    m = agent.instruct_messages("Teach me part 1", ch, "student", True, [], mode="teach")
    sysm = m[0]["content"]
    assert "patient tutor" in sysm and "Definition (for exams)" in sysm and "In simple words" in sysm and "Check yourself" in sysm
    assert "SOURCES:" in sysm and "[1]" in sysm and "ONLY the sources" not in sysm
    assert "careful study assistant" in agent.instruct_messages("x", ch, "student", True, [])[0]["content"]


def test_offline_part_is_readable_sentences(idx):
    from tutor import course
    d = idx.docs()[0]
    part = course.plan_course(idx, d)[0]
    out = course.extractive_part(0, 1, part)
    assert "- " in out and "No AI engine is connected" in out and out.count("\n- ") >= 1


def test_teach_me_this_course_very_well_starts_the_lesson_not_a_search():
    for q in ("teach me this course very well", "please teach me this course properly", "teach me this lecture in detail"):
        assert r(q, ["Lecture_6_Student_Copy.pdf"]).kind == "teach", q
