"""Quizzes, grading and exam papers. With a language model the questions are written freely from the notes; without one,
fill-in-the-blank and true/false questions are built directly from key sentences, so the feature never disappears."""
import json
import random
import re
from dataclasses import dataclass

from . import prompts
from .index import Index, tokens, topic_of
from .ingest import Chunk


@dataclass
class Question:
    type: str                 # mcq | tf | short
    q: str
    answer: str
    options: list | None = None
    explain: str = ""
    cite: str = ""
    topic: str = ""
    doc: str = ""
    where: str = ""


# ---- choosing what to ask about -----------------------------------------------------------------

def pick_chunks(index: Index, topic: str | None, n: int, docs: list | None = None, rng: random.Random | None = None) -> list:
    rng = rng or random.Random()
    if topic:
        pool = [h.chunk for h in index.search(topic, k=max(n, 4), docs=docs)]
    else:
        pool = [c for c in index.chunks if (docs is None or c.doc in docs) and c.words >= 25]
        rng.shuffle(pool)
    return pool[: max(1, n)]


# ---- JSON from a model (they add code fences and chatter) --------------------------------------------------

def parse_json(text: str):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for cand in (t, t[t.find("["): t.rfind("]") + 1] if "[" in t else "", t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""):
        if cand:
            try:
                return json.loads(cand)
            except ValueError:
                continue
    return None


def _clean(items, chunks: list, allow: tuple = ("mcq", "tf", "short")) -> list:
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        typ = str(it.get("type", "")).lower()
        q, ans = str(it.get("q", "")).strip(), str(it.get("answer", "")).strip()
        if typ not in allow or len(q) < 8 or not ans:
            continue
        opts = it.get("options") if typ == "mcq" else None
        if typ == "mcq":
            if not isinstance(opts, list) or len(opts) < 3 or ans not in [str(o) for o in opts]:
                continue
            opts = [str(o) for o in opts]
        if typ == "tf":
            ans = "True" if ans.lower().startswith("t") else "False"
            opts = ["True", "False"]
        try:
            ci = int(it.get("source", 1)) - 1
        except (TypeError, ValueError):
            ci = 0
        ch = chunks[ci] if 0 <= ci < len(chunks) else chunks[0]
        if typ in ("mcq", "short"):                         # the model's answer must be in the notes, or the question is dropped
            at = set(tokens(ans))
            if at and len(at & set(tokens(ch.text))) / len(at) < 0.6:
                continue
        out.append(Question(typ, q, ans, opts, str(it.get("explain", "")).strip(), ch.cite,
                            str(it.get("topic") or topic_of(ch)).strip()[:60] or topic_of(ch), ch.doc, ch.cite.split(", ", 1)[-1]))
    return out


def _mix(n: int, kinds: list) -> str:
    base, extra = divmod(n, len(kinds))
    names = {"mcq": "multiple choice", "tf": "true/false", "short": "short answer"}
    return ", ".join(f"{base + (1 if i < extra else 0)} {names[k]}" for i, k in enumerate(kinds))


def generate(index: Index, llm, n: int = 5, topic: str | None = None, kinds: list | None = None, difficulty: str = "mixed",
             docs: list | None = None, seed: int | None = None) -> list:
    kinds = kinds or ["mcq", "tf", "short"]
    rng = random.Random(seed)
    chunks = pick_chunks(index, topic, max(3, min(n, 6)), docs, rng)
    if not chunks:
        return []
    if llm is not None:
        src = "\n\n".join(f"[{i}] ({c.cite})\n{c.text}" for i, c in enumerate(chunks, 1))
        sysmsg = prompts.QUIZ.format(n=n, mix=_mix(n, kinds), difficulty=difficulty) + "\n\nSOURCES:\n" + src
        try:
            raw = "".join(llm.stream([{"role": "system", "content": sysmsg}, {"role": "user", "content": "Write the questions now."}],
                                     temperature=0.4, max_tokens=2500))
            qs = _clean(parse_json(raw), chunks, tuple(kinds))
            if len(qs) >= max(1, n // 2):
                return qs[:n]
        except Exception:
            pass
    return offline_questions(index, chunks, n, kinds, rng)


# ---- offline question builder --------------------------------------------------------------------------------

_SKIP = re.compile(r"^(see|for example|figure|table|note|it|its|they|their|this|these|those|that|he|she|such|however|also|then|occurs|takes|there|when|where|which|if)\b", re.I)


def _key_terms(sentence: str) -> list:
    """Words worth blanking out: long, not common, preferably capitalised or technical."""
    words = re.findall(r"[A-Za-z][A-Za-z\-]{4,}", sentence)
    cand = [w for w in words if tokens(w)]
    cand.sort(key=lambda w: (-(w[0].isupper() and sentence.find(w) > 0), -len(w)))
    return cand


def offline_questions(index: Index, chunks: list, n: int, kinds: list, rng: random.Random) -> list:
    """Cloze (fill the blank) as MCQ or short answer, and true/false by swapping a key term. No model needed."""
    from .index import STOP
    vocab_by_doc: dict = {}
    for c in index.chunks:                                     # distractors come from the SAME document, so they are on topic
        v = vocab_by_doc.setdefault(c.doc, {})
        for w in re.findall(r"[A-Za-z][A-Za-z\-]{5,}", c.text):
            lw = w.lower()
            if lw not in STOP and not lw.endswith("ly") and not lw.endswith("ing") or w[0].isupper():
                v[lw] = v.get(lw, 0) + 1
    kinds = [k for k in kinds if k != "tf"] or ["mcq", "short"]     # free-text true/false needs a model: swapped words read badly
    out, used = [], set()
    pool = []
    for c in chunks:
        for s in re.split(r"(?<=[.!?])\s+", c.text):
            if 7 <= len(s.split()) <= 35 and not _SKIP.match(s):
                pool.append((c, s.strip()))
    rng.shuffle(pool)
    i = 0
    for c, s in pool:
        if len(out) >= n:
            break
        terms = [t for t in _key_terms(s) if t.lower() not in used]
        if not terms:
            continue
        term = terms[0]
        used.add(term.lower())
        kind = kinds[i % len(kinds)]
        i += 1
        topic = topic_of(c)
        vocab = vocab_by_doc.get(c.doc, {})
        blank = re.sub(rf"\b{re.escape(term)}\b", "_____", s, count=1)
        if kind == "tf":
            others = [w for w in vocab if w != term.lower() and abs(len(w) - len(term)) <= 4 and w.isalpha()]
            if len(others) >= 1 and rng.random() < 0.5:
                swap = rng.choice(others)
                stmt = re.sub(rf"\b{re.escape(term)}\b", swap, s, count=1)
                out.append(Question("tf", f"True or false: {stmt}", "False", ["True", "False"],
                                    f"The notes say: {s}", c.cite, topic, c.doc, c.cite.split(", ", 1)[-1]))
            else:
                out.append(Question("tf", f"True or false: {s}", "True", ["True", "False"], "This matches your notes.",
                                    c.cite, topic, c.doc, c.cite.split(", ", 1)[-1]))
        elif kind == "mcq":
            pool_terms = [w for w, cnt in vocab.items() if cnt >= 2 and w != term.lower() and w.isalpha() and abs(len(w) - len(term)) <= 5]
            if len(pool_terms) < 3:
                continue
            opts = rng.sample(pool_terms, 3) + [term.lower()]
            rng.shuffle(opts)
            out.append(Question("mcq", f"Fill in the blank: {blank}", term.lower(), opts, f"The notes say: {s}", c.cite,
                                topic, c.doc, c.cite.split(", ", 1)[-1]))
        else:
            out.append(Question("short", f"Fill in the missing word: {blank}", term, None, f"The notes say: {s}", c.cite,
                                topic, c.doc, c.cite.split(", ", 1)[-1]))
    return out


# ---- grading ---------------------------------------------------------------------------------------------------------

def _norm(s: str) -> list:
    return tokens(s)


def keyword_grade(model: str, response: str) -> tuple:
    m, r = set(_norm(model)), set(_norm(response))
    if not r:
        return 0.0, "No answer given. The key idea was: " + model
    recall = len(m & r) / len(m) if m else 0.0
    if recall >= 0.6:
        return 1.0, "Good: your answer covers the key points."
    if recall >= 0.3:
        return 0.5, "Partly right. Key idea from your notes: " + model
    return 0.0, "Not quite. From your notes: " + model


def grade(q: Question, response: str, llm=None) -> tuple:
    """Returns (score 0..1, feedback)."""
    resp = (response or "").strip()
    if q.type in ("mcq", "tf"):
        ok = resp.strip().lower() == q.answer.strip().lower()
        return (1.0 if ok else 0.0), ("Correct. " if ok else f"The answer is {q.answer}. ") + q.explain
    if q.type == "short" and q.q.startswith("Fill in the missing word"):
        ok = resp.lower().strip(" .") == q.answer.lower()
        return (1.0 if ok else 0.0), ("Correct. " if ok else f"The missing word is “{q.answer}”. ") + q.explain
    if llm is not None and resp:
        try:
            raw = "".join(llm.stream([{"role": "system", "content": prompts.GRADE},
                                      {"role": "user", "content": f"Question: {q.q}\nModel answer: {q.answer}\nStudent answer: {resp}"}],
                                     temperature=0.1, max_tokens=300))
            d = parse_json(raw)
            if isinstance(d, dict) and float(d.get("score", -1)) in (0.0, 0.5, 1.0):
                return float(d["score"]), str(d.get("feedback", "")).strip()
        except Exception:
            pass
    return keyword_grade(q.answer, resp)


# ---- exam papers ---------------------------------------------------------------------------------------------------------

def exam_paper(index: Index, llm, kind: str = "exam paper", n: int = 8, marks: int = 50, topic: str | None = None,
               docs: list | None = None) -> list:
    """Returns list of dicts {q, marks, type, options, answer, source}. With no model: questions built offline, 2 marks each."""
    chunks = pick_chunks(index, topic, 6, docs)
    if not chunks:
        return []
    if llm is not None:
        src = "\n\n".join(f"[{i}] ({c.cite})\n{c.text}" for i, c in enumerate(chunks, 1))
        sysmsg = prompts.EXAM.format(kind=kind, marks=marks, n=n) + "\n\nSOURCES:\n" + src
        try:
            raw = "".join(llm.stream([{"role": "system", "content": sysmsg}, {"role": "user", "content": "Write it now."}],
                                     temperature=0.4, max_tokens=3500))
            d = parse_json(raw)
            if isinstance(d, list):
                items = []
                for it in d:
                    if isinstance(it, dict) and str(it.get("q", "")).strip() and str(it.get("answer", "")).strip():
                        try:
                            ci = int(it.get("source", 1)) - 1
                        except (TypeError, ValueError):
                            ci = 0
                        c = chunks[ci] if 0 <= ci < len(chunks) else chunks[0]
                        items.append({"q": str(it["q"]).strip(), "marks": int(it.get("marks", 2) or 2), "type": str(it.get("type", "short")),
                                      "options": it.get("options"), "answer": str(it["answer"]).strip(), "source": c.cite})
                if len(items) >= max(2, n // 2):
                    return items[:n]
        except Exception:
            pass
    qs = offline_questions(index, chunks, n, ["short", "mcq", "tf"], random.Random(1))
    return [{"q": x.q, "marks": 2, "type": x.type, "options": x.options, "answer": x.answer, "source": x.cite} for x in qs]


def exam_markdown(title: str, items: list, with_answers: bool = False) -> str:
    total = sum(i["marks"] for i in items)
    lines = [f"# {title}", f"Total marks: {total}", ""]
    for k, it in enumerate(items, 1):
        lines.append(f"**{k}.** {it['q']}  *({it['marks']} marks)*")
        if it.get("options"):
            for j, o in enumerate(it["options"]):
                lines.append(f"   {chr(65 + j)}. {o}")
        if with_answers:
            lines.append(f"   *Marking guide:* {it['answer']}  \n   *Source:* {it['source']}")
        lines.append("")
    return "\n".join(lines)


def exam_docx(title: str, items: list, with_answers: bool = False) -> bytes:
    import io
    from docx import Document
    d = Document()
    d.add_heading(title, 0)
    d.add_paragraph(f"Total marks: {sum(i['marks'] for i in items)}")
    for k, it in enumerate(items, 1):
        d.add_paragraph(f"{k}. {it['q']} ({it['marks']} marks)")
        for j, o in enumerate(it.get("options") or []):
            d.add_paragraph(f"{chr(65 + j)}. {o}")
        if with_answers:
            p = d.add_paragraph()
            p.add_run(f"Marking guide: {it['answer']}  (Source: {it['source']})").italic = True
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
