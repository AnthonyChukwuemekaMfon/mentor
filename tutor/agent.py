"""Doing what the student asks. A free-typed (or spoken) request is routed to the right tool: summarise a file, make a quiz or an exam paper,
answer a question with checked citations, or follow any other instruction ("make a table", "explain in Pidgin", "turn this into flashcards")
using the uploaded material."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import prompts
from .answer import ABSTAIN, check_citations
from .index import Index, tokens
from .summarize import doc_pages

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12,
             "fifteen": 15, "twenty": 20}
SUMMARY = re.compile(r"\b(summari[sz]e|summary|tl;?dr|recap|overview of|key points|main points|short(en)? version|boil (it )?down)\b", re.I)
EXAM = re.compile(r"\b(exam(ination)?s?( paper| questions?)?|assignment|homework|test paper|mock( exam)?|marking (scheme|guide)|past questions?)\b", re.I)
QUIZ = re.compile(r"\b(quiz( me)?|test me|question me|practice questions|mcqs?|multiple[- ]choice|true or false|self[- ]test)\b", re.I)
INSTRUCT_VERB = re.compile(r"^\s*(please\s+)?(can you\s+|could you\s+|i want you to\s+|i need you to\s+)?(write|draft|create|make|generate|list|compare|contrast|translate|rewrite|rephrase|"
                           r"paraphrase|outline|convert|turn|give me|prepare|plan|build|design|put|organi[sz]e|simplify|shorten|expand|extract|find all|highlight|"
                           r"classify|categori[sz]e|reformat|format|describe|draw|map|tabulate)\b", re.I)
FORMAT_WORDS = re.compile(r"\b(table|bullet(s| points)?|essay|paragraph|poem|song|rap|script|dialogue|timetable|schedule|flash ?cards?|mind ?map|cheat ?sheet|"
                          r"acronym|mnemonic|analogy|checklist|step[- ]by[- ]step|in (yoruba|igbo|hausa|pidgin|french|spanish|swahili|arabic)|"
                          r"in \d+ (words|sentences|lines|points)|under \d+ words|word limit)\b", re.I)


TEACH = re.compile(r"\b(teach|tutor|walk me through|go through|take me through|lecture|study|learn|start( the)? (lesson|course)|start|begin|explain)\b", re.I)
FILEWORDS = re.compile(r"\b(slides?|notes?|documents?|files?|pdf|lectures?|materials?|textbook|chapters?|courses?|classes|class|modules?|uploaded|handout|everything|all of it|the whole thing)\b", re.I)
CONTINUE = re.compile(r"^\s*(ok(ay)?[, ]*)?(next( part| one)?|continue|go on|carry on|proceed|keep going|move on|yes|go ahead|i'?m ready)\s*[.!]*\s*$", re.I)


_FILLER = set(tokens("teach tutor walk through go take lecture study learn start lesson course explain me my please pls us let lets begin now can you could "
                    "uploaded upload slides slide notes document documents file files pdf materials material everything all it this these that thing whole very well good great properly thoroughly fully completely carefully clearly deeply detail details detailed easily easy step steps please pls just really so much more better best course courses class module subject topic topics")) | {"ive", "i", "ve", "s", "t", "let'", "i'm", "i've", "want", "to", "the", "a", "and", "of", "from", "now"}


@dataclass
class Intent:
    kind: str                         # qa | summary | quiz | exam | instruct | need_doc
    doc: str | None = None
    first: int | None = None
    last: int | None = None
    n: int | None = None
    style: str = "points"
    topic: str | None = None
    exam_kind: str = "exam paper"
    candidates: list = field(default_factory=list)


def _number(text: str) -> int | None:
    m = re.search(r"\b(\d{1,2})\s*(?:[a-z-]+\s+){0,2}?(questions?|mcqs?|items?|points?|bullets?|marks?)\b", text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(" + "|".join(NUM_WORDS) + r")\s*(questions?|mcqs?|items?|points?|bullets?)\b", text, re.I)
    return NUM_WORDS[m.group(1).lower()] if m else None


def _pages(text: str) -> tuple:
    m = re.search(r"\b(?:pages?|pp\.?|slides?|sections?)\s*(\d+)\s*(?:-|to|–|through|and)\s*(\d+)", text, re.I)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return min(a, b), max(a, b)
    m = re.search(r"\b(?:page|slide|section)\s*(\d+)\b", text, re.I)
    return (int(m.group(1)), int(m.group(1))) if m else (None, None)


def _doc(text: str, docs: list) -> tuple:
    """(doc or None, candidates). A file counts as named when most of its name's words appear in the request."""
    t = set(tokens(text))
    best, hits = None, []
    for d in docs:
        words = [w for w in tokens(Path(d).stem.replace("_", " ").replace("-", " ")) if len(w) > 2]
        if words and sum(w in t for w in words) >= max(1, (len(words) + 1) // 2):
            hits.append(d)
    if len(hits) == 1:
        return hits[0], docs
    if len(docs) == 1:
        return docs[0], docs
    return best, docs


def _topic(text: str) -> str | None:
    m = re.search(r"\b(?:on|about|covering|from|regarding|for|of)\s+(?:the\s+)?(?:topic\s+|chapter\s+|section\s+)?(.{3,80}?)(?:[.?!]|$| using| with| in \d| and give| and make)", text, re.I)
    if not m:
        return None
    t = re.sub(r"\b(my|the|this|these|those|uploaded|file|files|notes?|document|pdf|slides?|material|materials)\b", " ", m.group(1), flags=re.I)
    t = " ".join(t.split())
    return t if len(tokens(t)) >= 1 else None


def _style(text: str) -> str:
    if re.search(r"\b(simple|simply|beginner|eli5|like i'?m (5|five|10|ten)|easy words|plain)\b", text, re.I):
        return "simple"
    if re.search(r"\b(study notes|revision notes|notes)\b", text, re.I):
        return "notes"
    if re.search(r"\b(short|brief|one paragraph|paragraph|tl;?dr|quick)\b", text, re.I):
        return "short"
    if re.search(r"\b(bullets?|key points|main points|points)\b", text, re.I):
        return "points"
    return "notes"                     # by default a summary is written as readable study notes, topic by topic


def route(text: str, docs: list) -> Intent:
    t = text.strip()
    doc, cands = _doc(t, docs)
    first, last = _pages(t)
    n = _number(t)
    if EXAM.search(t) and not re.search(r"\bquiz me\b|\btest me\b", t, re.I):
        kind = "assignment" if re.search(r"assignment|homework", t, re.I) else "revision sheet" if re.search(r"revision", t, re.I) else "exam paper"
        return Intent("exam", doc, first, last, n, topic=_topic(t), exam_kind=kind, candidates=cands)
    if QUIZ.search(t):
        return Intent("quiz", doc, first, last, n, topic=_topic(t), candidates=cands)
    if SUMMARY.search(t):
        if doc is None and len(docs) > 1:
            return Intent("need_doc", candidates=cands, style=_style(t), first=first, last=last)
        return Intent("summary", doc, first, last, n, style=_style(t), topic=_topic(t), candidates=cands)
    bare = TEACH.search(t) and not [w for w in tokens(t) if w not in _FILLER]          # "teach me", "please explain", "let's start"
    if TEACH.search(t) and not FORMAT_WORDS.search(t) and (FILEWORDS.search(t) or named(t, doc or "") or bare) and not re.search(r"\b(like i'?m|in (yoruba|igbo|hausa|pidgin|french))\b", t, re.I):
        if doc is None and len(docs) > 1:
            return Intent("need_doc", candidates=cands, style="teach")
        return Intent("teach", doc, first, last, candidates=cands)
    if INSTRUCT_VERB.search(t) or FORMAT_WORDS.search(t):
        return Intent("instruct", doc, first, last, n, topic=_topic(t), candidates=cands)
    return Intent("qa", doc, first, last, n, topic=_topic(t), candidates=cands)


def named(text: str, doc: str) -> bool:
    words = [w for w in tokens(Path(doc).stem.replace("_", " ").replace("-", " ")) if len(w) > 2]
    t = set(tokens(text))
    return bool(words) and sum(w in t for w in words) >= max(1, (len(words) + 1) // 2)


# ---- following a free-form instruction -----------------------------------------------------------------------

WHOLE = re.compile(r"\b(whole|entire|all of|everything|my notes|the notes|this (file|document|pdf|chapter)|the (file|document|pdf))\b", re.I)
MAX_WORDS = 5500


def gather(index: Index, text: str, intent: Intent, docs_filter: list | None = None, k: int = 8) -> list:
    """The passages the instruction should be done from: a file that was named or a page range (up to a size limit), else the best matches."""
    if intent.doc and (intent.first or WHOLE.search(text) or (len(index.docs()) > 1 and named(text, intent.doc)) or len(index.docs()) == 1 and not intent.topic):
        out, n = [], 0
        for c in index.chunks:
            if c.doc != intent.doc or (intent.first and c.number < intent.first) or (intent.last and c.number > intent.last):
                continue
            if n + c.words > MAX_WORDS:
                break
            out.append(c)
            n += c.words
        if out:
            return out
    only = [intent.doc] if intent.doc and len(index.docs()) > 1 else docs_filter
    q = text if len(tokens(text)) >= 2 else (intent.topic or text)
    hits = [h.chunk for h in index.search(q, k=k, docs=only)]
    if not hits:                                          # nothing matched the wording: work from the start of the chosen file(s)
        pool = [c for c in index.chunks if not only or c.doc in only]
        hits, n = [], 0
        for c in pool:
            if n + c.words > 2500:
                break
            hits.append(c)
            n += c.words
    return hits


def instruct_messages(text: str, chunks: list, level: str, strict: bool, history: list, mode: str = "instruct", notes: str = "") -> list:
    lvl = prompts.LEVELS.get(level, prompts.LEVELS["student"])
    if mode == "teach":
        general = ("Do not add outside technical facts." if strict else "You may add a short, clearly labelled extra note from general knowledge when it truly helps, starting 'Beyond your lecture:'.")
        sysmsg = prompts.TEACH.format(general_rule=general, level=lvl)
    else:
        general = ("Use ONLY the sources for facts. Do not add outside knowledge." if strict else
                   "Facts come from the sources. You may add a little general knowledge where it clearly helps, but put it in a sentence starting 'Beyond your materials:' with no source number.")
        sysmsg = prompts.INSTRUCT.format(general_rule=general, level=lvl)
    sysmsg += "\n\nSOURCES:\n" + "\n\n".join(f"[{i}] ({c.cite})\n{c.text}" for i, c in enumerate(chunks, 1))
    if notes:
        sysmsg += "\n\n" + notes
    return [{"role": "system", "content": sysmsg}] + history[-4:] + [{"role": "user", "content": text}]


def finish_instruct(raw: str, chunks: list) -> dict:
    clean, used, bad = check_citations(raw, len(chunks))
    return {"text": clean, "cited": used, "sources": [(i, chunks[i - 1]) for i in used], "bad_cites": bad}
