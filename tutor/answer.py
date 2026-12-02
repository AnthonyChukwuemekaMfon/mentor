"""Turning a question into a grounded, cited answer. Retrieval, support check, abstention and the (optional) LLM call."""
import re
from dataclasses import dataclass, field

from . import prompts
from .index import Hit, Index, contextualize, support, tokens, topic_of

CITE = re.compile(r"\[(\d+)\]")
TEACH = re.compile(r"^\s*(please\s+)?(teach|lesson on|walk me through|take me through|explain .* from scratch)\b|\bteach me\b", re.I)

ABSTAIN = ("I couldn't find that in your uploaded materials, so I won't guess. "
           "Try rephrasing, upload the file that covers it, or turn off “Only use my materials” in the sidebar to allow clearly labelled general knowledge.")


@dataclass
class Plan:
    question: str
    search_query: str
    hits: list
    level_label: str                       # none | low | medium | high
    score: float
    mode: str                              # "grounded" | "general" | "abstain"
    messages: list | None = None           # prompt for the LLM (None = extractive only)
    topics: list = field(default_factory=list)
    level_name: str = "student"
    lesson: bool = False
    notes: str = ""                        # what the tutor should know about how the student is coping (tutor/learner.py)

    @property
    def sources(self) -> list:
        return [h.chunk for h in self.hits]


def _source_block(hits: list) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.cite})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def plan(index: Index, question: str, history: list, level: str = "student", strict: bool = True, docs: list | None = None,
         use_llm: bool = True, k: int = 4, lesson: bool | None = None, search_query: str | None = None,
         let_model_judge: bool = False) -> Plan:
    """let_model_judge: weak matches are still passed on (the model must say whether they answer it, and its claims are
    verified), instead of being refused outright on keyword evidence alone. Used with verified answering."""
    last_q = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
    sq = search_query or contextualize(question, last_q)
    hits = index.search(sq, k=k, docs=docs)
    label, score = support(sq, hits)
    is_lesson = bool(TEACH.search(question)) if lesson is None else lesson
    topics = list(dict.fromkeys(topic_of(h.chunk) for h in hits[:2])) if label in ("medium", "high") else []

    judged = let_model_judge and label == "low" and bool(hits)
    if label in ("none", "low") and not judged:
        if strict or not use_llm:
            return Plan(question, sq, [], label, score, "abstain", None, [])
        msgs = [{"role": "system", "content": prompts.NO_SOURCE_GENERAL.format(level=prompts.LEVELS[level])}]
        msgs += history[-6:] + [{"role": "user", "content": question}]
        return Plan(question, sq, [], label, score, "general", msgs, [])

    sysmsg = prompts.TUTOR.format(general_rule=prompts.GENERAL_STRICT if strict else prompts.GENERAL_OPEN,
                                  level=prompts.LEVELS[level])
    if is_lesson:
        sysmsg += "\n" + prompts.LESSON
    sysmsg += "\n\nSOURCES:\n" + _source_block(hits)
    msgs = [{"role": "system", "content": sysmsg}] + history[-6:] + [{"role": "user", "content": question}] if use_llm else None
    return Plan(question, sq, hits, label, score, "grounded", msgs, topics, level, is_lesson)


# ---- extractive answer (no model needed) -----------------------------------------------------------

def _sents(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.split()) >= 4]


def extractive(p: Plan, max_sentences: int = 4) -> str:
    """The most relevant sentences from the best passages, each tagged with its source number."""
    if p.mode == "abstain" or not p.hits:
        return ABSTAIN
    q = set(tokens(p.search_query))
    scored = []
    for rank, h in enumerate(p.hits[:3], 1):
        for pos, s in enumerate(_sents(h.chunk.text)):
            t = set(tokens(s))
            overlap = len(q & t) / (len(q) or 1)
            lead = 0.15 if q & set(tokens(" ".join(s.split()[:4]))) else 0.0       # definitions usually start with the term
            scored.append((overlap + lead - 0.03 * (rank - 1) - 0.002 * pos, rank, pos, s))
    best = sorted((x for x in scored if x[0] > 0), reverse=True)[:max_sentences]
    best.sort(key=lambda x: (-round(x[0], 1), x[1], x[2]))   # strongest first, reading order among equals
    lines = [f"{s} [{rank}]" for _, rank, _, s in best]
    if not lines:
        return ABSTAIN
    return "Here is what your materials say:\n\n" + " ".join(lines)


# ---- checking what the model wrote --------------------------------------------------------------------

def check_citations(text: str, n_sources: int) -> tuple:
    """Remove source numbers that do not exist (a model can invent them). Returns (clean text, used numbers, invalid count)."""
    bad = 0

    def fix(m):
        nonlocal bad
        if 1 <= int(m.group(1)) <= n_sources:
            return m.group(0)
        bad += 1
        return ""

    clean = CITE.sub(fix, text)
    used = sorted({int(x) for x in CITE.findall(clean)})
    return re.sub(r"[ \t]{2,}", " ", clean).strip(), used, bad


def uncited_claims(text: str) -> bool:
    """True if a grounded answer of real length has no citation at all (a sign the model ignored the rules)."""
    body = re.sub(r"Check yourself:.*", "", text, flags=re.S)
    return len(body.split()) > 25 and not CITE.search(body)


def finish(p: Plan, text: str) -> dict:
    """Final answer record: cleaned text, the sources actually cited, and an honest confidence label."""
    if p.mode == "general":
        return {"text": text.strip(), "cited": [], "sources": [], "support": "general", "topics": []}
    clean, used, bad = check_citations(text, len(p.hits))
    shown = used or ([1] if p.hits else [])
    sup = p.level_label
    if uncited_claims(clean) or bad:
        sup = "medium" if sup == "high" else sup           # lower confidence when the rules were bent
    return {"text": clean, "cited": used, "sources": [(i, p.hits[i - 1].chunk) for i in shown if i <= len(p.hits)],
            "support": sup, "topics": p.topics}


def rewrite_question(question: str, history: list, llm) -> str | None:
    """Make a follow-up like "why is that bad?" a standalone question, using the model. None if it cannot."""
    if llm is None or not history:
        return None
    try:
        msgs = [{"role": "system", "content": prompts.REWRITE}] + history[-4:] + [{"role": "user", "content": question}]
        out = "".join(llm.stream(msgs, temperature=0.0, max_tokens=80)).strip().strip('"')
        return out if 3 <= len(out.split()) <= 40 and "\n" not in out else None
    except Exception:
        return None


def run(p: Plan, llm, temperature: float = 0.3):
    """Yield text pieces. Falls back to the extractive answer if there is no model or it fails before saying anything."""
    if p.mode == "abstain":
        yield ABSTAIN
        return
    if llm is None or p.messages is None:
        yield extractive(p)
        return
    started = False
    try:
        for piece in llm.stream(p.messages, temperature=temperature):
            started = True
            yield piece
    except Exception:
        if not started:
            yield extractive(p) if p.mode == "grounded" else ABSTAIN
        else:
            yield "\n\n(The connection dropped before I finished. Ask again to get the rest.)"
