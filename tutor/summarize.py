"""Summaries of whole documents, with page references, and an optional "what has changed since these notes were written" check
that uses Gemini with Google Search. Web information is always kept separate from the notes and shown with its source links."""
import re
from pathlib import Path
from dataclasses import dataclass, field

from .index import Index, tokens

STYLES = {
    "short": ("Short summary", "Write a clear summary of about 120 to 180 words in 2 short paragraphs. Start with one sentence saying what the reader will understand after reading it."),
    "points": ("Key points", "Write 8 to 12 bullet points, one line each, ordered the way the material is taught."),
    "notes": ("Study notes", "Write easy-to-read study notes for a student as a mini lesson. Open with '## What you will achieve' (2 or 3 bullets: what the student will understand or be able to do by the end), "
                              "then '## Picture this' (a short everyday scenario of 3 to 4 sentences, with no source label, that shows why the topic matters). Then use short headings in the order of the material. Under each heading, for every key idea give: "
                              "the idea in one simple sentence, the exam-style definition if the notes give one, and a small example if the notes contain one. "
                              "Define technical words in plain English the first time. Finish with 'Key terms' (term: meaning), 'Quick recap' (3 to 5 bullets) and 'Likely exam questions' (4 questions)."),
    "simple": ("Explain it simply", "Explain the main ideas in plain everyday language for a beginner. Open with what the reader will understand by the end, then a short everyday scenario, then each idea with one simple example or analogy."),
}
WORDS_PER_BATCH, MAX_BATCHES = 3500, 14


@dataclass
class Result:
    text: str
    mode: str                         # "ai" | "extractive"
    pages_used: int = 0
    pages_total: int = 0
    truncated: bool = False
    warnings: list = field(default_factory=list)


def doc_pages(index: Index, doc: str, first: int | None = None, last: int | None = None) -> list:
    """[(label, number, text)] in reading order. Label like 'p. 4' or 'slide 3'."""
    by: dict = {}
    for c in index.chunks:
        if c.doc != doc or (first and c.number < first) or (last and c.number > last):
            continue
        label = {"page": f"p. {c.number}", "slide": f"slide {c.number}"}.get(c.kind, f"section {c.number}")
        by.setdefault((c.number, label), []).append(c.text)
    return [(label, n, " ".join(txts)) for (n, label), txts in sorted(by.items())]


def _batches(pages: list) -> list:
    out, cur, n = [], [], 0
    for label, _, text in pages:
        w = len(text.split())
        if cur and n + w > WORDS_PER_BATCH:
            out.append(cur); cur, n = [], 0
        cur.append((label, text)); n += w
    if cur:
        out.append(cur)
    return out


def _block(batch: list) -> str:
    return "\n\n".join(f"[{label}]\n{text}" for label, text in batch)


_CITE = re.compile(r"\[((?:p\. |slide |section )\d+(?:\s*[,–-]\s*(?:p\. |slide |section )?\d+)*)\]")


def clean_cites(text: str, valid: set) -> str:
    """Drop any line that cites a page that does not exist in the document: an invented reference means the line is not trustworthy."""
    keep = []
    for line in text.split("\n"):
        labels = [l for m in _CITE.finditer(line) for l in re.findall(r"(?:p\. |slide |section )\d+", m.group(0))]
        if labels and not all(l in valid for l in labels):
            continue
        keep.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()


def extractive(pages: list, style: str, k: int = 8) -> str:
    """No-AI summary: the most central sentences of the document, in reading order, each with its page."""
    sents = []
    for label, _, text in pages:
        for s in re.split(r"(?<=[.!?])\s+|\n+", text):
            if 6 <= len(s.split()) <= 45:
                sents.append((label, s.strip()))
    if not sents:
        return "There is not enough text in this file to summarise."
    freq: dict = {}
    for _, s in sents:
        for t in set(tokens(s)):
            freq[t] = freq.get(t, 0) + 1
    scored = [(sum(freq[t] for t in set(tokens(s))) / (len(s.split()) ** 0.7), i) for i, (_, s) in enumerate(sents)]
    top = sorted(sorted(scored, reverse=True)[:k if style != "short" else 5], key=lambda x: x[1])
    lines = [f"{sents[i][1]} [{sents[i][0]}]" for _, i in top]
    return ("\n".join(f"- {l}" for l in lines)) if style != "short" else " ".join(lines)


_DEF = re.compile(r"^(?P<term>[A-Z][A-Za-z0-9\-/ ()]{2,45}?)\s+(?:is|are|refers to|means|is called|is known as)\s+(?P<rest>.{20,})$")
_DEFWORDS = re.compile(r"\b(is|are) (a|an|the)\b|refers to|defined as|is called|known as|is used to|are used to|means that", re.I)
_BORING = re.compile(r"learning objectives|by the end|students should|this week|last week|in this lecture|agenda|outline|references|acknowledg|copyright|"
                     r"exercise|assignment|quiz|figure \d|table \d|source:|http|www\.", re.I)
_GENERIC = re.compile(r"^(detailed )?(lecture )?(notes|summary|introduction|overview|agenda|outline|references|contents)$|^learning objectives$", re.I)


def _clean_sentence(x: str) -> str:
    x = re.sub(r"\s+", " ", x).strip(" -\u2022\u25e6*")
    return x


def _good_sentence(x: str) -> bool:
    w = x.split()
    if not 7 <= len(w) <= 40 or not x[0].isupper() or x[-1] not in ".!?":
        return False
    if _BORING.search(x):
        return False
    letters = sum(c.isalpha() for c in x)
    return letters / len(x) > 0.72


def _topic_groups(index: Index, doc: str, first, last) -> list:
    """[(title or None, [chunks])] in reading order: consecutive chunks that share a heading form one topic."""
    from .course import good_heading
    groups: list = []
    for c in index.chunks:
        if c.doc != doc or (first and c.number < first) or (last and c.number > last):
            continue
        h = c.heading if good_heading(c.heading) and not _GENERIC.match(c.heading.strip()) else None
        if groups and (h is None or h == groups[-1][0]):
            groups[-1][1].append(c)
        else:
            groups.append([h, [c]])
    merged: list = []
    for h, cs in groups:                                       # a very small topic joins the one before it
        if merged and sum(c.words for c in cs) < 60:
            merged[-1][1].extend(cs)
        else:
            merged.append([h, cs])
    while len(merged) > 24:                                    # too many topics for a readable summary: join the smallest neighbours
        i = min(range(1, len(merged)), key=lambda k: sum(c.words for c in merged[k][1]))
        merged[i - 1][1].extend(merged[i][1])
        del merged[i]
    return merged


def topic_summary(index: Index, doc: str, style: str = "points", first=None, last=None) -> str:
    """No-AI summary written topic by topic: a heading, then the two or three sentences that best carry that topic, with its pages.
    It cannot reword anything, but it is organised the way the lecture is, and drops objectives, figure captions and formula debris."""
    groups = _topic_groups(index, doc, first, last)
    if not groups:
        return "There is not enough text in this file to summarise."
    per = 2 if style == "short" else 3
    out, titles, terms = [], [], []
    for h, cs in groups:
        text = " ".join(c.text for c in cs)
        sents = [_clean_sentence(x) for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", re.sub(r"\s+", " ", text))]
        seen_s: set = set()
        sents = [x for x in sents if _good_sentence(x) and not (x.lower() in seen_s or seen_s.add(x.lower()))]
        if not sents:
            continue
        freq: dict = {}
        for x in sents:
            for t in set(tokens(x)):
                freq[t] = freq.get(t, 0) + 1
        def score(x):
            toks = set(tokens(x))
            return sum(freq[t] for t in toks) / (len(x.split()) ** 0.6) + (2.0 if _DEFWORDS.search(x) else 0)
        best = sorted(range(len(sents)), key=lambda i: -score(sents[i]))[:per]
        chosen = [sents[i] for i in sorted(best)]
        for x in chosen:
            m = _DEF.match(x)
            if m and len(terms) < 8:
                terms.append((m.group("term").strip(), m.group("rest").strip()))
        a, b = cs[0], cs[-1]
        unit = {"page": "p.", "slide": "slide"}.get(a.kind, "section")
        where = f"{unit} {a.number}" if a.number == b.number else f"{unit} {a.number}\u2013{b.number}"
        title = h or f"{unit.replace('p.', 'Pages').capitalize() if a.number != b.number else 'Page ' + str(a.number)}"
        if h is None and a.kind == "slide":
            title = f"Slide {a.number}" if a.number == b.number else f"Slides {a.number}\u2013{b.number}"
        titles.append(h or title)
        out.append(f"### {title}\n{' '.join(chosen)} [{where}]")
    if not out:
        return "There is not enough readable text in this file to summarise."
    head = f"**{Path(doc).stem.replace('_', ' ')}** covers {len(out)} topic{'s' if len(out) != 1 else ''}: " + "; ".join(titles[:12]) + ("; \u2026" if len(titles) > 12 else "") + "."
    tail = ("\n\n### Key terms\n" + "\n".join(f"- **{t}**: {d}" for t, d in terms)) if terms and style != "short" else ""
    return head + "\n\n" + "\n\n".join(out) + tail


def summarize(index: Index, doc: str, llm, style: str = "points", first: int | None = None, last: int | None = None) -> Result:
    pages = doc_pages(index, doc, first, last)
    if not pages:
        return Result("No text found for that file or page range.", "extractive")
    valid = {label for label, _, _ in pages}
    if llm is None:
        return Result(topic_summary(index, doc, style, first, last), "extractive", len(pages), len(pages),
                      warnings=["No AI engine is connected, so this summary is built by picking the key sentences of each topic. Connect Gemini for one written in simple words."])
    batches = _batches(pages)
    trunc = len(batches) > MAX_BATCHES
    if trunc:                                                    # keep an even spread through the document rather than only the start
        step = len(batches) / MAX_BATCHES
        batches = [batches[int(i * step)] for i in range(MAX_BATCHES)]
    sysmap = ("You are summarising part of a student's study material. Use ONLY the text given. Write 5 to 10 short bullet points of the "
              "important ideas, definitions, formulas and examples. End each bullet with the page label it came from in square brackets "
              "exactly as given, like [p. 4] or [slide 3]. Do not add facts that are not in the text.")
    try:
        parts = []
        for b in batches:
            parts.append("".join(llm.stream([{"role": "system", "content": sysmap}, {"role": "user", "content": _block(b)}],
                                            temperature=0.2, max_tokens=900)).strip())
        notes = "\n".join(parts)
        if len(batches) == 1 and style == "points":
            final = notes
        else:
            sysred = ("You are writing a document summary for a student from the bullet notes below, which were taken from the document. "
                      "Use ONLY these notes. " + STYLES[style][1] + " Keep the page labels in square brackets, like [p. 4], next to the "
                      "points they support; never invent a label. No preamble.")
            final = "".join(llm.stream([{"role": "system", "content": sysred}, {"role": "user", "content": notes}],
                                       temperature=0.3, max_tokens=1800)).strip()
    except Exception as e:
        return Result(topic_summary(index, doc, style, first, last), "extractive", len(pages), len(pages),
                      warnings=[f"The AI engine did not respond ({str(e)[:80]}), so this is a basic extract instead."])
    cleaned = clean_cites(final, valid)
    if not cleaned.strip() or (len(_CITE.findall(final)) and not _CITE.search(cleaned)):
        return Result(extractive(pages, style), "extractive", len(pages), len(pages),
                      warnings=["The AI summary cited pages that do not exist in this file, so I discarded it and show a basic extract instead."])
    final = cleaned
    w = ["Long document: I summarised an even spread of it, not every page. Pick a page range to cover the rest."] if trunc else []
    return Result(final, "ai", len(pages), len(pages), trunc, w)


# ---- "what is new": Gemini + Google Search ----------------------------------------------------------------------

LATEST = (
    "You are a careful research assistant. Use Google Search to find CURRENT information about the topic below. The student's notes "
    "are summarised for context; they may be out of date.\n"
    "Write: (1) 'What has changed or is new' as 3 to 6 short bullets, each with the year or date when known; (2) 'What in the notes may be "
    "outdated or incomplete' as short bullets, or say nothing seems outdated. Only state things you found in search results; if you "
    "find nothing reliable, say so. Do not invent dates, numbers or sources. Be brief and plain."
)


def latest_update(topic: str, notes_summary: str, llm) -> dict:
    """Returns {'text', 'sources': [{'title','url'}], 'ok': bool}. Needs Gemini (Google Search grounding)."""
    if llm is None or not hasattr(llm, "last_sources"):
        return {"text": "", "sources": [], "ok": False, "why": "needs a Gemini key"}
    try:
        msgs = [{"role": "system", "content": LATEST},
                {"role": "user", "content": f"Topic: {topic}\n\nNotes summary:\n{notes_summary[:3000]}"}]
        text = "".join(llm.stream(msgs, temperature=0.2, max_tokens=900, grounding=True)).strip()
        src = list(getattr(llm, "last_sources", []))
        if text and not src:
            text += "\n\n(Google did not return any source links for this, so treat it with caution.)"
        return {"text": text, "sources": src[:8], "ok": bool(text)}
    except Exception as e:
        return {"text": "", "sources": [], "ok": False, "why": str(e)[:100]}


def to_docx(title: str, text: str, latest: dict | None = None) -> bytes:
    import io
    from docx import Document
    d = Document()
    d.add_heading(title, 0)
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith(("- ", "* ", "• ")):
            d.add_paragraph(line[2:], style="List Bullet")
        else:
            d.add_paragraph(line)
    if latest and latest.get("ok"):
        d.add_heading("From the web (not from your notes)", 1)
        for line in latest["text"].split("\n"):
            if line.strip():
                d.add_paragraph(line.strip().lstrip("-* "), style="List Bullet" if line.strip()[:1] in "-*" else None)
        for s in latest.get("sources", []):
            d.add_paragraph(f"{s['title']}: {s['url']}")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
