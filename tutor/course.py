"""Teaching a long file gradually: split it into parts of a size that can be taken in at once, then teach one part at a time."""
import re
from dataclasses import dataclass

TARGET, MAXW, MINW = 650, 1000, 300
_JUNK = re.compile(r"[^A-Za-z\s\-&',:]")


def good_heading(h: str) -> bool:
    """A heading worth showing: not a formula or a line of symbols."""
    h = (h or "").strip()
    if not 3 <= len(h) <= 70:
        return False
    return len(_JUNK.findall(h)) / len(h) < 0.12 and sum(c.isalpha() for c in h) >= 3


@dataclass
class Part:
    title: str
    chunks: list
    label: str            # "slides 3-7"
    words: int


def _label(chunks: list) -> str:
    a, b = chunks[0].number, chunks[-1].number
    unit = {"page": "page", "slide": "slide"}.get(chunks[0].kind, "section")
    return f"{unit} {a}" if a == b else f"{unit}s {a}-{b}"


def plan_course(index, doc: str, target: int = TARGET) -> list:
    """Parts in reading order. A part closes at a change of heading once it is big enough, or when it reaches the size cap."""
    chunks = [c for c in index.chunks if c.doc == doc]
    parts, cur, words = [], [], 0

    def close():
        nonlocal cur, words
        if cur:
            heads = [c.heading for c in cur if good_heading(c.heading)]
            title = heads[0] if heads else _label(cur).capitalize()
            parts.append(Part(title, cur, _label(cur), words))
        cur, words = [], 0

    for c in chunks:
        if cur and (words + c.words > MAXW or (words >= MINW and c.heading and c.heading != cur[-1].heading and words >= target * 0.7)):
            close()
        cur.append(c)
        words += c.words
        if words >= target and len(cur) > 0 and words >= MAXW:
            close()
    close()
    if len(parts) > 1 and parts[-1].words < MINW // 2:            # no tiny tail: fold it into the part before
        t = parts.pop()
        parts[-1].chunks += t.chunks
        parts[-1].words += t.words
        parts[-1].label = _label(parts[-1].chunks)
    return parts


def outline_md(parts: list, current: int | None = None) -> str:
    return "\n".join(f"{'**' if i == current else ''}{i + 1}. {p.title} ({p.label}){'**  ← you are here' if i == current else ''}" for i, p in enumerate(parts))


def part_instruction(i: int, n: int, p: Part) -> str:
    return (f"Teach me part {i + 1} of {n} of this material ('{p.title}', {p.label}) step by step, like a patient tutor sitting next to me. "
            "Teach ONLY what is in these sources, nothing from other parts. Use this shape: "
            "a one or two sentence 'In this part' overview; then the key ideas one at a time, each explained simply in your own words with its source number, "
            "and a small worked example or analogy if the sources have one; then 'Check yourself:' with one question about this part (do not give the answer). "
            "Under 350 words, friendly, speaking to me as 'we'.")


def _sentences(text: str, limit: int = 5) -> list:
    out = []
    for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", re.sub(r"\s+", " ", text)):
        x = x.strip()
        if 35 <= len(x) <= 320 and x[-1] in ".!?":
            out.append(x)
        if len(out) >= limit:
            break
    return out


def extractive_part(i: int, n: int, p: Part) -> str:
    """Without an AI engine: the clearest sentences of each passage as plain bullets, with their pages."""
    blocks = []
    for c in p.chunks[:5]:
        sents = _sentences(c.text, 4)
        if sents:
            blocks.append(f"**{c.cite}**\n\n" + "\n".join(f"- {x}" for x in sents))
    body = "\n\n".join(blocks) or "\n\n".join(f"**{c.cite}**\n\n{c.text[:400]}" for c in p.chunks[:3])
    return (f"### Part {i + 1} of {n}: {p.title}\n\nNo AI engine is connected, so this is the key wording of this part straight from your file, without explanation. "
            f"Once Gemini is connected, Mentora will teach this part step by step in simple words, with examples.\n\n{body}")
