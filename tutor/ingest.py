"""Reading study materials (PDF, Word, PowerPoint, text) into pages and searchable chunks, keeping page / slide numbers
so every answer can point back to where it came from."""
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

CHUNK_WORDS = 150
OVERLAP_WORDS = 30


@dataclass
class Page:
    doc: str
    number: int            # page, slide or section number (1-based)
    kind: str              # "page" | "slide" | "section" | "part"
    text: str
    heading: str = ""


@dataclass
class Chunk:
    id: int
    doc: str
    number: int
    kind: str
    heading: str
    text: str
    words: int = field(default=0)

    @property
    def cite(self) -> str:
        where = {"page": f"p. {self.number}", "slide": f"slide {self.number}"}.get(self.kind)
        if where is None:
            where = f"section {self.number}" + (f" ({self.heading})" if self.heading else "")
        return f"{self.doc}, {where}"


class IngestError(Exception):
    pass


def clean_heading(h: str) -> str:
    h = re.sub(r"^\s*(chapter|section|unit|topic)?\s*\d+(\.\d+)*[.):]?\s*", "", h, flags=re.I).strip(" -:–—")
    return h[:80]


def _guess_heading(text: str) -> str:
    for line in text.strip().split("\n")[:3]:
        line = line.strip()
        if 3 <= len(line) <= 80 and not line.endswith((".", ",", ";")) and len(line.split()) <= 12:
            return clean_heading(line)
    return ""


def unwrap(text: str) -> str:
    """PDF text comes with a line break at every visual line end. Join the lines of one paragraph, keep real breaks."""
    lines = text.replace("\r", "").split("\n")
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            out.append("")
        elif out and out[-1] and not out[-1].endswith((".", "!", "?", ":")) and (len(out[-1]) > 55 or ln[:1].islower()):
            out[-1] += " " + ln
        else:
            out.append(ln)
    return "\n".join(out)


def _pdf(data: bytes, name: str) -> list:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        out = []
        for i, pg in enumerate(reader.pages, 1):
            t = unwrap((pg.extract_text() or "").replace("\x00", ""))
            if t.strip():
                out.append(Page(name, i, "page", t, _guess_heading(t)))
        return out
    except Exception as e:
        raise IngestError(f"Could not read {name}: {e}")


def _docx(data: bytes, name: str) -> list:
    from docx import Document
    try:
        d = Document(io.BytesIO(data))
    except Exception as e:
        raise IngestError(f"Could not read {name}: {e}")
    sections, head, buf = [], "", []
    for p in d.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        if p.style.name.lower().startswith(("heading", "title")):
            if buf:
                sections.append((head, buf))
            head, buf = clean_heading(txt), []
        else:
            buf.append(txt)
    for t in d.tables:                                   # tables become tab-free text rows
        for row in t.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                buf.append(" | ".join(cells))
    if buf:
        sections.append((head, buf))
    return [Page(name, i, "section", "\n".join(b), h) for i, (h, b) in enumerate(sections, 1)]


def _pptx(data: bytes, name: str) -> list:
    from pptx import Presentation
    try:
        prs = Presentation(io.BytesIO(data))
    except Exception as e:
        raise IngestError(f"Could not read {name}: {e}")
    out = []
    for i, slide in enumerate(prs.slides, 1):
        title = slide.shapes.title.text.strip() if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ""
        lines = []
        for sh in slide.shapes:
            if sh.has_text_frame and sh != slide.shapes.title:
                lines += [p.text.strip() for p in sh.text_frame.paragraphs if p.text.strip()]
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            n = slide.notes_slide.notes_text_frame.text.strip()
            if n:
                lines.append(n)
        text = "\n".join(([title] if title else []) + lines)
        if text.strip():
            out.append(Page(name, i, "slide", text, clean_heading(title)))
    return out


def _txt(data: bytes, name: str) -> list:
    text = data.decode("utf-8", "ignore")
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, buf, n = [], [], 0
    for p in paras:
        buf.append(p)
        n += len(p.split())
        if n >= 300:
            out.append("\n\n".join(buf)); buf, n = [], 0
    if buf:
        out.append("\n\n".join(buf))
    return [Page(name, i, "part", t, _guess_heading(t)) for i, t in enumerate(out, 1)]


LOADERS = {".pdf": _pdf, ".docx": _docx, ".pptx": _pptx, ".txt": _txt, ".md": _txt}


def load(name: str, data: bytes) -> tuple:
    """Returns (pages, warnings). Raises IngestError for unreadable or unsupported files."""
    ext = Path(name).suffix.lower()
    if ext not in LOADERS:
        raise IngestError(f"{name}: unsupported file type. Use PDF, DOCX, PPTX, TXT or MD.")
    pages = LOADERS[ext](data, name)
    warnings = []
    if not pages:
        warnings.append(f"No readable text found in {name}. If it is a scanned document or photos of pages, it needs OCR first.")
    return pages, warnings


def _sentences(text: str) -> list:
    text = re.sub(r"[ \t]+", " ", text).strip()
    text = re.sub(r"(?m)^\s*\d+(\.\d+)*[.)]\s+(?=[A-Za-z])", "", text)        # drop heading numbers like "2. "
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_pages(pages: list, start_id: int = 0, target: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list:
    """Split each page into overlapping chunks of about `target` words on sentence boundaries. A chunk never crosses a page."""
    chunks, cid = [], start_id
    for pg in pages:
        sents = _sentences(pg.text)
        if sents and pg.heading and len(sents[0].split()) <= 12 and clean_heading(sents[0]) == pg.heading and len(sents) > 1:
            sents = sents[1:]                                          # the heading is stored separately
        cur, n, i = [], 0, 0
        while i < len(sents):
            s = sents[i]
            w = len(s.split())
            if cur and n + w > target:
                chunks.append(Chunk(cid, pg.doc, pg.number, pg.kind, pg.heading, " ".join(cur), n)); cid += 1
                tail, tn = [], 0                                     # carry the last sentences over as overlap
                for t in reversed(cur):
                    tn += len(t.split())
                    tail.insert(0, t)
                    if tn >= overlap:
                        break
                cur, n = (tail, tn) if tn < n else ([], 0)
            cur.append(s); n += w; i += 1
        if cur:
            chunks.append(Chunk(cid, pg.doc, pg.number, pg.kind, pg.heading, " ".join(cur), n)); cid += 1
    return chunks
