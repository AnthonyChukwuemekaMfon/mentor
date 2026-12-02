"""Carrying on where the student stopped, using the browser's own localStorage.

What is saved (one small value, compressed): the chat text, the lesson and the part they were on, what they find hard, how they
have been coping, and, on a shared site where the server keeps nothing, the text of their uploaded files so the library comes back.
Format: compact JSON, then zlib, then base64url, prefixed `m1.`. Typical notes shrink to a few tens of kilobytes.

Everything read back from the browser is untrusted (anyone can edit their own localStorage), so `unpack` rebuilds each field
from a whitelist with type and size limits and ignores the rest. Pure Python, no Streamlit.
"""
import base64
import json
import zlib
from datetime import datetime, timezone

from . import ingest, learner

VERSION = 1
PREFIX = "m1."
MAX_MESSAGES = 40
MAX_CHARS = 3000                  # per message
MAX_PACKED = 900_000              # characters of the stored value; browsers allow about 5 MB per site, counted in 2-byte characters
MAX_INFLATED = 12_000_000         # refuse anything that expands past this (a zip bomb in the browser's storage)
MAX_AGE_DAYS = 60
MAX_DOCS, MAX_PAGES, PAGE_CHARS = 10, 1500, 30_000
KINDS = ("page", "slide", "section", "part")
VIEWS = ("Chat", "Summarize", "Quiz", "Exams", "Progress")
LEVELS = ("simple", "student", "advanced")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _msg(m: dict) -> dict:
    """Only the text parts of a message. Sources and quote checks hold document objects and are not worth keeping."""
    out = {"r": "u" if m.get("role") == "user" else "a", "c": str(m.get("content", ""))[:MAX_CHARS]}
    if out["r"] == "a":
        if m.get("support") in ("high", "medium", "general", "low", "none"):
            out["s"] = m["support"]
        if m.get("answers"):
            out["a"] = str(m["answers"])[:MAX_CHARS]
        if m.get("note"):
            out["n"] = str(m["note"])[:300]
        if m.get("menu"):
            out["m"] = str(m["menu"])[:120]
        ctl = m.get("ctl")
        if isinstance(ctl, (tuple, list)) and len(ctl) == 2:
            out["l"] = [int(ctl[0]), int(ctl[1])]
    return out


def _pages(pages: list) -> list:
    return [[p.number, (p.heading or "")[:100], p.text[:PAGE_CHARS]] for p in pages[:MAX_PAGES]]


def build(view: str, history: list, course: dict | None, tracker_json: str | None, L: dict, docs: dict | None = None,
          level: str = "student", light: bool = False) -> dict:
    """The state to keep. `docs` maps a file name to its list of ingest.Page (leave None when files are stored elsewhere)."""
    snap = {"v": VERSION, "ts": _now().strftime("%Y-%m-%dT%H:%M:%SZ"), "view": view, "lvl": level, "light": bool(light),
            "h": [_msg(m) for m in history[-MAX_MESSAGES:]], "L": L}
    if course and course.get("doc"):
        snap["course"] = {"doc": str(course["doc"])[:120], "i": int(course.get("i", 0))}
    if tracker_json:
        snap["tr"] = tracker_json
    if docs:
        snap["docs"] = {name[:120]: {"k": pages[0].kind, "p": _pages(pages)} for name, pages in list(docs.items())[:MAX_DOCS] if pages}
    return snap


def pack(snap: dict) -> tuple:
    """(blob, names of files that did not fit). Drops the biggest files first, then the oldest messages, until it fits."""
    dropped = []
    snap = dict(snap)
    while True:
        raw = json.dumps(snap, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        blob = PREFIX + base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode("ascii")
        if len(blob) <= MAX_PACKED:
            return blob, dropped
        docs = dict(snap.get("docs") or {})
        if docs:
            big = max(docs, key=lambda k: len(json.dumps(docs[k])))
            dropped.append(big)
            docs.pop(big)
            snap["docs"] = docs
        elif len(snap.get("h", [])) > 4:
            snap["h"] = snap["h"][len(snap["h"]) // 4:]
        else:
            snap.pop("tr", None)
            snap["h"] = snap.get("h", [])[-2:]
            blob = PREFIX + base64.urlsafe_b64encode(zlib.compress(json.dumps(snap, separators=(",", ":")).encode(), 9)).decode("ascii")
            return blob[:MAX_PACKED] if len(blob) > MAX_PACKED else blob, dropped


def _int(x, lo, hi, d=0):
    try:
        return min(hi, max(lo, int(x)))
    except (TypeError, ValueError):
        return d


def _text(x, n) -> str:
    return x[:n] if isinstance(x, str) else ""


def unpack(blob) -> dict | None:
    """Check and rebuild a saved state. None when it is missing, damaged, too old or from an unknown version."""
    if not isinstance(blob, str) or not blob.startswith(PREFIX) or len(blob) > MAX_PACKED * 2:
        return None
    try:
        d = zlib.decompressobj()
        raw = d.decompress(base64.urlsafe_b64decode(blob[len(PREFIX):].encode("ascii")), MAX_INFLATED)
        if d.unconsumed_tail or not d.eof:                    # too big once expanded, or cut off in the middle
            return None
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("v") != VERSION:
        return None
    try:
        ts = datetime.strptime(str(data.get("ts")), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    age = (_now() - ts).total_seconds() / 86400
    if age > MAX_AGE_DAYS or age < -1:
        return None
    hist = []
    for m in (data.get("h") if isinstance(data.get("h"), list) else [])[-MAX_MESSAGES:]:
        if not isinstance(m, dict) or not isinstance(m.get("c"), str):
            continue
        rec = {"role": "user" if m.get("r") == "u" else "assistant", "content": m["c"][:MAX_CHARS]}
        if rec["role"] == "assistant":
            if m.get("s") in ("high", "medium", "general", "low", "none"):
                rec["support"] = m["s"]
            for k, key, n in (("a", "answers", MAX_CHARS), ("n", "note", 300), ("m", "menu", 120)):
                if isinstance(m.get(k), str):
                    rec[key] = m[k][:n]
            if isinstance(m.get("l"), list) and len(m["l"]) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in m["l"]) \
                    and 0 <= m["l"][0] < m["l"][1] <= 999:                    # the progress bar divides by the second number
                rec["ctl"] = (m["l"][0], m["l"][1])
        hist.append(rec)
    for i, m in enumerate(hist):
        m["id"] = i
    docs = {}
    if isinstance(data.get("docs"), dict):
        for name, v in list(data["docs"].items())[:MAX_DOCS]:
            if not isinstance(v, dict) or not isinstance(v.get("p"), list) or v.get("k") not in KINDS:
                continue
            pages = []
            for p in v["p"][:MAX_PAGES]:
                if isinstance(p, list) and len(p) == 3 and isinstance(p[2], str) and p[2].strip():
                    pages.append(ingest.Page(_text(name, 120), _int(p[0], 0, 100_000), v["k"], p[2][:PAGE_CHARS], _text(p[1], 100)))
            if pages:
                docs[_text(name, 120)] = pages
    course = None
    if isinstance(data.get("course"), dict) and isinstance(data["course"].get("doc"), str):
        course = {"doc": data["course"]["doc"][:120], "i": _int(data["course"].get("i"), 0, 999)}
    return {"ts": ts, "view": data.get("view") if data.get("view") in VIEWS else "Chat", "lvl": data.get("lvl") if data.get("lvl") in LEVELS else "student",
            "light": bool(data.get("light")), "h": hist, "course": course, "tr": _text(data.get("tr"), 200_000) or None,
            "L": learner.sanitize(data.get("L")), "docs": docs}


def signature(snap: dict) -> str:
    """What changed, ignoring the clock, so an unchanged session is never written again."""
    return json.dumps({**snap, "ts": ""}, sort_keys=True, ensure_ascii=False, default=str)


def days_ago(snap: dict) -> int:
    return max(0, int((_now() - snap["ts"]).total_seconds() // 86400))


def when(snap: dict) -> str:
    n = days_ago(snap)
    return "earlier today" if n == 0 else "yesterday" if n == 1 else f"{n} days ago"


def preview(snap: dict) -> str:
    """One line about where the student was, for the 'welcome back' card."""
    c = snap.get("course")
    if c:
        stem = c["doc"].rsplit(".", 1)[0].replace("_", " ")
        return f"{stem}, part {c['i'] + 1}"
    last = next((m["content"] for m in reversed(snap["h"]) if m["role"] == "user"), "")
    return (last[:80] + "...") if len(last) > 80 else last
