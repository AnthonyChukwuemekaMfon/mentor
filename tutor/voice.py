"""Voice in and out, done in the browser (Web Speech API): no key, no server, nothing recorded or stored by Mentora.

assistant() is one component that listens (tap the orb or mic, press Done), shows and reads the answer aloud in a male or female
voice, with the words appearing as they are spoken, then listens again. Listening and speaking share one browser frame on purpose,
so that tapping the mic also lets the browser play sound afterwards."""
import re
from pathlib import Path

import streamlit.components.v1 as components

_bar = components.declare_component("mentora_assistant", path=str(Path(__file__).resolve().parent.parent / "components" / "assistant"))
_EMOJI = re.compile("[\U0001F000-\U0001FFFF☀-➿️‍]")


def speakable(text: str) -> str:
    """Text as it should be read aloud: no emoji, markdown marks, table pipes or source numbers."""
    t = _EMOJI.sub("", text or "")
    t = re.sub(r"\[\d+\]|\[p\. ?\d+\]|[*_`#>]", "", t)
    t = re.sub(r"(?m)^\s*\|?[\s:|-]{3,}\|?\s*$", "", t)                  # table rule lines
    lines = []
    for ln in t.split("\n"):
        ln = ln.replace("|", ", ").strip(" ,")
        ln = re.sub(r"^\s*(\d+[.)]|[-•])\s+", "", ln).strip()
        if ln:
            lines.append(ln if ln[-1] in ".!?:;" else ln + ".")
    out = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return out if len(out) <= 1800 else out[:1800].rsplit(". ", 1)[0] + ". The rest is written on your screen."


def assistant(lang: str, voice: str, rate: float, speak: str = "", speak_id=None, mode: str = "talk", key: str = "mentora_voice", theme: str = "dark"):
    """mode "talk": full voice conversation (orb). Returns {'text', 'id'} when the student has said something new, else None."""
    return _bar(lang=lang, voice=voice, rate=rate, listen=True, speak_on=True, continuous=True, mode=mode, final=False,
                speak=speakable(speak), speak_id=speak_id, theme=theme, key=key, default=None)
