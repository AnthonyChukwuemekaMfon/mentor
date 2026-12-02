"""Stand-ins so the whole app can be driven end to end without Google or a browser."""
import json
import re



class FakeGemini:
    """A scripted 'Gemini'. It answers by looking at the instruction it was given, and keeps every prompt so tests can read them."""
    calls: list = []
    key = "fake"

    def __init__(self, key="", model=None, **kw):
        self.key = key or "fake"

    def status(self):
        return "ready"

    def stream(self, messages, temperature=None, max_tokens=None, grounding=False):
        FakeGemini.calls.append(messages)
        text = self.reply(messages)
        for i in range(0, len(text), 40):
            yield text[i:i + 40]

    @staticmethod
    def reply(msgs) -> str:
        system, user = msgs[0]["content"], msgs[-1]["content"]
        if user.startswith("The student was asked this check question"):
            ans = user.split("They answered:")[1].lower()
            if "scarcity" in ans or "limited" in ans or "next best" in ans:
                return "CORRECT: Yes, that is exactly it [1]. Ready for the next part?"
            if "no idea" in ans or "don't know" in ans:
                return "NOT YET: That's okay, nobody gets it first time. The notes say resources are limited [1]. Try once more."
            return "PARTLY: You have part of it [1]. The missing piece is that wants are unlimited [1]."
        if "FIRST TWO ideas" in user:
            return "Idea one is simple [1]. Idea two builds on it [2].\n\nCheck yourself: What is the first idea we just looked at?"
        if user.startswith("Explain part") or user.startswith("Give me one or two different"):
            return "Here it is in simpler words [1].\n\n### Check yourself\nWhat is one thing you remember from this part?"
        if user.startswith("Teach me part"):
            return "### What you'll learn\n- the basics [1]\n\n### Check yourself\nIn your own words, what is scarcity? [1]"
        if '"in_notes"' in system:
            src = re.search(r"\[1\] \([^)]*\)\n(.+?)(?:\n\n\[2\]|$)", system, re.S)
            quote = " ".join(src.group(1).split()[:12]) if src else ""
            return json.dumps({"in_notes": True, "answer": [{"claim": quote, "source": 1, "quote": quote}], "analogy": "", "check": "What did you learn?"})
        return "A plain answer [1]."


class NoEngine(FakeGemini):
    """No key: the app falls back to search-only mode."""
    def status(self):
        return "no_key"


class NoEmbedder:
    def __init__(self, key="", **kw):
        self.key, self.error = key, None

    def docs(self, texts):
        raise RuntimeError("no network in tests")

    def query(self, text):
        raise RuntimeError("no network in tests")


class FakeBrowser:
    """Stands in for the localStorage frame: same arguments in, same answer out, and the value survives new sessions."""
    def __init__(self):
        self.value, self.writes, self.clears = None, 0, 0
        self._wid = self._cid = None

    def sync(self, write=None, write_id=None, clear_id=None, key="x"):
        if clear_id and clear_id != self._cid:
            self._cid, self.value, self.clears = clear_id, None, self.clears + 1
        if isinstance(write, str) and write_id and write_id != self._wid:
            self._wid, self.value, self.writes = write_id, write, self.writes + 1
        return {"blob": self.value, "ack": self._wid, "clear_ack": self._cid, "ok": True}


def no_rerun(monkeypatch):
    """AppTest keeps stale buttons from the run that st.rerun() interrupts and then fires them. Skip the rerun: the next run draws the same screen."""
    import streamlit
    monkeypatch.setattr(streamlit, "rerun", lambda *a, **k: None)


def labels(at):
    return [b.label for b in at.button]


def settle(at):
    """Draw once more from the saved state, as a real page would after the app's own st.rerun()."""
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, text):
    b = next(b for b in at.button if text in b.label)
    b.click()
    at.run()
    return settle(at)


def say(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return settle(at)


def transcript(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def said(at) -> list:
    """What Mentora has said so far, as plain strings."""
    return [m["content"] for m in at.session_state["history"] if m["role"] == "assistant"]


def lessons_prompts():
    return [m[-1]["content"] for m in FakeGemini.calls]


def begin(at):
    """From the home page: press Get started, then load the sample notes."""
    if any(b.label.startswith("Get started") for b in at.button):
        click(at, "Get started")
    return click(at, "Or try it with sample notes")
