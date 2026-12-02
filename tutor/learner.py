"""Knowing how the student is coping, not only what they asked.

A good tutor notices when someone is lost, tired, overwhelmed or losing heart, and changes what they do: smaller steps,
simpler words, a kind word, a break. This module keeps a small picture of that for the whole session (`state`), built from
what the student types and does (clicking "Explain simpler" twice on one part says a lot) and from quiz results.

It does NOT diagnose anything. The cues are plain English keyword rules, they miss a lot, and nobody has validated them
with students or counsellors. They only decide how gently and how slowly to teach; they never block the lessons.
Pure Python with no Streamlit, so every rule can be tested.
"""
import re

LEVEL_NAMES = ["fine", "needs care", "struggling", "in distress"]
DECAY = 0.78                                  # how fast an old worry fades, per student turn
MAX_TEXT = 600

# -- what the student says ----------------------------------------------------------------------------------------------
_CUES = {
    "confused": (1.0, r"(?:don'?t|do not|dont|doesn'?t|still not|not) (?:really )?(?:understand|get (?:it|this|that|any)|follow)|\bconfus|\bi'?m (?:so |really |totally |completely )?lost\b|\bmakes? no sense\b|\bwhat does (?:that|this) mean\b|\bwent over my head\b"),
    "overwhelmed": (1.5, r"\btoo (?:much|many|hard|difficult|fast|long)\b|\boverwhelm|\bcan'?t cope\b|\bstress(?:ed|ful)?\b|\bpanic|\banxi(?:ous|ety)\b|\bso much to (?:learn|read|study|cover)\b|\bbehind\b"),
    "selfdoubt": (1.5, r"\bi'?m (?:so |just |really )?(?:stupid|dumb|useless|hopeless|slow|not smart)\b|\bi can'?t do (?:this|it)\b|\bi'?ll (?:fail|never (?:get|pass|understand))\b|\bi never (?:get|understand|pass)\b|\bnot (?:smart|good) enough\b|\bi'?m bad at\b"),
    "tired": (1.0, r"\b(?:tired|sleepy|exhausted|can'?t focus|cannot focus|can'?t concentrate|burn(?:ed|t)? out|drained)\b"),
    "giveup": (2.0, r"\bgive up\b|\bgiving up\b|\bwhat'?s the point\b|\bi quit\b|\bforget it\b|\bi'?m done\b|\bno use\b|\bwaste of time\b"),
    "pressure": (0.5, r"\b(?:exam|test|quiz|paper)s? (?:is |are )?(?:tomorrow|tonight|today|in \d+ (?:days?|hours?))\b|\bdeadline\b|\bonly \d+ (?:days?|hours?) (?:left|to)\b|\bwrite (?:it )?(?:tomorrow|tonight)\b"),
}
_GOT_IT = re.compile(r"\bi (?:get|understand) (?:it|this|that) now\b|\bthat makes sense\b|\bnow i understand\b|\bgot it\b|\bclear now\b|\bi see now\b|\bthat helps\b|\bthat'?s clear\b", re.I)
_RX = {k: (w, re.compile(p, re.I)) for k, (w, p) in _CUES.items()}
_NEG = re.compile(r"(?:\bnot|\bno longer|\bnever|n't|\bdont|\bhardly|\bwithout)\s+(?:\w+\s+){0,2}$", re.I)

# things that mean the person may be in real danger: handled by a fixed, kind message and no AI text at all
_CRISIS = re.compile(
    r"\bkill (?:myself|my ?self)\b|\bend (?:my|it all|everything)\b(?! (?:of|with|the))|\bend my life\b|\bsuicid|\bwant(?:ed)? to die\b|\bwanna die\b|\bi(?:'?d| would) be better off (?:dead|without me)\b|"
    r"\bno reason to (?:live|go on)\b|\bhurt myself\b|\bharm myself\b|\bdon'?t want to (?:be here|live|exist)\b|\bcan'?t go on\b|\bwish i (?:was|were) (?:dead|gone)\b", re.I)

_ANSWER_START = re.compile(r"^(?:i think|maybe|is it|it'?s|it is|the answer|i guess|my answer|probably|because|they|we|you|a |an |the )", re.I)
_COMMAND = re.compile(r"^(?:next|continue|go on|repeat|simpler|outline|quiz|summar|teach|explain|make|create|write|show|give|test|stop|skip|help|what|why|how|when|where|who|can you|could you|please)\b", re.I)


def new() -> dict:
    return {"n": 0, "S": 0.0, "level": 0, "lv": [], "cues": {}, "simpler": {}, "quiz": [], "calm": 0, "last_support": -9,
            "awaiting": None, "crisis_until": -1, "parts": 0, "pressure": False, "got_it": 0, "checks": [], "breaks": 0}


def _hit(rx: re.Pattern, text: str) -> bool:
    for m in rx.finditer(text):
        if not _NEG.search(text[max(0, m.start() - 30):m.start()]):
            return True
    return False


def cues(text: str) -> dict:
    """{'confused': 1.0, ...} for the worrying signs in one message, plus 'gotit' and 'crisis' flags."""
    t = " ".join((text or "")[:MAX_TEXT].replace("’", "'").split())
    out = {k: w for k, (w, rx) in _RX.items() if _hit(rx, t)}
    if _GOT_IT.search(t):
        out["gotit"] = 1.0
    if _CRISIS.search(t):
        out["crisis"] = 1.0
    return out


# -- keeping the picture ------------------------------------------------------------------------------------------------
def _level(L: dict) -> int:
    s = L["S"]
    c = L["cues"]
    lvl = 0
    if s >= 1.5:
        lvl = 1
    if s >= 3.0 or (c.get("giveup") and c.get("selfdoubt")):
        lvl = 2
    if L["n"] <= L["crisis_until"]:
        lvl = 3 if L["n"] <= L["crisis_until"] - 4 else max(lvl, 2)     # kind and slow for a few turns after, even when calm
    return lvl


def _settle(L: dict, got_it: bool = False) -> None:
    prev = L["level"]
    new = _level(L)
    if new < prev and not got_it:
        new = prev - 1                                  # concern fades one step at a time, never in a single reply
    L["level"] = new
    L["lv"] = (L["lv"] + [new])[-12:]


def observe_text(L: dict, text: str) -> dict:
    """Read one student message. Returns the cues found (empty if nothing worrying)."""
    found = cues(text)
    L["n"] += 1
    L["S"] *= DECAY
    for k, v in found.items():
        if k in ("gotit", "crisis"):
            continue
        L["S"] += v
        L["cues"][k] = L["cues"].get(k, 0) + 1
        if k == "pressure":
            L["pressure"] = True
    if "gotit" in found:
        L["S"] = max(0.0, L["S"] - 2.5)
        L["got_it"] += 1
    if "crisis" in found:
        L["crisis_until"] = L["n"] + 8
    L["calm"] = 0 if any(k not in ("gotit", "pressure") for k in found) else L["calm"] + 1
    _settle(L, got_it="gotit" in found)
    return found


def part_key(doc: str, i: int) -> str:
    return f"{doc[:80]}#{int(i)}"


def observe_event(L: dict, kind: str, doc: str = "", i: int = 0) -> None:
    """A button the student pressed. 'simpler' and 'repeat' on the same part mean the explanation did not land."""
    if kind in ("simpler", "repeat"):
        k = part_key(doc, i)
        L["simpler"][k] = L["simpler"].get(k, 0) + 1
        L["S"] += 1.0 if kind == "simpler" else 0.7
    elif kind == "next":
        L["parts"] += 1
        L["S"] = max(0.0, L["S"] - 0.4)
    L["simpler"] = dict(list(L["simpler"].items())[-40:])
    _settle(L)


def observe_quiz(L: dict, score: float, total: int) -> None:
    """A finished quiz. A bad one adds worry in proportion; a good one eases it."""
    if total < 1:
        return
    frac = max(0.0, min(1.0, score / total))
    L["quiz"] = (L["quiz"] + [round(frac, 2)])[-5:]
    L["S"] += 2.2 * (1 - frac) if frac < 0.6 else -1.0 * (frac - 0.6)
    L["S"] = max(0.0, L["S"])
    _settle(L, got_it=frac >= 0.8)


def observe_check(L: dict, score: float) -> None:
    """The student answered a 'Check yourself' question: 1, 0.5 or 0."""
    L["checks"] = (L["checks"] + [score])[-6:]
    L["S"] = max(0.0, L["S"] + (0.8 if score <= 0 else 0.0 if score < 1 else -1.2))
    _settle(L, got_it=score >= 1)


# -- what to do about it ------------------------------------------------------------------------------------------------
def effective_level(L: dict, chosen: str) -> str:
    """The reading level to teach at: simpler whenever the student is having a hard time, never harder than they chose."""
    if L["level"] >= 1 and chosen != "simple":
        return "simple"
    return chosen


def stuck(L: dict, doc: str, i: int) -> bool:
    """True when this part has already been re-explained twice: time to change approach, not to say the same thing again."""
    return L["simpler"].get(part_key(doc, i), 0) >= 2


def trajectory(L: dict) -> str:
    lv = L["lv"]
    if len(lv) < 3:
        return "steady"
    a, b = lv[:len(lv) // 2], lv[len(lv) // 2:]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    if mb - ma >= 0.5:
        return "worsening"
    if ma - mb >= 0.5:
        return "easing"
    return "steady"


def tiny_instruction(i: int, n: int, title: str, label: str) -> str:
    return (f"The student found part {i + 1} of {n} ('{title}', {label}) hard, even after it was explained more than once. Do NOT repeat the same explanation. "
            "Teach only the FIRST TWO ideas of this part, in the smallest possible steps, each with one everyday example and its source number. "
            "Use very short sentences. Define every technical word. Then stop and ask ONE very easy question about those two ideas, without giving the answer. "
            "Under 180 words, warm and calm.")


SUPPORT = {
    "overwhelmed": ["That sounds like a lot at once, and that's okay. We'll go one small step at a time, and nothing is rushed.",
                    "It really is a lot to take in. Let's slow down and do just one idea now."],
    "selfdoubt": ["Struggling with something doesn't mean you can't do it. It usually means it needs a different explanation, so I'll try another way.",
                  "Being stuck here is normal, not a sign you're bad at this. Let's make the step smaller."],
    "confused": ["No problem, that part was not clear. I'll explain it differently.",
                 "Thanks for telling me. Let's take it more slowly."],
    "tired": ["You sound tired. A five-minute break often helps more than pushing on. We can pick up exactly where we stopped.",
              "When you're this tired, short steps work best. We can stop after this part and your place will be waiting."],
    "giveup": ["I hear you, and it's fine to feel like quitting right now. Let's not give up on the whole thing: we'll shrink it to one small piece you can finish.",
               "It's a lot of effort and it hasn't felt rewarding yet. Let's make the next step so small that it's easy to win."],
    "pressure": ["With the exam close, we'll focus on what matters most first, and I'll point you to the topics you find hardest."],
}
CRISIS_REPLY = (
    "I'm really glad you told me, and I'm taking it seriously. I'm a study tool, so I can't help with this the way a person can, and you deserve a person right now.\n\n"
    "Please reach out to someone you trust today: a friend, a family member, a teacher or a counsellor, and tell them how bad it feels. "
    "If you might hurt yourself, or you're in danger, call your local emergency number now. In many countries there is also a free crisis line you can phone or text; "
    "if you tell me where you are, I can help you find it.\n\n"
    "The studying can wait. Nothing in these notes matters more than you do. I'm here if you want to talk a little, and I won't push any lessons.")
PRESSURE_REPLY = ("With your exam close, let's use the time well. A fast plan:\n\n"
                  "1. Say **summarise** and a file name for a short revision summary.\n"
                  "2. Say **quiz me** to find what you don't know yet. It takes a few minutes.\n"
                  "3. Then I'll re-teach only what you miss, in small steps.\n\n"
                  "Tell me which topics worry you most and we'll start there.")
BREAK_LINE = "You've been working through a lot. This would be a good place to take a short break; I'll keep your place."


_SEVERITY = ("giveup", "selfdoubt", "overwhelmed", "tired", "confused", "pressure")


def support_line(L: dict, found: dict | None = None, force: bool = False) -> str | None:
    """One short kind sentence to put before the next reply, when the student showed a worry this turn.
    Not on every turn (it would sound like a script): a milder worry stays quiet for 3 turns after a line, a more serious one never does.
    `force` is for when the line IS the reply."""
    if not found or L["n"] <= L["crisis_until"]:
        return None
    for k in _SEVERITY:
        if k in found:
            rank = _SEVERITY.index(k)
            if not force and L["n"] - L["last_support"] < 3 and rank >= L.get("last_rank", 99):
                return None
            L["last_support"], L["last_rank"] = L["n"], rank
            opts = SUPPORT[k]
            return opts[L["cues"].get(k, 1) % len(opts)]
    return None


def emotional_only(text: str, found: dict) -> bool:
    """A short message that is about how the student feels, with no real question in it ("I'm so stupid, I can't do this").
    Searching the notes for it would only give a cold 'not in your notes', so Mentora answers the feeling instead."""
    t = (text or "").strip()
    return worried(found) and len(t.split()) <= 14 and not t.endswith("?")


def wants_break(L: dict) -> bool:
    """Offer a break when the student is struggling or tired, at most every 6 turns."""
    if L["level"] >= 2 and L["n"] - L.get("last_break", -9) >= 6 and (L["cues"].get("tired") or L["level"] >= 2):
        L["last_break"] = L["n"]
        L["breaks"] += 1
        return True
    return False


def llm_notes(L: dict, chosen: str = "student") -> str:
    """Notes added to the tutor prompt so the model teaches the person in front of it. Empty when all is well."""
    if L["level"] == 0 and not L["pressure"] and not L["quiz"]:
        return ""
    out = []
    if L["level"] >= 1:
        out.append("The student is having a hard time. Use very simple words, short sentences and ONE idea at a time. Be warm and calm, never impatient, and don't praise too much.")
    if L["level"] >= 2:
        out.append("They are struggling a lot: keep it much shorter, give a tiny step they can win, and ask at most ONE easy question.")
    c = L["cues"]
    if c.get("selfdoubt") or c.get("giveup"):
        out.append("They have doubted themselves or wanted to quit: show that confusion is normal and point to a small thing they have already got right. Do not promise they will pass.")
    if c.get("tired"):
        out.append("They said they are tired: keep this short and suggest a break.")
    if L["pressure"]:
        out.append("They have an exam or deadline coming: be efficient and focus on the most examinable points.")
    if L["quiz"] and L["quiz"][-1] < 0.5:
        out.append(f"Their last quiz went badly ({int(L['quiz'][-1] * 100)}%): go back over the basics before anything new.")
    out.append("Never say you can diagnose how they feel, and never invent facts to comfort them.")
    return "NOTES ABOUT THIS STUDENT (these override the style rules above):\n- " + "\n- ".join(out)


def describe(L: dict) -> str:
    traj = trajectory(L)
    base = LEVEL_NAMES[min(3, L["level"])]
    extra = {"worsening": " and it is getting harder", "easing": " and it is getting easier", "steady": ""}[traj]
    if L["n"] == 0:
        return "Nothing to report yet."
    return f"This session: {base}{extra}. Parts finished: {L['parts']}."


# -- 'Check yourself' answers -------------------------------------------------------------------------------------------
_CHECK = re.compile(r"(?is)(?:#+\s*)?check yourself\W*\s*(.+?)(?:\n\s*\n|$)")


def extract_check(text: str) -> str | None:
    """The 'Check yourself' question from a lesson, so the student's next message can be marked against it."""
    ms = list(_CHECK.finditer(text or ""))
    if not ms:
        return None
    q = re.sub(r"\s+", " ", ms[-1].group(1)).strip(" *_>-")
    q = re.sub(r"\[\d+\]", "", q).strip()
    return q[:300] if "?" in q and len(q.split()) >= 4 else None


_MAKE = re.compile(r"\b(?:create|make|generate|write|give|prepare|draft|set|build|produce)\b", re.I)


def pressure_only(text: str, found: dict) -> bool:
    """"My exam is tomorrow": a statement about time, not a request to make an exam paper."""
    t = (text or "").strip()
    return "pressure" in found and not worried(found) and not _MAKE.search(t) and len(t.split()) <= 14 and not t.endswith("?")


_THANKS = re.compile(r"^\W*(?:ok(?:ay)?[, ]+)?(?:thanks|thank you|thx|great|cool|nice|perfect|awesome)(?: so much| a lot| mentora)?\W*$", re.I)
GLAD_REPLY = "Glad that's clearer. Say **next** to carry on, or **quiz me** to check it stuck."


def positive_only(text: str, found: dict) -> bool:
    """"I get it now" or "thanks": a good moment, not a question to look up in the notes."""
    t = (text or "").strip()
    return ("gotit" in found or bool(_THANKS.match(t))) and len(t.split()) <= 10 and not t.endswith("?") and not worried(found)


def worried(found: dict) -> bool:
    """True when the message shows a worry, so it is not an attempt at a check question."""
    return bool(set(found) & {"confused", "overwhelmed", "selfdoubt", "tired", "giveup"})


def looks_like_answer(text: str) -> bool:
    """True when a message reads like an attempt at the pending question rather than a command or a new question."""
    t = (text or "").strip()
    if len(t.split()) < 2 or len(t) > 500:
        return False
    if _COMMAND.match(t):
        return False
    if t.endswith("?") and not re.match(r"(?i)^is it\b", t):
        return False
    return True


VERDICTS = {"CORRECT": 1.0, "PARTLY": 0.5, "NOT YET": 0.0}


def mark_instruction(question: str, answer: str) -> str:
    return (f"The student was asked this check question: “{question}”\nThey answered: “{answer}”\n"
            "Mark it against the SOURCES only. Begin your reply with EXACTLY one of these words followed by a colon: CORRECT, PARTLY or NOT YET. "
            "Then in at most 4 short sentences: say what they got right first, then gently correct anything wrong or missing using the sources with their source numbers, "
            "and end with one encouraging next step. Never say 'wrong' harshly.")


def parse_verdict(text: str) -> tuple:
    """(score or None, text without the leading verdict word). None when the model did not follow the format."""
    m = re.match(r"\s*\W*(CORRECT|PARTLY|NOT YET)\W*:?\s*", text or "", re.I)
    if not m:
        return None, (text or "").strip()
    return VERDICTS[m.group(1).upper()], text[m.end():].strip()


# -- saving -------------------------------------------------------------------------------------------------------------
def sanitize(d) -> dict:
    """Rebuild a state dict from untrusted data (a browser can hold anything): only known keys, bounded numbers."""
    L = new()
    if not isinstance(d, dict):
        return L

    def num(x, lo, hi, default):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return default
        return min(hi, max(lo, v)) if v == v else default

    L["n"] = int(num(d.get("n"), 0, 10_000, 0))
    L["S"] = num(d.get("S"), 0, 30, 0.0)
    L["level"] = int(num(d.get("level"), 0, 3, 0))
    L["lv"] = [int(num(x, 0, 3, 0)) for x in (d.get("lv") or [])[-12:]] if isinstance(d.get("lv"), list) else []
    if isinstance(d.get("cues"), dict):
        L["cues"] = {k: int(num(v, 0, 999, 0)) for k, v in d["cues"].items() if k in _CUES}
    if isinstance(d.get("simpler"), dict):
        L["simpler"] = {str(k)[:90]: int(num(v, 0, 99, 0)) for k, v in list(d["simpler"].items())[:40]}
    if isinstance(d.get("quiz"), list):
        L["quiz"] = [round(num(x, 0, 1, 0.0), 2) for x in d["quiz"][-5:]]
    if isinstance(d.get("checks"), list):
        L["checks"] = [num(x, 0, 1, 0.0) for x in d["checks"][-6:]]
    L["calm"] = int(num(d.get("calm"), 0, 999, 0))
    L["parts"] = int(num(d.get("parts"), 0, 9999, 0))
    L["got_it"] = int(num(d.get("got_it"), 0, 9999, 0))
    L["breaks"] = int(num(d.get("breaks"), 0, 999, 0))
    L["pressure"] = bool(d.get("pressure"))
    L["last_support"] = int(num(d.get("last_support"), -9, 10_000, -9))
    L["last_rank"] = int(num(d.get("last_rank"), 0, 99, 99))
    L["crisis_until"] = int(num(d.get("crisis_until"), -1, 10_000, -1))
    aw = d.get("awaiting")
    if isinstance(aw, dict) and isinstance(aw.get("q"), str):
        L["awaiting"] = {"q": aw["q"][:300], "doc": str(aw.get("doc", ""))[:80], "i": int(num(aw.get("i"), 0, 999, 0)), "title": str(aw.get("title", ""))[:80],
                         "tries": int(num(aw.get("tries"), 0, 9, 0))}
    return L
