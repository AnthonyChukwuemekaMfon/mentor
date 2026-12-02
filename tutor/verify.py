"""Checking the model's work. A fluent answer is not a true one, so every claim must come with a quote copied from the notes,
and the code (not the model) confirms the quote is really in that source and that the claim does not go beyond it."""
import json
import re
from difflib import SequenceMatcher

from . import prompts
from .answer import Plan, ABSTAIN, _source_block, extractive
from .index import tokens

NEG = {"not", "no", "never", "cannot", "without", "neither", "nor", "none", "isn't", "aren't", "doesn't", "don't", "can't", "won't", "wasn't"}


def _words(s: str) -> list:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?|n't", s.lower().replace("’", "'"))


def quote_in_source(quote: str, text: str, threshold: float = 0.9) -> bool:
    """True if the quote appears in the source word for word (tiny punctuation/spelling slips tolerated)."""
    q, t = _words(quote), _words(text)
    if len(q) < 4 or len(t) < len(q) - 1:
        return False
    if " ".join(q) in " ".join(t):
        return True
    n = len(q)
    for i in range(max(1, len(t) - n + 2)):
        for w in (t[i:i + n], t[i:i + n - 1]):
            if w and SequenceMatcher(None, q, w, autojunk=False).ratio() >= threshold:
                return True
    return False


def _negations(words: list) -> int:
    return sum(1 for w in words if w in NEG or w.endswith("n't")) % 2


def claim_follows(claim: str, quote: str) -> tuple:
    """Cheap, deterministic test that the claim does not go beyond the quote. Returns (ok, reason)."""
    cw, qw = _words(claim), _words(quote)
    nums_c = {w for w in cw if re.fullmatch(r"\d+(\.\d+)?", w)}
    nums_q = {w for w in qw if re.fullmatch(r"\d+(\.\d+)?", w)}
    if nums_c - nums_q:
        return False, f"number not in the quote: {sorted(nums_c - nums_q)[0]}"
    if _negations(cw) != _negations(qw):
        return False, "claim and quote disagree about a negation"
    ct, qt = set(tokens(claim)), set(tokens(quote))
    if ct and len(ct & qt) / len(ct) < 0.5:
        return False, "claim uses ideas that are not in the quote"
    return True, ""


def parse(raw: str):
    t = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    for cand in (t, t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""):
        try:
            d = json.loads(cand)
            if isinstance(d, dict):
                return d
        except ValueError:
            continue
    return None


def check_items(items, hits: list) -> tuple:
    """Split the model's claims into (kept, rejected). A kept claim = valid source number + verbatim quote + claim fits quote."""
    kept, rejected = [], []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        claim, quote = str(it.get("claim", "")).strip(), str(it.get("quote", "")).strip()
        try:
            n = int(it.get("source"))
        except (TypeError, ValueError):
            rejected.append((claim, "no valid source number")); continue
        if not claim:
            continue
        if not 1 <= n <= len(hits):
            rejected.append((claim, "source number does not exist")); continue
        if not quote_in_source(quote, hits[n - 1].chunk.text):
            rejected.append((claim, "the quote is not in the notes")); continue
        ok, why = claim_follows(claim, quote)
        if not ok:
            rejected.append((claim, why)); continue
        kept.append({"claim": claim, "source": n, "quote": quote})
    return kept, rejected


def _ask(llm, sysmsg: str, history: list, question: str, extra_user: str = "") -> dict | None:
    msgs = [{"role": "system", "content": sysmsg}] + history[-4:] + [{"role": "user", "content": question + extra_user}]
    raw = "".join(llm.stream(msgs, temperature=0.1, max_tokens=1800))
    return parse(raw)


def run_verified(p: Plan, llm, history: list | None = None) -> dict:
    """Answer with checked claims only. Returns a record like answer.finish() plus a 'verification' summary."""
    history = history or []
    empty = {"text": ABSTAIN, "cited": [], "sources": [], "support": "none", "topics": [], "verification": {"kept": 0, "removed": 0, "mode": "abstained"}}
    if p.mode == "abstain" or not p.hits:
        return empty
    from .prompts import LEVELS, VERIFIED
    sysmsg = VERIFIED.format(level=LEVELS.get(p.level_name, LEVELS["student"]), extra=("Also give a lesson structure." if p.lesson else "")) \
        + "\n\nSOURCES:\n" + _source_block(p.hits) + (("\n\n" + p.notes) if p.notes else "")
    rejected_all, d, kept = [], None, []
    for attempt in (0, 1):
        try:
            extra = "" if attempt == 0 else ("\n\nYour previous attempt was rejected. Problems: " + "; ".join(f"'{c[:60]}' ({w})" for c, w in rejected_all[:4])
                                              + ". Copy quotes exactly from the sources, and only make claims the quote proves.")
            nd = _ask(llm, sysmsg, history, p.question, extra)
        except Exception:
            break
        if not isinstance(nd, dict):          # unparseable (or JSON null): keep any earlier good attempt
            continue
        d = nd
        if d.get("in_notes") is False:
            return {**empty, "verification": {"kept": 0, "removed": 0, "mode": "model_says_not_in_notes"}}
        kept, rej = check_items(d.get("answer"), p.hits)
        rejected_all += rej
        if kept and len(rej) <= len(kept):
            break
    if not kept:
        if d is None:                       # model unreachable or unparseable: quote the notes instead
            rec = _fallback(p)
            rec["verification"] = {"kept": 0, "removed": 0, "mode": "model_unavailable"}
            return rec
        return {**empty, "text": "I couldn't back an answer with your notes, so I won't guess. Try rephrasing, or check that the file covering this is uploaded.",
                "verification": {"kept": 0, "removed": len(rejected_all), "mode": "nothing_verified", "rejected": rejected_all[:5]}}
    d = d or {}
    parts = " ".join(f"{k['claim'].rstrip()} [{k['source']}]" for k in kept)
    text = parts
    goal = str(d.get("goal", "")).strip()
    if goal and len(goal.split()) <= 35 and len(kept) >= 2:
        text = f"**What you'll get from this:** {goal}\n\n" + text
    an = str(d.get("analogy", "")).strip()
    if an and len(an.split()) <= 45:
        text += f"\n\nAnalogy (not from your notes): {an}"
    sc = str(d.get("scenario", "")).strip()
    if sc and len(sc.split()) <= 90 and len(kept) >= 2:
        text += f"\n\n**Picture this** (an everyday example, not from your notes): {sc}"
    ck = str(d.get("check", "")).strip()
    if ck and ck.endswith("?"):
        text += f"\n\nCheck yourself: {ck}"
    used = sorted({k["source"] for k in kept})
    sup = p.level_label if p.level_label in ("high", "medium") else "medium"
    if rejected_all and len(rejected_all) >= len(kept):
        sup = "medium"
    return {"text": text, "cited": used, "sources": [(i, p.hits[i - 1].chunk) for i in used], "support": sup, "topics": p.topics,
            "verification": {"kept": len(kept), "removed": len(rejected_all), "mode": "verified", "rejected": rejected_all[:5],
                             "quotes": {k["source"]: k["quote"] for k in kept}}}


def _fallback(p: Plan) -> dict:
    t = extractive(p)
    cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", t)})
    return {"text": t, "cited": cited, "sources": [(i, p.hits[i - 1].chunk) for i in cited if i <= len(p.hits)], "support": p.level_label, "topics": p.topics}
