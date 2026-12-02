import json
import os
import re
import time
from pathlib import Path

import streamlit as st

try:
    _mm = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:
    _mm = (0, 0)
STRETCH = {"width": "stretch"} if _mm >= (1, 50) else {"use_container_width": True}

from tutor import agent, answer, course, ingest, learner, limits, llm, localstore, prompts, quiz, snapshot, summarize, theme, verify, voice
from tutor.embed import GeminiEmbedder
from tutor.index import Index, headings, topic_of
from tutor.progress import Store, Tracker

st.set_page_config(page_title="Mentora", page_icon="\U0001F393", layout="wide", initial_sidebar_state="expanded")

MAX_PUBLIC_MB, MAX_PUBLIC_FILES = 25, 10


# ---------------------------------------------------------------- settings
def _secret_files() -> list:
    here = Path(__file__).resolve().parent
    return [p for p in (Path.cwd() / ".streamlit" / "secrets.toml", here / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml") if p.exists()]


def _secret(name: str) -> str:
    """A value from environment variables, else a secrets.toml next to this app (or in the folder you started from, or ~/.streamlit)."""
    if os.environ.get(name):
        return os.environ[name]
    for p in _secret_files():
        try:
            try:
                import tomllib as _toml                                  # Python 3.11+
                v = _toml.loads(p.read_text(encoding="utf-8-sig")).get(name)
            except ImportError:
                import toml as _toml                                     # installed with Streamlit
                v = _toml.loads(p.read_text(encoding="utf-8-sig")).get(name)
            if v:
                return str(v).strip().strip('"').strip("'")
        except Exception:
            continue
    return ""


def is_public() -> bool:
    flag = _secret("MENTORA_PUBLIC").strip().lower()
    if flag:
        return flag in ("1", "true", "yes", "on")
    return Path("/mount/src").exists() or bool(os.environ.get("SPACE_ID") or os.environ.get("RENDER"))


@st.cache_resource(show_spinner=False)
def get_store():
    Path("data").mkdir(exist_ok=True)
    return Store("data/mentora.db")


@st.cache_resource(show_spinner=False)
def get_budget() -> limits.Budget:
    def num(n, d):
        try:
            return int(_secret(n) or d)
        except ValueError:
            return d
    return limits.Budget(num("MENTORA_MAX_AI_PER_HOUR", 60), num("MENTORA_DAILY_AI_CAP", 1500))


@st.cache_resource(show_spinner=False)
def get_local() -> llm.LocalLLM:
    return llm.LocalLLM()


def gemini_key() -> str:
    return _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY")


def get_gemini() -> llm.GeminiLLM:
    key, model = gemini_key(), _secret("MENTORA_GEMINI_MODEL")
    g = st.session_state.get("_gemini")
    if g is None or g.key != key:
        g = llm.GeminiLLM(key, model=model or None)
        st.session_state["_gemini"] = g
    return g


def engine():
    """(name, client) of the best available language model, or (None, None) for search-only mode."""
    s = st.session_state
    if get_gemini().status() == "ready" and get_budget().allow(s.setdefault("ai_calls", [])):
        return "Gemini", get_gemini()
    if not is_public() and get_local().status() == "ready":
        return "Local model", get_local()
    return None, None


def setup_search(name) -> None:
    """Meaning-based search is switched on whenever Gemini is the engine; keyword search always works underneath."""
    s = st.session_state
    if name == "Gemini":
        emb = s.get("_emb")
        if emb is None or emb.key != gemini_key():
            emb = GeminiEmbedder(gemini_key())
            s._emb = emb
            s.index.dense_state = "off"
        s.index.embedder = emb
    else:
        s.index.embedder = None


def used_ai() -> None:
    get_budget().record(st.session_state.setdefault("ai_calls", []))


# ---------------------------------------------------------------- state
def init() -> None:
    s = st.session_state
    if "index" in s:
        return
    s.index, s.history, s.view, s.sources_seen = Index(), [], "Chat", {}
    s.stage = "home"
    s.tracker = Tracker()
    s.quiz, s.exam, s.pending, s.last_voice_id = None, None, None, None
    s.voice_on, s.speak, s.course = False, None, None
    s.learner, s.pages = learner.new(), {}
    s.local_blob = s.pending_blob = s.write_id = s.clear_id = s.snap_sig = None      # the copy kept in this browser (tutor/snapshot.py)
    s.no_local, s.fresh_start, s.remember, s.write_seq, s.dropped = False, False, True, 0, []
    s.persist = not is_public()
    if s.persist:
        store = get_store()
        s.tracker = store.load_progress()
        for name, data in store.files():
            _add_file(name, data, save=False)


def _add_file(name: str, data: bytes, save: bool = True) -> str | None:
    s = st.session_state
    if name in s.index.docs():
        return None
    try:
        pages, warns = ingest.load(name, data)
    except ingest.IngestError as e:
        return str(e)
    if not pages:
        return warns[0] if warns else f"No text found in {name}."
    s.index.add(ingest.chunk_pages(pages, len(s.index.chunks) + 1000 * len(s.index.docs())))
    s.pages[name] = pages
    if save and s.persist:
        get_store().save_file(name, data)
    if save:
        s.setdefault("fresh", []).append(name)
    return None


def save_progress() -> None:
    if st.session_state.persist:
        get_store().save_progress(st.session_state.tracker)


def go(view: str) -> None:
    st.session_state.view = view


def add_uploads(files) -> None:
    s = st.session_state
    for f in files or []:
        if f.name in s.index.docs():
            continue
        if is_public() and (len(s.index.docs()) >= MAX_PUBLIC_FILES or f.size > MAX_PUBLIC_MB * 1_000_000):
            st.warning(f"{f.name}: on this shared site, files are limited to {MAX_PUBLIC_MB} MB and {MAX_PUBLIC_FILES} files.")
            continue
        with st.spinner(f"Reading {f.name}..."):
            err = _add_file(f.name, f.getvalue())
        if err:
            st.error(err)


# ---------------------------------------------------------------- carrying on where the student stopped
def resume_card() -> None:
    """If this browser holds a saved session, offer to carry on from where it stopped."""
    s = st.session_state
    snap = None if s.fresh_start or s.write_id else snapshot.unpack(s.local_blob)     # not once this visit has saved something of its own
    if snap is None:
        return
    where = snapshot.preview(snap)
    st.markdown(f"<div class='card'><b>Welcome back.</b><br>You were here {snapshot.when(snap)}"
                + (f": <i>{where.replace('<', '&lt;')}</i>" if where else "") + ".</div>", unsafe_allow_html=True)
    a, b, c = st.columns([4, 2, 3])
    go_on = a.button("Continue where I stopped", key="resume_go", type="primary", **STRETCH)
    if b.button("Start fresh", key="resume_fresh", **STRETCH):
        s.fresh_start = True
        st.rerun()
    if c.button("Forget it on this device", key="resume_forget", **STRETCH):
        forget_local()
        st.rerun()
    if go_on:
        restore(snap)
        st.rerun()


def restore(snap: dict) -> None:
    s = st.session_state
    for name, pages in snap["docs"].items():                      # only present on a shared site, where files are kept in the browser
        if name not in s.index.docs():
            s.index.add(ingest.chunk_pages(pages, len(s.index.chunks) + 1000 * len(s.index.docs())))
            s.pages[name] = pages
    if snap["tr"] and not s.persist:
        s.tracker = Tracker.from_json(snap["tr"])
    s.learner = snap["L"]
    c = snap["course"]
    if not s.index.chunks:                                           # the notes did not fit in the browser: there is nothing to carry on with yet
        s.flash = ("Your notes were too big to keep in this browser. Upload "
                   + (f"**{c['doc']}**" if c else "them") + " again and we'll carry on" + (f" from part {c['i'] + 1}." if c else "."))
        return
    s.history = snap["h"]
    if c and c["doc"] in s.index.docs():
        parts = course.plan_course(s.index, c["doc"])
        if parts:
            i = min(c["i"], len(parts) - 1)
            s.course = {"doc": c["doc"], "parts": parts, "i": i}
            s.history.append(_reply(f"Welcome back. We were on part {i + 1} of {len(parts)}: **{parts[i].title}**. "
                                    "Say **next** to carry on, or ask me to go over it again.", len(s.history), ctl=(i, len(parts))))
            return
    s.history.append(_reply("Welcome back. Everything is as you left it. What would you like to do next?", len(s.history)))


def forget_local() -> None:
    """Remove the saved session from this browser and stop saving to it for the rest of this visit."""
    s = st.session_state
    s["write_seq"] = s.get("write_seq", 0) + 1
    s.update(local_blob=None, pending_blob=None, snap_sig=None, no_local=True, clear_id=f"c{s['write_seq']}")


def queue_local_save() -> None:
    """Prepare the compressed copy for the browser. Nothing is written until there is something worth keeping."""
    s = st.session_state
    if s.no_local or not s.remember or not (s.index.chunks or s.history):
        return
    if not s.get("local_seen"):
        return                                   # not until the browser has told us what it already holds: never overwrite it blind
    if not s.history and not s.fresh_start and snapshot.unpack(s.local_blob):
        return                                   # a saved session is waiting behind the "welcome back" card: keep it until the student chooses
    keep_files = is_public()                                       # on your own computer the files are already in the local database
    docs = {n: pg for n, pg in s.pages.items() if n in s.index.docs()} if keep_files else None
    snap = snapshot.build(s.get("view", "Chat"), s.history, s.get("course"), s.tracker.to_json() if keep_files else None, s.learner, docs)
    sig = snapshot.signature(snap)
    if sig == s.snap_sig:
        return
    blob, dropped = snapshot.pack(snap)
    s.snap_sig, s.pending_blob, s.dropped = sig, blob, dropped
    s["write_seq"] = s.get("write_seq", 0) + 1
    s.write_id = f"w{s['write_seq']}"


def local_sync() -> None:
    """The invisible browser frame: writes the queued copy, clears when asked, and reports what the browser holds."""
    s = st.session_state
    queue_local_save()
    got = localstore.sync(write=s.pending_blob, write_id=s.write_id, clear_id=s.clear_id)
    if not isinstance(got, dict):
        return
    s.local_seen = True
    if s.clear_id:
        if got.get("clear_ack") != s.clear_id:
            return                                                  # the browser has not removed it yet: ignore the stale value
        s.clear_id = None                                           # done: a remounted frame must not clear again
    blob = got.get("blob")
    if blob != s.local_blob:
        first = s.local_blob is None
        s.local_blob = blob
        if first and not s.history:
            st.rerun()                                              # now the "welcome back" card can show


# ---------------------------------------------------------------- sidebar
def sidebar() -> dict:
    s = st.session_state
    with st.sidebar:
        st.markdown(theme.LOGO, unsafe_allow_html=True)
        docs = s.index.docs()
        if docs:
            st.markdown("<div class='side-h'>Your notes</div>", unsafe_allow_html=True)
            for d in docs:
                n = sum(1 for c in s.index.chunks if c.doc == d)
                a, b = st.columns([6, 1])
                a.markdown(f"<div class='side-lib'>\U0001F4C4 <b>{d}</b><br><small>{n} passages</small></div>", unsafe_allow_html=True)
                if b.button("\u00D7", key=f"rm_{d}", help="Remove this file"):
                    s.index.remove_doc(d)
                    s.pages.pop(d, None)
                    if s.persist:
                        get_store().delete_file(d)
                    st.rerun()
            with st.expander("\u2795 Add more files"):
                files = st.file_uploader("Add notes, slides or textbooks", type=["pdf", "docx", "pptx", "txt", "md"],
                                         accept_multiple_files=True, key="uploader", label_visibility="collapsed")
                add_uploads(files)
        pick = st.multiselect("Use only these files", docs, default=[], placeholder="All files") if len(docs) > 1 else []

        st.markdown("<div class='side-h'>Settings</div>", unsafe_allow_html=True)
        with st.expander("\U0001F9E0 How Mentora explains", expanded=False):
            level = st.radio("Explain at", ["simple", "student", "advanced"], index=1, horizontal=True,
                             format_func=lambda x: x.capitalize())
            verify_on = st.toggle("Verify every claim", value=True,
                                  help="With an AI engine: each claim must come with a word-for-word quote from your notes, and Mentora checks the quote is really there "
                                       "before showing it. Claims it cannot back are removed. Answers appear all at once instead of word by word.")
            strict = st.toggle("Only use my materials", value=True,
                               help="On: answers come only from your files, and Mentora says so when they don't cover a question. "
                                    "Off: it may add clearly labelled general knowledge.")
        with st.expander("\U0001F399\uFE0F Voice assistant", expanded=False):
            vopt = st.radio("Assistant voice", ["Female", "Male"], horizontal=True, index=0)
            rate = st.select_slider("Speaking speed", [0.85, 1.0, 1.2], value=1.0, format_func=lambda x: {0.85: "Slow", 1.0: "Normal", 1.2: "Fast"}[x])
            vlang = st.selectbox("I will speak in", ["en-NG", "en-GB", "en-US", "en-ZA", "en-IN"], index=0)
            st.caption("Switch the assistant on with the button in Chat.")
        with st.expander("\U0001F512 Saving and privacy", expanded=False):
            s.remember = st.toggle("Remember my session in this browser", value=s.remember,
                                   help="Keeps your chat, your place in the lesson and (on a shared site) your uploaded notes inside this browser only, compressed, so "
                                        "you can carry on after closing the tab. Turn off on a shared computer.")
            if st.button("Forget this session on this device", **STRETCH):
                forget_local()
                st.rerun()
            if s.dropped:
                st.caption("Too big to keep in the browser, so you will need to upload again next time: " + ", ".join(s.dropped))
            if is_public():
                st.caption("Shared site: nothing is saved on the server. Your session is kept in this browser, and you can also download your progress file.")
            st.download_button("Download progress (.json)", s.tracker.to_json(), "mentora-progress.json", **STRETCH)
            up = st.file_uploader("Load progress", type=["json"], key="prog_up")
            if up is not None and s.get("_prog_loaded") != up.name + str(up.size):
                s.tracker = Tracker.from_json(up.getvalue().decode("utf-8", "ignore"))
                s._prog_loaded = up.name + str(up.size)
                save_progress()
                st.success("Progress loaded.")
        st.toggle("\U0001F319 Dark mode", key="dark", help="Switch between the light and dark look.")

        st.markdown("<div class='side-h'>AI engine</div>", unsafe_allow_html=True)
        name, _ = engine()
        if name:
            st.success(f"Explanations by {name}")
            if name == "Gemini":
                st.caption({"on": "Meaning-based search: on", "failed": "Meaning-based search unavailable, using keyword search"}.get(s.index.dense_state, "Meaning-based search starts with your next question"))
        else:
            st.info("Search-only mode: answers quote your notes. AI explanations are not connected yet.")
        with st.expander("AI connection"):
            if gemini_key():
                stt = get_gemini().status()
                st.caption({"ready": "Gemini key found and working.", "bad_key": "A Gemini key was found, but Google rejected it. Replace it in your Streamlit Secrets.",
                            "offline": "A Gemini key was found, but Gemini can't be reached right now."}.get(stt, "Gemini key found."))
            else:
                st.caption("No Gemini key found. The site owner sets GEMINI_API_KEY in Streamlit Secrets (or in .streamlit/secrets.toml on a local computer), then restarts the app.")
            st.caption("With AI on, your question and the matching passages are sent to Google. Without it, nothing leaves the server.")
    return {"verify": verify_on, "level": level, "strict": strict, "voice": vopt.lower(), "rate": rate, "lang": vlang, "docs": pick or None}


# ---------------------------------------------------------------- learn
BADGE = {"high": ("b-high", "Well covered by your notes"), "medium": ("b-medium", "Partly covered – double-check the sources"),
         "general": ("b-general", "Not from your notes – general knowledge"), "low": ("b-none", "Weakly covered"),
         "none": ("b-none", "Not in your notes")}


def show_sources(msg: dict) -> None:
    chunks = msg.get("sources") or []
    if not chunks:
        return
    with st.expander(f"Sources ({len(chunks)})"):
        for num, c in chunks:
            st.markdown(f"<span class='cite'>[{num}]</span> **{c.cite}**", unsafe_allow_html=True)
            q = (msg.get("quotes") or {}).get(num)
            if q:
                st.markdown(f"> {q}")
                st.caption("Word-for-word quote the answer relies on. Full passage:")
            st.caption(c.text if len(c.text) < 700 else c.text[:700] + "...")


def show_verification(v: dict | None) -> None:
    if not v:
        return
    k, r = v.get("kept", 0), v.get("removed", 0)
    if v.get("mode") == "verified":
        st.caption(f"\u2713 {k} claim{'s' if k != 1 else ''} checked against your notes word for word" + (f"; {r} unsupported claim{'s' if r != 1 else ''} removed" if r else ""))
    elif v.get("mode") in ("nothing_verified", "model_says_not_in_notes"):
        st.caption("Nothing could be backed by your notes, so no answer was given.")
    elif v.get("mode") == "model_unavailable":
        st.caption("The AI engine did not respond, so this answer quotes your notes directly.")


def _act(*a) -> None:
    st.session_state.act = a


def render_msg(msg: dict, cfg: dict, last: bool = False) -> None:
    s = st.session_state
    with st.chat_message(msg["role"], avatar="\U0001F393" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if msg["role"] != "assistant":
            return
        if msg.get("support"):
            cls, label = BADGE.get(msg["support"], BADGE["low"])
            st.markdown(f"<span class='badge {cls}'>{label}</span>", unsafe_allow_html=True)
        if msg.get("answers"):
            with st.expander("Show the answers"):
                st.markdown(msg["answers"])
        show_sources(msg)
        show_verification(msg.get("verification"))
        if msg.get("note"):
            st.caption(msg["note"])
        if msg.get("action"):
            view_name, label = msg["action"]
            st.button(label, key=f"act_{msg['id']}", on_click=go, args=(view_name,))
        if msg.get("menu") and last:
            doc = msg["menu"]
            stem = Path(doc).stem.replace("_", " ")
            c = st.columns(3)
            c[0].button("\U0001F393 Teach me step by step", key=f"m1_{msg['id']}", type="primary", on_click=_act, args=("start", doc), **STRETCH)
            c[1].button("\U0001F4DD Summarise it", key=f"m2_{msg['id']}", on_click=lambda: st.session_state.update(pending=(f"Summarise {stem} as study notes", None)), **STRETCH)
            c[2].button("\u2753 Quiz me on it", key=f"m3_{msg['id']}", on_click=lambda: st.session_state.update(pending=(f"Quiz me on {stem}", None)), **STRETCH)
            c = st.columns(3)
            c[0].button("\U0001F4C4 Make an exam paper", key=f"m4_{msg['id']}", on_click=lambda: st.session_state.update(pending=(f"Create an exam paper from {stem}", None)), **STRETCH)
            c[1].button("\U0001F5FA\uFE0F Show me the outline", key=f"m5_{msg['id']}", on_click=_act, args=("outline", doc), **STRETCH)
            c[2].button("\u270D\uFE0F I'll write my own request", key=f"m6_{msg['id']}", on_click=_act, args=("custom", doc), **STRETCH)
        ctl = msg.get("ctl")
        if ctl and s.get("course"):
            i, n = ctl
            st.progress((i + 1) / n, text=f"Part {i + 1} of {n}")
            if last:
                c = st.columns(4)
                if i + 1 < n:
                    c[0].button("Next part \u25B6", key=f"c1_{msg['id']}", type="primary", on_click=_act, args=("next",), **STRETCH)
                else:
                    c[0].button("Finish \u2713", key=f"c1_{msg['id']}", type="primary", on_click=_act, args=("finish",), **STRETCH)
                c[1].button("\U0001F9D2 Explain simpler", key=f"c2_{msg['id']}", on_click=_act, args=("simpler",), **STRETCH)
                c[2].button("\U0001F4A1 Another example", key=f"c3_{msg['id']}", on_click=_act, args=("example",), **STRETCH)
                c[3].button("\u2753 Test me on this", key=f"c4_{msg['id']}", on_click=_act, args=("check",), **STRETCH)
                c = st.columns([1, 1, 2])
                c[0].button("\U0001F501 Repeat", key=f"c5_{msg['id']}", on_click=_act, args=("repeat",), **STRETCH)
                c[1].button("\U0001F5FA\uFE0F Outline", key=f"c6_{msg['id']}", on_click=_act, args=("outline", s.course["doc"]), **STRETCH)
                parts = s.course["parts"]
                jump = c[2].selectbox("Jump to part", range(len(parts)), index=i, format_func=lambda k: f"{k + 1}. {parts[k].title}"[:60],
                                      key=f"jump_{msg['id']}", label_visibility="collapsed")
                if jump != i:
                    _act("goto", jump)
                    st.rerun()


def _reply(content: str, mid: int, **kw) -> dict:
    return {"role": "assistant", "content": content, "id": mid, **kw}


def say(msg: dict, text: str | None = None) -> None:
    """Remember what the voice assistant should read aloud for this reply (it is passed to the browser once)."""
    s = st.session_state
    if s.voice_on:
        s.speak = {"id": f"{msg['id']}:{time.time()}", "text": text if text is not None else msg["content"]}


def ask(question: str, cfg: dict, lesson: bool | None = None) -> None:
    s = st.session_state
    name, client = engine()
    setup_search(name)
    verified = bool(cfg["verify"] and client is not None)
    level, note = learner.effective_level(s.learner, cfg["level"]), ""
    sq = None
    if client is not None and s.history and answer.contextualize(question, "x") != question:
        sq = answer.rewrite_question(question, s.history, client)        # "why is that bad?" -> a full question
        used_ai()
    kw = dict(docs=cfg["docs"], use_llm=client is not None, lesson=lesson, search_query=sq, let_model_judge=verified)
    p = answer.plan(s.index, question, s.history, level, cfg["strict"], **kw)
    weak = {t.name.lower() for t in s.tracker.weak()}
    if p.topics and weak & {t.lower() for t in p.topics} and level != "simple":
        p = answer.plan(s.index, question, s.history, "simple", cfg["strict"], **kw)
        note = "You have found this topic tricky in quizzes, so I kept the explanation extra simple."
    p.notes = learner.llm_notes(s.learner)
    if p.messages and p.notes:
        p.messages[0]["content"] += "\n\n" + p.notes
    if level != cfg["level"] and not note:
        note = "I kept this simple because this seems hard right now."
    mid = len(s.history)
    with st.chat_message("assistant", avatar="\U0001F393"):
        ver = None
        if client is not None and p.mode != "abstain":
            used_ai()
        if verified and p.mode == "grounded":
            with st.spinner("Writing the answer and checking every claim against your notes..."):
                rec = verify.run_verified(p, client, s.history[:-1])
            st.markdown(rec["text"])
            ver = rec.get("verification")
        else:
            text = st.write_stream(answer.run(p, client))
            rec = answer.finish(p, text)
        cls, label = BADGE.get(rec["support"], BADGE["low"])
        st.markdown(f"<span class='badge {cls}'>{label}</span>", unsafe_allow_html=True)
        msg = _reply(rec["text"], mid, support=rec["support"], sources=rec["sources"], note=note, verification=ver, quotes=(ver or {}).get("quotes"))
        show_sources(msg)
        show_verification(ver)
        if note:
            st.caption(note)
    s.history.append(msg)
    if p.hits and rec["support"] != "none":
        c = p.hits[0].chunk
        s.tracker.note_question(topic_of(c), c.doc, c.cite.split(", ", 1)[-1])
        save_progress()
    say(msg)


def do_instruction(text: str, intent, cfg: dict, chunks: list | None = None, stream: bool = True, **extra) -> None:
    """Follow any instruction over the uploaded files: reorganise, translate, tabulate, outline, create practice material..."""
    s = st.session_state
    name, client = engine()
    setup_search(name)
    mid = len(s.history)
    chunks = chunks if chunks is not None else agent.gather(s.index, text, intent, cfg["docs"])
    split = extra.pop("split_answers", False)
    mode = extra.pop("mode", "instruct")
    level = extra.pop("level", learner.effective_level(s.learner, cfg["level"]))
    verdict = extra.pop("verdict", False)                          # marking a 'Check yourself' answer: the reply starts CORRECT / PARTLY / NOT YET
    topic = extra.pop("topic", None)
    with st.chat_message("assistant", avatar="\U0001F393"):
        if not chunks:
            msg = _reply("I couldn't find anything in your files to do that with. Try naming the file or topic, for example "
                         "\u201csummarise Chapter 2 of my economics notes\u201d.", mid, support="none")
            st.markdown(msg["content"])
        elif client is None:
            msg = _reply(extra.pop("offline", None) or "Working without an AI engine, I can't reshape your material, but these are the passages your instruction points to:\n\n"
                         + "\n\n".join(f"**{c.cite}**\n\n{c.text[:600]}" for c in chunks[:4]),
                         mid, support="low", sources=[(i, c) for i, c in enumerate(chunks[:4], 1)],
                         note="Gemini is not connected on this site yet, so Mentora can't teach or follow instructions like this in full.", **extra)
            st.markdown(msg["content"])
            st.caption(msg["note"])
        else:
            used_ai()
            msgs = agent.instruct_messages(text, chunks, level, cfg["strict"], [] if extra.get("ctl") else s.history[:-1], mode=mode,
                                           notes=learner.llm_notes(s.learner))
            raw, failed = "", None
            try:
                if stream and not split:
                    raw = st.write_stream(client.stream(msgs, temperature=0.4 if mode == "teach" else 0.3, max_tokens=3000))
                else:
                    with st.spinner("Writing..."):
                        raw = "".join(client.stream(msgs, temperature=0.4 if mode == "teach" else 0.3, max_tokens=3000))
            except Exception as e:
                failed = llm.explain(e)
            if failed or not (raw or "").strip():
                why = failed or "Gemini returned an empty answer. Try again."
                st.error(why)
                body = extra.pop("offline", None) or "\n\n".join(f"**{c.cite}**\n\n{c.text[:600]}" for c in chunks[:4])
                st.markdown(body)
                msg = _reply(body, mid, support="low", sources=[(i, c) for i, c in enumerate(chunks[:4], 1)], note=why, **{k: v for k, v in extra.items() if k != "offline"})
                s.history.append(msg)
                say(msg, text="Sorry, I couldn't reach Gemini just now. Please try again in a moment.")
                if extra.get("ctl"):
                    st.rerun()
                return
            if verdict:
                score, raw = learner.parse_verdict(raw)
                aw = s.learner.get("awaiting")
                if aw:                                                   # a wrong answer keeps the same question open for one more try
                    aw["tries"] = aw.get("tries", 0) + 1
                    if score is None or score >= 1 or aw["tries"] >= 2:
                        s.learner["awaiting"] = None
                if score is not None and topic:
                    s.tracker.record(topic["title"], score, topic["doc"], topic["where"])
                    learner.observe_check(s.learner, score)
                    save_progress()
            rec = agent.finish_instruct(raw, chunks)
            body, answers = rec["text"], None
            if split and re.search(r"(?im)^\W*answers?\W*:?\s*$", body):
                body, answers = re.split(r"(?im)^\W*answers?\W*:?\s*$", body, maxsplit=1)
            if not stream or split:
                st.markdown(body.strip())
            if extra.get("ctl") and mode == "teach" and not split and not verdict:        # remember the question so the next message can be marked
                q = learner.extract_check(body)
                i0 = extra["ctl"][0]
                s.learner["awaiting"] = {"q": q, "doc": intent.doc, "i": i0, "title": s.course["parts"][i0].title} if q and s.get("course") else None
            note = f"{rec['bad_cites']} reference(s) that didn't match your files were removed. " if rec["bad_cites"] else ""
            msg = _reply(body.strip(), mid, support="medium" if rec["cited"] else "general", sources=rec["sources"], answers=(answers or "").strip() or None,
                         note=note + ("Taught from your file. Check facts against the sources." if extra.get("ctl") else "Done from your files as you asked. Check facts against the sources."), **extra)
            if not extra.get("ctl"):
                st.markdown("<span class='badge b-medium'>Follows your instruction \u00b7 check facts</span>", unsafe_allow_html=True)
            show_sources(msg)
            st.caption(msg["note"])
    s.history.append(msg)
    say(msg, text="Done. It's written on your screen." if "|" in msg["content"] else None)
    if extra.get("ctl") or msg.get("answers"):
        st.rerun()


# ---------------------------------------------------------------- teaching a file gradually
def teach_part(i: int, cfg: dict, how: str = "teach") -> None:
    s = st.session_state
    c = s.course
    parts = c["parts"]
    i = max(0, min(i, len(parts) - 1))
    c["i"] = i
    p = parts[i]
    n = len(parts)
    instr = {"teach": course.part_instruction(i, n, p),
             "simpler": f"Explain part {i + 1} ('{p.title}') again in much simpler words, as if to a beginner, using an everyday example. Keep the source numbers. Under 250 words.",
             "tiny": learner.tiny_instruction(i, n, p.title, p.label),
             "example": f"Give me one or two different worked examples or analogies for part {i + 1} ('{p.title}'), using only what the sources say. Then ask me one question about it.",
             }[how]
    do_instruction(instr, agent.Intent("instruct", c["doc"]), cfg, chunks=p.chunks, ctl=(i, n), level="simple" if how in ("simpler", "tiny") else learner.effective_level(s.learner, cfg["level"]),
                   offline=course.extractive_part(i, n, p), mode="teach")


def start_course(doc: str, cfg: dict, at: int = 0) -> None:
    s = st.session_state
    parts = course.plan_course(s.index, doc)
    if not parts:
        return
    s.course = {"doc": doc, "parts": parts, "i": 0}
    mid = len(s.history)
    intro = (f"Let's learn **{Path(doc).stem.replace('_', ' ')}** together, one part at a time. I've split it into {len(parts)} part{'s' if len(parts) != 1 else ''}, "
             "so you only take in what you can handle at once. After each part you choose: next, simpler, another example, or a quick test. At the end I can give you full study notes of everything.\n\n"
             + course.outline_md(parts))
    msg = _reply(intro, mid)
    with st.chat_message("assistant", avatar="\U0001F393"):
        st.markdown(intro)
    s.history.append(msg)
    say(msg, text=f"Let's learn this together, one part at a time. There are {len(parts)} parts. Here is part one.")
    teach_part(at, cfg)


def _last_lesson_part() -> bool:
    """True when the latest thing Mentora taught was a lesson part (not just a kind word or a break line)."""
    m = next((m for m in reversed(st.session_state.history) if m["role"] == "assistant" and not m.get("kind")), None)
    return bool(m and m.get("ctl") is not None and st.session_state.get("course"))


def advance(cfg: dict) -> None:
    """Move on to the next part, offering a break first when the student has been struggling or tired."""
    s = st.session_state
    c = s.course
    learner.observe_event(s.learner, "next", c["doc"], c["i"])
    if learner.wants_break(s.learner):
        msg = _reply(learner.BREAK_LINE + " Say **next** whenever you're ready, or keep going now.", len(s.history), kind="support")
        with st.chat_message("assistant", avatar="\U0001F393"):
            st.markdown(msg["content"])
        s.history.append(msg)
    teach_part(c["i"] + 1, cfg)


def check_answer(text: str, aw: dict, cfg: dict) -> None:
    """The student answered the 'Check yourself' question: mark it against that part of the notes, gently."""
    s = st.session_state
    c = s.course
    parts = c["parts"]
    i = max(0, min(aw["i"], len(parts) - 1))
    p = parts[i]
    if engine()[1] is None:
        s.learner["awaiting"] = None                                         # nothing can mark it without an AI engine
    do_instruction(learner.mark_instruction(aw["q"], text), agent.Intent("instruct", c["doc"]), cfg, chunks=p.chunks, stream=False, verdict=True,
                   topic={"title": p.title, "doc": c["doc"], "where": p.label}, ctl=(i, len(parts)), mode="teach",
                   offline="Without an AI engine I can't mark written answers. Compare what you wrote with the passages of this part:\n\n"
                           + "\n\n".join(f"**{x.cite}**\n\n{x.text[:500]}" for x in p.chunks[:3]))


def run_action(act: tuple, cfg: dict) -> None:
    s = st.session_state
    kind = act[0]
    if kind in ("start", "outline", "custom"):
        doc = act[1]
        if doc not in s.index.docs():
            return
        label = {"start": "Teach me step by step", "outline": "Show me the outline", "custom": "I'll write my own request"}[kind]
        s.history.append({"role": "user", "content": label})
        if kind == "start":
            start_course(doc, cfg)
        elif kind == "outline":
            parts = course.plan_course(s.index, doc)
            msg = _reply("Here is how I'd split it up:\n\n" + course.outline_md(parts) + "\n\nSay **teach me step by step** to begin, or tell me which part to start with.", len(s.history),
                         menu=doc)
            s.history.append(msg)
            say(msg, text=f"I'd split it into {len(parts)} parts. It's on your screen.")
        else:
            msg = _reply("Go ahead and type it in the box below, or switch on the voice assistant and say it. Some ideas:\n\n"
                         "- \u201cMake 10 flashcards from the key terms\u201d\n- \u201cExplain the hardest part in simple words\u201d\n- \u201cCompare the main methods in a table\u201d\n"
                         "- \u201cWrite a 3-day revision plan\u201d\n- \u201cTranslate the summary into Pidgin\u201d", len(s.history))
            s.history.append(msg)
            say(msg, text="Go ahead. Tell me what you'd like me to do with it.")
        return
    c = s.get("course")
    if not c or c["doc"] not in s.index.docs():
        msg = _reply("We aren't in a lesson yet. Say \u201cteach me my notes\u201d to start one.", len(s.history))
        s.history.append(msg)
        return
    i, n = c["i"], len(c["parts"])
    labels = {"next": "Next part", "simpler": "Explain that more simply", "example": "Give me another example", "check": "Test me on this part",
              "repeat": "Repeat this part", "goto": f"Take me to part {act[1] + 1 if len(act) > 1 else ''}", "finish": "I'm finished"}
    s.history.append({"role": "user", "content": labels.get(kind, kind)})
    if kind == "next":
        advance(cfg)
    elif kind == "goto":
        teach_part(act[1], cfg)
    elif kind == "repeat":
        learner.observe_event(s.learner, "repeat", c["doc"], i)
        teach_part(i, cfg)
    elif kind == "simpler":
        learner.observe_event(s.learner, "simpler", c["doc"], i)
        teach_part(i, cfg, "tiny" if learner.stuck(s.learner, c["doc"], i) else "simpler")      # already re-explained twice: change the approach
    elif kind == "example":
        teach_part(i, cfg, kind)
    elif kind == "check":
        p = c["parts"][i]
        do_instruction(f"Write 3 short check questions on part {i + 1} ('{p.title}') that test understanding, not memory of wording. Then a line containing only ANSWERS: followed by short model answers.",
                       agent.Intent("instruct", c["doc"]), cfg, chunks=p.chunks, stream=False, split_answers=True, ctl=(i, n), mode="teach",
                       offline="Without an AI engine I can't write custom questions, but you can take an automatic quiz from your notes under Quiz.")
    elif kind == "finish":
        stem = Path(c["doc"]).stem.replace("_", " ")
        msg = _reply(f"Well done, we've covered all {n} parts of **{stem}**. Want the whole thing as study notes, or a quiz to check what stuck?", len(s.history), menu=c["doc"])
        s.course = None
        s.history.append(msg)
        say(msg, text="Well done, we've covered everything. What would you like to do next?")


def do_summary(text: str, intent, cfg: dict) -> None:
    s = st.session_state
    name, client = engine()
    setup_search(name)
    mid = len(s.history)
    style = intent.style if intent.style in summarize.STYLES else "points"
    with st.chat_message("assistant", avatar="\U0001F393"):
        with st.spinner(f"Reading {intent.doc}..."):
            if client is not None:
                used_ai()
            res = summarize.summarize(s.index, intent.doc, client, style, intent.first, intent.last)
        for w in res.warnings:
            st.warning(w)
        st.markdown(res.text)
        msg = _reply(res.text, mid, support="high" if res.mode == "ai" else "low",
                     note=f"Summary of {intent.doc}" + (f", pages {intent.first}-{intent.last}" if intent.first else "") + ("" if res.mode == "ai" else " (built from each topic\u2019s key sentences; add a Gemini key for one in simple words)."),
                     action=("Summarize", "Open in Summarize (downloads, web check)"))
        s.summary = {"doc": intent.doc, "res": res, "latest": None, "style": style}
        st.caption(msg["note"])
    s.history.append(msg)
    say(msg)


def do_quiz(text: str, intent, cfg: dict) -> None:
    s = st.session_state
    name, client = engine()
    setup_search(name)
    mid = len(s.history)
    n = max(3, min(intent.n or 5, 15))
    kinds = ["tf"] if re.search(r"true or false", text, re.I) else ["mcq", "short"] if re.search(r"mcq|multiple", text, re.I) is None else ["mcq"]
    docs = [intent.doc] if intent.doc and len(s.index.docs()) > 1 else cfg["docs"]
    with st.chat_message("assistant", avatar="\U0001F393"):
        with st.spinner("Writing questions from your notes..."):
            if client is not None:
                used_ai()
            qs = quiz.generate(s.index, client, n, intent.topic, kinds, docs=docs)
        if not qs and intent.topic:                                  # the topic words were not a heading: use everything
            qs = quiz.generate(s.index, client, n, None, kinds, docs=docs)
        if qs:
            s.quiz = {"qs": qs, "result": None, "id": time.time()}
            msg = _reply(f"I made a {len(qs)}-question quiz from your notes. Open it to answer and get marked.", mid,
                         action=("Quiz", "Take the quiz now"))
        else:
            msg = _reply("I couldn't build questions from that. Try another topic or name the file.", mid, support="none")
        st.markdown(msg["content"])
        if qs:
            st.button("Take the quiz now", key=f"act_{mid}", on_click=go, args=("Quiz",))
    s.history.append(msg)
    say(msg)


def do_exam(text: str, intent, cfg: dict) -> None:
    s = st.session_state
    name, client = engine()
    setup_search(name)
    mid = len(s.history)
    n = max(3, min(intent.n or 8, 20))
    docs = [intent.doc] if intent.doc and len(s.index.docs()) > 1 else cfg["docs"]
    with st.chat_message("assistant", avatar="\U0001F393"):
        with st.spinner("Writing..."):
            if client is not None:
                used_ai()
            items = quiz.exam_paper(s.index, client, intent.exam_kind, n, 50, intent.topic, docs)
        title = f"{intent.exam_kind.title()}: {intent.topic or 'All topics'}"
        s.exam = {"items": items, "title": title}
        body = quiz.exam_markdown(title, items) if items else "I couldn't build that from your notes. Try another topic."
        st.markdown(body)
        msg = _reply(body, mid, action=("Exams", "Open with marking guide and downloads") if items else None)
        if items:
            st.button("Open with marking guide and downloads", key=f"act_{mid}", on_click=go, args=("Exams",))
    s.history.append(msg)
    say(msg, text=f"I've written your {intent.exam_kind}. It's on your screen, and the marking guide is under Exams." if items else None)


def handle(text: str, cfg: dict, lesson: bool | None = None) -> None:
    s = st.session_state
    docs = s.index.docs()
    with st.chat_message("user"):
        st.markdown(text)
    mid = len(s.history)
    s.history.append({"role": "user", "content": text})
    L = s.learner
    found = learner.observe_text(L, text)
    if found.get("crisis"):                                  # a fixed, kind message: no AI-written text and no lesson
        msg = _reply(learner.CRISIS_REPLY, len(s.history))
        with st.chat_message("assistant", avatar="\U0001F393"):
            st.markdown(msg["content"])
        s.history.append(msg)
        say(msg, text="I'm really glad you told me. Please reach out to someone you trust today. It's written on your screen.")
        return
    intent = agent.route(text, docs) if lesson is None else agent.Intent("qa")
    c = s.get("course")
    if learner.pressure_only(text, found) and intent.kind in ("qa", "exam", "quiz"):
        weak = [t.name for t in s.tracker.weak()][:3]
        body = learner.PRESSURE_REPLY + (f"\n\nFrom your quizzes, start with: {', '.join(weak)}." if weak else "")
        msg = _reply(body, len(s.history), kind="support")
        with st.chat_message("assistant", avatar="\U0001F393"):
            st.markdown(body)
        s.history.append(msg)
        say(msg, text="With your exam close, let's use the time well. The plan is on your screen.")
        return
    if intent.kind == "qa" and learner.positive_only(text, found):
        body = learner.GLAD_REPLY if (c and c["doc"] in docs) else "You're welcome. Ask me anything about your notes whenever you like."
        with st.chat_message("assistant", avatar="\U0001F393"):
            st.markdown(body)
        s.history.append(_reply(body, len(s.history), kind="support"))
        return
    feeling = intent.kind == "qa" and learner.emotional_only(text, found)       # about how they feel, not a question about the notes
    line = learner.support_line(L, found, force=feeling)
    if line:
        with st.chat_message("assistant", avatar="\U0001F393"):
            st.markdown(line)
        s.history.append(_reply(line, len(s.history), kind="support"))
    if feeling:
        if not line:
            with st.chat_message("assistant", avatar="\U0001F393"):
                st.markdown("I'm here. Tell me what would help most: a smaller step, a different explanation, or a break.")
            s.history.append(_reply("I'm here. Tell me what would help most: a smaller step, a different explanation, or a break.", len(s.history), kind="support"))
        if c and c["doc"] in docs and _last_lesson_part() and not found.get("tired"):
            learner.observe_event(L, "simpler", c["doc"], c["i"])             # the part was too hard: make the step smaller right away
            L["awaiting"] = None
            teach_part(c["i"], cfg, "tiny" if learner.stuck(L, c["doc"], c["i"]) else "simpler")
        elif not found.get("tired") and not (c and c["doc"] in docs):
            msg = _reply("Tell me which topic feels hardest, or say \u201cteach me\u201d and a file name, and I'll start with the smallest piece.", len(s.history), kind="support")
            with st.chat_message("assistant", avatar="\U0001F393"):
                st.markdown(msg["content"])
            s.history.append(msg)
        return
    aw = L.get("awaiting")
    if aw and c and aw["doc"] == c["doc"] and not learner.worried(found) and learner.looks_like_answer(text):
        check_answer(text, aw, cfg)
        return
    if c and agent.CONTINUE.match(text) and c["doc"] in docs:
        if c["i"] + 1 < len(c["parts"]):
            advance(cfg)
        else:
            run_action(("finish",), cfg)
        return
    if intent.kind == "teach":
        start_course(intent.doc, cfg)
    elif intent.kind == "need_doc":
        verb = "teach me" if intent.style == "teach" else "summarise"
        msg = _reply("Which file should I use? You have: " + ", ".join(docs) + ". Say the name, for example \u201c" + verb + " " + Path(docs[0]).stem.replace("_", " ") + "\u201d.", mid + 1)
        with st.chat_message("assistant", avatar="\U0001F393"):
            st.markdown(msg["content"])
        s.history.append(msg)
        say(msg)
    elif intent.kind == "summary":
        do_summary(text, intent, cfg)
    elif intent.kind == "quiz":
        do_quiz(text, intent, cfg)
    elif intent.kind == "exam":
        do_exam(text, intent, cfg)
    elif intent.kind == "instruct":
        do_instruction(text, intent, cfg)
    else:
        ask(text, cfg, lesson)


SUGGEST = ["Summarise my notes in 5 bullet points", "Make 5 practice questions", "Turn the key ideas into a table",
           "Explain the main idea like I'm a beginner", "Write a 3-day study plan for these notes", "Give me 10 flashcards"]


def begin() -> None:
    st.session_state.stage = "upload"


def home() -> None:
    s = st.session_state
    hero, feats, steps = theme.landing_html()
    st.markdown(hero, unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.button("Get started  \u2192", key="begin", type="primary", on_click=begin, **STRETCH)
        st.markdown("<p class='dropnote' style='text-align:center'>Free to try \u00B7 no sign-up \u00B7 your files stay private</p>", unsafe_allow_html=True)
    if s.get("flash"):
        st.info(s.flash)
    _, rc, _ = st.columns([0.6, 5, 0.6])
    with rc:
        resume_card()
    st.markdown("<div class='sect'>How it works</div>", unsafe_allow_html=True)
    st.markdown(steps, unsafe_allow_html=True)
    st.markdown("<div class='sect'>What Mentora can do for you</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='feat'>{feats}</div>", unsafe_allow_html=True)


def upload_page() -> None:
    s = st.session_state
    _, mid, _ = st.columns([0.5, 4, 0.5])
    with mid:
        st.button("\u2190 Back", key="back_home", on_click=lambda: st.session_state.update(stage="home"))
        st.markdown("<div class='hero-wrap' style='padding-top:6px'><h1 class='hero-h' style='font-size:2.1rem'>Add your study material</h1>"
                    "<p class='hero-p'>Upload your notes, slides or a textbook chapter. Mentora reads them, then teaches you from them.</p></div>", unsafe_allow_html=True)
        with st.container(key="startcard"):
            files = st.file_uploader("Drop your notes, slides or textbooks here", type=["pdf", "docx", "pptx", "txt", "md"],
                                     accept_multiple_files=True, key="uploader_main")
            if files:
                add_uploads(files)
                st.rerun()
            if st.button("Or try it with sample notes", **STRETCH):
                for p in sorted(Path("samples").glob("*")):
                    _add_file(p.name, p.read_bytes())
                st.rerun()
            st.markdown("<p class='dropnote'>PDF, Word, PowerPoint or text \u00B7 up to 50 MB each. Private by default: your files stay on your computer unless you add an online AI key.</p>", unsafe_allow_html=True)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def welcome_new_files() -> None:
    """After an upload, Mentora asks what the student wants to do with the file(s), in one message however many were added."""
    s = st.session_state
    names = [n for n in s.pop("fresh", []) if n in s.index.docs()]
    if not names:
        return
    lines, first = [], None
    for name in names:
        chunks = [c for c in s.index.chunks if c.doc == name]
        words = sum(c.words for c in chunks)
        unit = {"page": "page", "slide": "slide"}.get(chunks[0].kind, "section")
        stem = Path(name).stem.replace("_", " ")
        parts = course.plan_course(s.index, name)
        lines.append((stem, f"**{stem}**: {_plural(len(set(c.number for c in chunks)), unit)}, {words:,} words"
                      + (f", taught in {len(parts)} parts" if len(parts) > 2 else "")))
        first = first or name
    if len(names) == 1:
        txt = ("I've read " + lines[0][1] + ".\n\n"
               + "**What would you like to do with it?** Pick one below, or just type your own request.")
        spoken = f"I've read {lines[0][0]}. What would you like to do with it? You can pick an option on screen, or tell me."
    else:
        txt = (f"I've read your {len(names)} files:\n\n" + "\n".join(f"- {t}" for _, t in lines)
               + f"\n\nLet's start with **{lines[0][0]}**: pick an option below. To use another file, just say its name, for example "
               f"\u201cteach me {lines[-1][0].lower()}\u201d.")
        spoken = f"I've read your {len(names)} files. Pick an option on screen to start with {lines[0][0]}, or tell me which file you want."
    msg = _reply(txt, len(s.history), menu=first)
    s.history.append(msg)
    say(msg, text=spoken)


def view_learn(cfg: dict) -> None:
    s = st.session_state
    if not s.history:
        resume_card()
    welcome_new_files()
    slot = st.container()                                            # the voice panel is filled in after the request is handled
    top = st.columns([3, 1.4])
    top[0].markdown("<div class='pagehead'>What would you like to do?</div><div class='pagesub'>Ask a question, pick a suggestion, or tell Mentora what to do with your notes.</div>", unsafe_allow_html=True)
    s.voice_on = top[1].toggle("\U0001F399\uFE0F Voice assistant", value=s.voice_on, help="Talk to Mentora and hear the answers in a male or female voice.")
    last_i = len(s.history) - 1
    for i, m in enumerate(s.history):
        render_msg(m, cfg, last=(i == last_i))
    if not s.history:
        st.markdown("<div class='chips'>Try one of these, or type your own instruction below:</div>", unsafe_allow_html=True)
        cols = st.columns(3)
        for i, t in enumerate(SUGGEST):
            cols[i % 3].button(t, key=f"sg_{i}", **STRETCH, on_click=lambda t=t: st.session_state.update(pending=(t, None)))
        hs = [h for h, _ in headings(s.index) if course.good_heading(h)][:4]
        if hs:
            cols = st.columns(2)
            for i, h in enumerate(hs):
                cols[i % 2].button(f"Teach me: {h}", key=f"teach_{i}", **STRETCH,
                                   on_click=lambda h=h: st.session_state.update(pending=(f"Teach me {h}", True)))
    got = None
    if s.voice_on:
        with slot:
            sp = s.speak or {}
            got = voice.assistant(cfg["lang"], cfg["voice"], cfg["rate"], speak=sp.get("text", ""), speak_id=sp.get("id"), key="mentora_voice",
                                  theme="dark" if s.get("dark") else "light")
    typed = st.chat_input("Ask anything, or tell Mentora what to do with your files...")
    if got and got.get("id") != s.last_voice_id:
        s.last_voice_id = got["id"]
        s.pending = (got["text"], None)
    if typed:
        s.pending = (typed, None)
    act = s.pop("act", None)
    if act:
        s.speak = None
        run_action(act, cfg)
        if s.voice_on:
            st.rerun()
    if s.pending:
        q, lesson = s.pending
        s.pending = None
        s.speak = None
        handle(q, cfg, lesson)
        if s.voice_on:
            st.rerun()
    if s.history:
        if st.button("Clear conversation"):
            s.history, s.speak, s.course = [], None, None
            s.learner["awaiting"] = None
            st.rerun()


# ---------------------------------------------------------------- quiz
def view_quiz(cfg: dict) -> None:
    s = st.session_state
    if not s.index.chunks:
        st.info("Add some study material first.")
        return
    _, client = engine()
    st.markdown("#### Test yourself")
    weak = [t.name for t in s.tracker.weak()]
    c1, c2, c3 = st.columns([3, 1, 2])
    topic_choices = ["Everything"] + [h for h, _ in headings(s.index)]
    topic = c1.selectbox("Topic", topic_choices, index=(topic_choices.index(weak[0]) if weak and weak[0] in topic_choices else 0))
    n = c2.number_input("Questions", 3, 15, 5)
    kinds = c3.multiselect("Types", ["mcq", "tf", "short"], default=["mcq", "tf", "short"],
                           format_func=lambda k: {"mcq": "Multiple choice", "tf": "True / false", "short": "Short answer"}[k])
    if client is None:
        st.caption("Search-only mode makes fill-in-the-blank questions. Add a Gemini key for richer questions and written-answer marking.")
    if st.button("Make quiz", type="primary") and kinds:
        with st.spinner("Writing questions from your notes..."):
            if client is not None:
                used_ai()
            qs = quiz.generate(s.index, client, int(n), None if topic == "Everything" else topic, kinds, docs=cfg["docs"])
        s.quiz = {"qs": qs, "result": None, "id": time.time()}
        if not qs:
            st.warning("I couldn't build questions from that. Try another topic.")
    qz = s.quiz
    if not qz or not qz["qs"]:
        return
    if qz["result"] is None:
        with st.form("quizform"):
            answers = []
            for i, q in enumerate(qz["qs"], 1):
                st.markdown(f"**{i}. {q.q}**")
                if q.options:
                    answers.append(st.radio("Your answer", q.options, index=None, key=f"q{qz['id']}_{i}", label_visibility="collapsed"))
                else:
                    answers.append(st.text_input("Your answer", key=f"q{qz['id']}_{i}", label_visibility="collapsed"))
            done = st.form_submit_button("Mark my quiz", type="primary")
        if done:
            res = []
            with st.spinner("Marking..."):
                for q, a in zip(qz["qs"], answers):
                    score, fb = quiz.grade(q, a or "", client if q.type == "short" and not q.q.startswith("Fill in") else None)
                    if not (a or "").strip():                       # skipped questions are not counted against the student
                        res.append((q, a, 0.0, "Skipped. " + q.explain if q.explain else f"Skipped. The answer is: {q.answer}"))
                        continue
                    res.append((q, a, score, fb))
                    s.tracker.record(q.topic, score, q.doc, q.where)
            qz["result"] = res
            marked = [r for r in res if (r[1] or "").strip()]
            learner.observe_quiz(s.learner, sum(r[2] for r in marked), len(marked))
            save_progress()
            st.rerun()
    else:
        res = qz["result"]
        total = sum(r[2] for r in res)
        st.success(f"You scored {total:g} / {len(res)}")
        if len(res) and total / len(res) < 0.5:
            st.info("That was a hard one, and that's useful: it shows exactly what to practise. Nothing here is a verdict on you. "
                    "Let's go back over the basics of the topics below, a little at a time.")
        for i, (q, a, score, fb) in enumerate(res, 1):
            icon = "✅" if score >= 1 else "\U0001F7E1" if score > 0 else "❌"
            st.markdown(f"{icon} **{i}. {q.q}**")
            st.caption(f"Your answer: {a or '(none)'}")
            st.write(fb)
            st.caption(f"From: {q.cite}")
        wrong = [r[0].topic for r in res if r[2] < 1]
        if wrong:
            st.info("Topics to revisit: " + ", ".join(dict.fromkeys(wrong)))
            st.button("Teach me the first one", on_click=lambda: (st.session_state.update(pending=(f"Teach me {wrong[0]}", True)), go("Chat")))
        if st.button("New quiz"):
            s.quiz = None
            st.rerun()


# ---------------------------------------------------------------- summaries
def view_summary(cfg: dict) -> None:
    s = st.session_state
    docs = s.index.docs()
    if not docs:
        st.info("Add some study material first.")
        return
    name, client = engine()
    setup_search(name)
    st.markdown("#### Summarise a document")
    c1, c2 = st.columns([3, 2])
    doc = c1.selectbox("File", docs)
    style = c2.selectbox("Style", list(summarize.STYLES), format_func=lambda k: summarize.STYLES[k][0], index=1)
    pages = summarize.doc_pages(s.index, doc)
    nums = [p[1] for p in pages]
    first = last = None
    if len(set(nums)) > 1:
        lo, hi = min(nums), max(nums)
        first, last = st.slider("Pages / slides to include", lo, hi, (lo, hi))
    web = st.toggle("Also check the web for what has changed (Google Search)", value=False, disabled=name != "Gemini",
                    help="Gemini searches Google for current information on this topic and lists what is new and what in your notes may be "
                         "outdated, with links. Shown separately and never mixed into the summary of your file.")
    if name != "Gemini":
        st.caption("Gemini is not connected, so the summary is built from each topic's key sentences. With Gemini connected you get study notes in simple words, and the web check.")
    if st.button("Summarise", type="primary"):
        with st.spinner("Reading the document..." if client else "Extracting..."):
            if client is not None:
                used_ai()
            res = summarize.summarize(s.index, doc, client, style, first, last)
            latest = None
            if web and name == "Gemini" and res.mode == "ai":
                latest = summarize.latest_update(Path(doc).stem.replace("_", " "), res.text, client)
        s.summary = {"doc": doc, "res": res, "latest": latest, "style": style}
    sm = s.get("summary")
    if not sm or sm["doc"] not in docs:
        return
    res, latest = sm["res"], sm["latest"]
    for w in res.warnings:
        st.warning(w)
    tag = "AI summary of your file, with pages" if res.mode == "ai" else "Topic-by-topic summary built from your file"
    st.markdown(f"<span class='badge b-high'>{tag}</span>", unsafe_allow_html=True)
    st.markdown(res.text)
    if latest is not None:
        st.markdown("##### From the web (not from your notes)")
        if latest["ok"]:
            st.markdown(latest["text"])
            if latest["sources"]:
                st.caption("Sources Google returned: " + " \u00b7 ".join(f"[{x['title']}]({x['url']})" for x in latest["sources"]))
            st.caption("Web information can be wrong or change again. Check the sources before relying on it.")
        else:
            st.info("The web check did not work: " + latest.get("why", "no result") + ".")
    a, b = st.columns(2)
    md = f"# {sm['doc']}\n\n{res.text}" + (f"\n\n## From the web (not from your notes)\n{latest['text']}" if latest and latest["ok"] else "")
    a.download_button("Download (.md)", md, f"summary-{Path(sm['doc']).stem}.md", **STRETCH)
    b.download_button("Download (.docx)", summarize.to_docx(f"Summary: {sm['doc']}", res.text, latest), f"summary-{Path(sm['doc']).stem}.docx", **STRETCH)


# ---------------------------------------------------------------- exams
def view_exam(cfg: dict) -> None:
    s = st.session_state
    if not s.index.chunks:
        st.info("Add some study material first.")
        return
    _, client = engine()
    st.markdown("#### Exam and assignment questions")
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    kind = c1.selectbox("Make a", ["exam paper", "assignment", "revision sheet"])
    topic = c2.selectbox("On", ["Everything"] + [h for h, _ in headings(s.index)])
    n = c3.number_input("Questions", 3, 20, 8)
    marks = c4.number_input("Total marks", 10, 100, 50, step=5)
    if st.button("Create it", type="primary"):
        with st.spinner("Writing..."):
            if client is not None:
                used_ai()
            s.exam = {"items": quiz.exam_paper(s.index, client, kind, int(n), int(marks), None if topic == "Everything" else topic, cfg["docs"]),
                      "title": f"{kind.title()}: {topic if topic != 'Everything' else 'All topics'}"}
    ex = s.exam
    if ex and ex["items"]:
        st.markdown(quiz.exam_markdown(ex["title"], ex["items"]))
        with st.expander("Marking guide"):
            st.markdown(quiz.exam_markdown(ex["title"], ex["items"], with_answers=True))
        a, b = st.columns(2)
        a.download_button("Download for students (.docx)", quiz.exam_docx(ex["title"], ex["items"]), "exam.docx", **STRETCH)
        b.download_button("Download with marking guide (.docx)", quiz.exam_docx(ex["title"], ex["items"], True), "exam-with-answers.docx", **STRETCH)


# ---------------------------------------------------------------- progress
def view_progress(cfg: dict) -> None:
    tr = st.session_state.tracker
    st.markdown("#### Your progress")
    st.caption(learner.describe(st.session_state.learner))
    if not any(t.asked for t in tr.topics.values()):
        st.info("Take a quiz and Mentora will start tracking what you find easy and what you find hard.")
        if tr.topics:
            st.caption("Topics you have asked about: " + ", ".join(t.name for t in tr.topics.values()))
        return
    a, b, c = st.columns(3)
    a.metric("Mastery", f"{int(tr.mastery() * 100)}%")
    b.metric("Topics practised", sum(1 for t in tr.topics.values() if t.asked))
    c.metric("Need work", len(tr.weak()))
    weak = tr.weak()
    if weak:
        st.markdown("##### Topics you struggle with")
        for t in weak:
            st.markdown(f"<div class='card'><b>{t.name}</b> &nbsp; {t.right:g}/{t.asked} correct"
                        f"<br><span style='color:#6b7785;font-size:13px'>{t.doc} {t.where}</span></div>", unsafe_allow_html=True)
        st.button("Practise my weak topics", type="primary",
                  on_click=lambda: (st.session_state.update(quiz=None), go("Quiz")))
    plan = tr.plan()
    if plan:
        st.markdown("##### Study plan")
        for i, (name, why) in enumerate(plan, 1):
            st.write(f"**{i}. {name}** – {why}")
    strong = tr.strong()
    if strong:
        st.markdown("##### Going well")
        st.write(", ".join(t.name for t in strong))
    rep = tr.repeated_asks()
    if rep:
        st.caption("You keep asking about: " + ", ".join(rep) + ". Worth a proper lesson and a quiz.")


# ---------------------------------------------------------------- main
init()
cfg = sidebar()
st.markdown(theme.css(bool(st.session_state.get("dark"))), unsafe_allow_html=True)
_name, _ = engine()
_pill = f"<span class='pillstat ok'>\u25CF {_name}</span>" if _name else "<span class='pillstat'>Search-only mode</span>"
VIEWS = ["Chat", "Summarize", "Quiz", "Exams", "Progress"]
ICONS = {"Chat": "\U0001F4AC Chat", "Summarize": "\U0001F4C4 Summarize", "Quiz": "\u2753 Quiz", "Exams": "\U0001F4DD Exams", "Progress": "\U0001F4C8 Progress"}
if not st.session_state.index.chunks:
    h1, h2 = st.columns([3, 2])
    h1.markdown(theme.LOGO, unsafe_allow_html=True)
    h2.markdown(f"<div class='topright'>{_pill}</div>", unsafe_allow_html=True)
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],[data-testid='stExpandSidebarButton']{display:none!important}</style>", unsafe_allow_html=True)
    (home if st.session_state.stage == "home" else upload_page)()
else:
    if st.session_state.view not in VIEWS:
        st.session_state.view = "Chat"
    h1, h2, h3 = st.columns([1.6, 5, 1.6])
    h1.markdown(theme.LOGO, unsafe_allow_html=True)
    h2.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed", format_func=lambda v: ICONS[v])
    h3.markdown(f"<div class='topright'>{_pill}</div>", unsafe_allow_html=True)
    st.markdown("<div class='head-sep'></div>", unsafe_allow_html=True)
    if st.session_state.view != "Chat":
        st.session_state.speak = None
    {"Chat": view_learn, "Summarize": view_summary, "Quiz": view_quiz, "Exams": view_exam, "Progress": view_progress}[st.session_state.view](cfg)

local_sync()
