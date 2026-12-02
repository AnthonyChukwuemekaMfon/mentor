"""Look and feel: a light, friendly interface. One set of rules, two palettes (light is the default, dark is optional)."""

LIGHT_VARS = """
:root{--bg:#f6f8ff;--bg2:#eef1ff;--surface:#ffffff;--surface2:#f3f5ff;--text:#1c2340;--muted:#5d6788;--faint:#8a93b3;--border:#e1e6f7;--border2:#cdd4f2;
--accent:#4f46e5;--accent2:#6366f1;--accent-soft:#eef0ff;--accent-text:#3730a3;--on-accent:#ffffff;
--ok:#0b7a55;--ok-soft:#e5f7ef;--ok-line:#b5e6cf;--warn:#8a5300;--warn-soft:#fff3d9;--warn-line:#f1d391;--bad:#a8223f;--bad-soft:#ffe8ed;--bad-line:#f5bac8;
--info:#3a3fa6;--info-soft:#ecedff;--info-line:#c9cdf5;--user:#eef0ff;--user-line:#d5d9fb;--shadow:0 6px 22px rgba(60,70,150,.08);--shadow2:0 2px 8px rgba(60,70,150,.07);
--blob1:rgba(99,102,241,.13);--blob2:rgba(34,211,238,.12);}
"""
DARK_VARS = """
:root{--bg:#0f1428;--bg2:#141a35;--surface:#171e3a;--surface2:#1d2547;--text:#e8ecf8;--muted:#a3aed0;--faint:#7e89ae;--border:#2a3463;--border2:#3a4682;
--accent:#818cf8;--accent2:#6366f1;--accent-soft:#252b5c;--accent-text:#c7d2fe;--on-accent:#101531;
--ok:#6ee7b7;--ok-soft:#0f2f25;--ok-line:#14532d;--warn:#fcd34d;--warn-soft:#33270b;--warn-line:#6b4e0a;--bad:#fda4af;--bad-soft:#3a1420;--bad-line:#7f1d1d;
--info:#a5b4fc;--info-soft:#1e2150;--info-line:#3b3f9a;--user:#262c63;--user-line:#3b43a0;--shadow:0 6px 22px rgba(0,0,0,.35);--shadow2:0 2px 8px rgba(0,0,0,.3);
--blob1:rgba(99,102,241,.22);--blob2:rgba(34,211,238,.10);}
"""

RULES = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"],.stApp{font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
.stApp{background:radial-gradient(900px 520px at 8% -8%,var(--blob1),transparent 62%),radial-gradient(800px 460px at 100% 0%,var(--blob2),transparent 62%),var(--bg)!important;color:var(--text)!important}
.stApp,.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"] p{color:var(--text)}
.stApp [data-testid="stCaptionContainer"],.stApp small{color:var(--muted)!important}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.block-container{max-width:1060px;padding-top:1.1rem;padding-bottom:6rem}
h1,h2,h3,h4,h5{letter-spacing:-.015em;font-weight:700}
a{color:var(--accent)}

/* header: logo, tabs, status */
.logo{display:flex;align-items:center;gap:10px;font-weight:800;font-size:1.28rem;color:var(--text);padding:4px 0}
.logo i{font-style:normal;display:grid;place-items:center;width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,var(--accent2),#22b8cf);font-size:20px;box-shadow:var(--shadow2)}
.tag{color:var(--muted);font-size:.9rem}
.pillstat{display:inline-block;font-size:12.5px;font-weight:600;padding:5px 13px;border-radius:999px;border:1px solid var(--border2);color:var(--accent-text);background:var(--accent-soft);white-space:nowrap}
.pillstat.ok{color:var(--ok);border-color:var(--ok-line);background:var(--ok-soft)}
.topright{text-align:right;padding-top:6px}
.head-sep{height:1px;background:var(--border);margin:10px 0 18px}

/* tabs = the horizontal radio */
.st-key-view [role="radiogroup"]{background:var(--surface);border:1px solid var(--border);border-radius:999px;padding:4px;width:fit-content;max-width:100%;flex-wrap:wrap;gap:2px;box-shadow:var(--shadow2)}
.st-key-view [role="radiogroup"] label{background:transparent;border-radius:999px;padding:7px 16px;margin:0;color:var(--muted);transition:all .15s;cursor:pointer}
.st-key-view [role="radiogroup"] label:hover{background:var(--accent-soft);color:var(--accent-text)}
.st-key-view [role="radiogroup"] label>div:first-child,.st-key-view [data-baseweb="radio"]>div:first-child{display:none}
.st-key-view [role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,var(--accent2),var(--accent));box-shadow:0 4px 12px rgba(79,70,229,.3)}
.st-key-view [role="radiogroup"] label:has(input:checked) *{color:#fff!important}
.st-key-view [role="radiogroup"] label p{font-weight:600;font-size:14.5px}

/* landing */
.hero-wrap{text-align:center;padding:30px 8px 8px}
.eyebrow{display:inline-block;font-size:12.5px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--accent-text);background:var(--accent-soft);border:1px solid var(--border2);padding:5px 14px;border-radius:999px}
.hero-wrap .hero-h{font-size:clamp(2rem,4.6vw,3.2rem);line-height:1.12;font-weight:800;margin:16px auto 12px!important;padding:0!important;max-width:760px;color:var(--text);text-align:center}
.grad{background:linear-gradient(90deg,var(--accent),#0ea5c6);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero-wrap .hero-p{color:var(--muted);font-size:1.08rem;max-width:620px;margin:0 auto!important;line-height:1.6;text-align:center}
.st-key-startcard{box-sizing:border-box;background:var(--surface);border:1px solid var(--border);border-radius:24px;padding:22px 0 18px;box-shadow:var(--shadow);margin:20px 0 8px}
.st-key-startcard{align-items:center}
.st-key-startcard>div{width:calc(100% - 48px)!important;max-width:calc(100% - 48px)!important;margin:0!important;box-sizing:border-box}
.st-key-startcard .stButton,.st-key-startcard .stButton>button{width:100%!important}
.startsteps{display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin:0 0 12px}
.startsteps span{font-size:13px;font-weight:600;color:var(--muted);background:var(--surface2);border-radius:999px;padding:5px 13px}
.startsteps b{color:var(--accent-text);margin-right:6px}
.dropnote{color:var(--faint);text-align:center;font-size:.88rem;margin:10px 0 0;box-sizing:border-box;max-width:100%;overflow-wrap:anywhere}
.sect{font-size:1.35rem;font-weight:800;margin:36px 0 12px;text-align:center}
.feat{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px;margin:8px 0 18px}
.fcard{border:1px solid var(--border);background:var(--surface);border-radius:20px;padding:18px;box-shadow:var(--shadow2);transition:transform .15s,box-shadow .15s}
.fcard:hover{transform:translateY(-3px);box-shadow:var(--shadow)}
.fcard .ic{display:grid;place-items:center;width:44px;height:44px;border-radius:13px;font-size:22px;margin-bottom:10px;background:var(--accent-soft)}
.fcard:nth-child(3n+2) .ic{background:var(--ok-soft)}.fcard:nth-child(3n+3) .ic{background:var(--warn-soft)}
.fcard b{font-size:1.02rem;color:var(--text)}.fcard p{color:var(--muted);margin:.35rem 0 0;font-size:.92rem;line-height:1.5}

/* cards, badges */
.card{border:1px solid var(--border);border-radius:18px;padding:13px 17px;background:var(--surface);margin-bottom:10px;box-shadow:var(--shadow2)}
.panel{border:1px solid var(--border);border-radius:20px;background:var(--surface);padding:10px 14px;margin:6px 0 14px;box-shadow:var(--shadow2)}
.badge{display:inline-block;padding:3px 11px;border-radius:999px;font-size:12.5px;font-weight:600}
.b-high{background:var(--ok-soft);color:var(--ok);border:1px solid var(--ok-line)}.b-medium{background:var(--warn-soft);color:var(--warn);border:1px solid var(--warn-line)}
.b-general{background:var(--info-soft);color:var(--info);border:1px solid var(--info-line)}.b-none{background:var(--bad-soft);color:var(--bad);border:1px solid var(--bad-line)}
.cite{background:var(--accent-soft);color:var(--accent-text);border-radius:6px;padding:0 6px;font-size:.85em;font-weight:700}
.chips{color:var(--muted);font-size:.92rem;margin:4px 0 8px}
.pagehead{font-size:1.15rem;font-weight:800;margin:2px 0 2px}.pagesub{color:var(--muted);font-size:.93rem;margin:0 0 10px}

/* chat */
[data-testid="stChatMessage"]{background:var(--surface);border:1px solid var(--border);border-radius:20px;padding:14px 18px;margin-bottom:12px;box-shadow:var(--shadow2)}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){background:var(--user);border-color:var(--user-line);box-shadow:none}
[data-testid="stBottomBlockContainer"],[data-testid="stBottom"]>div{background:transparent!important}
[data-testid="stChatInput"],[data-testid="stChatInput"]>div,[data-testid="stChatInput"] div[data-baseweb="textarea"],[data-testid="stChatInput"] div[data-baseweb="base-input"]{background:var(--surface)!important}
[data-testid="stChatInput"]{border-radius:24px;border:1px solid var(--border2);box-shadow:var(--shadow)}
[data-testid="stChatInput"] textarea{font-size:16px;color:var(--text)!important;background:var(--surface)!important}
[data-testid="stChatInput"] textarea::placeholder{color:var(--faint)!important}
[data-testid="stChatInput"] button{background:var(--accent-soft)!important}

/* buttons */
.stButton>button,.stDownloadButton>button{border-radius:13px;border:1px solid var(--border2);background:var(--surface);color:var(--text);font-weight:600;padding:.45rem 1rem;box-shadow:var(--shadow2);transition:all .15s}
.stButton>button:hover,.stDownloadButton>button:hover{background:var(--accent-soft);color:var(--accent-text);border-color:var(--accent2);transform:translateY(-1px)}
.stButton>button p,.stDownloadButton>button p{color:inherit}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{background:linear-gradient(135deg,var(--accent2),var(--accent))!important;border:0!important;color:#fff!important;box-shadow:0 6px 16px rgba(79,70,229,.28)}
.stButton>button[kind="primary"] *,[data-testid="stBaseButton-primary"] *{color:#fff!important}
.stButton>button[kind="primary"]:hover{filter:brightness(1.06);transform:translateY(-1px)}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"]{background:var(--surface);color:var(--text);border-color:var(--border2)}

/* inputs */
[data-testid="stFileUploader"] section{background:var(--surface2);border:2px dashed var(--border2);border-radius:18px;padding:18px}
[data-testid="stFileUploader"] section:hover{border-color:var(--accent2);background:var(--accent-soft)}
[data-testid="stFileUploader"] section *{color:var(--text)!important}
[data-testid="stFileUploader"] small{color:var(--muted)!important}
[data-testid="stFileUploader"] button{background:var(--surface);color:var(--accent-text)!important;border:1px solid var(--border2)}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"],input,textarea{background:var(--surface)!important;color:var(--text)!important;border-color:var(--border2)!important;border-radius:12px}
[data-baseweb="popover"] *,[data-baseweb="menu"] *{background:var(--surface);color:var(--text)}
[data-baseweb="select"] svg{fill:var(--muted)!important}
[data-baseweb="radio"]>div:first-child{background:var(--surface)!important;border-color:var(--accent2)!important}
div[role="progressbar"]{background:var(--border)!important}
[data-testid="stProgress"] p{color:var(--muted)}

/* panels */
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border)}
[data-testid="stSidebar"] *{color:var(--text)}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{color:var(--muted)!important}
[data-testid="stSidebar"] .stButton>button[kind="primary"] *{color:#fff!important}
[data-testid="stExpander"],div[data-testid="stForm"]{border:1px solid var(--border);border-radius:16px;background:var(--surface);box-shadow:none}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--text)!important;font-weight:600}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--border);border-radius:18px;padding:14px 18px;box-shadow:var(--shadow2)}
[data-testid="stMetric"] *{color:var(--text)}
[data-testid="stAlert"]{border-radius:14px}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section{padding:12px}
.side-lib{font-size:13.5px;line-height:1.3;padding:2px 0}
.side-lib small{color:var(--faint)}
.side-h{font-size:11.5px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:var(--faint)!important;margin:14px 0 6px}
[data-testid="stFileUploaderDropzone"]{flex-wrap:wrap;gap:10px}
.st-key-begin button{font-size:1.1rem!important;padding:.85rem 1.4rem!important;border-radius:999px!important;box-shadow:0 10px 24px rgba(79,70,229,.28)}
@media (max-width:900px){[data-testid="stFileUploaderDropzone"]{flex-direction:column;align-items:flex-start}[data-testid="stFileUploaderDropzone"]>div{width:100%}}
@media (max-width:700px){.hero-wrap{padding-top:14px}.tag{display:none}.st-key-startcard>div{width:calc(100% - 24px)!important}.topright{text-align:left}}
"""


def css(dark: bool = False) -> str:
    return "<style>" + (DARK_VARS if dark else LIGHT_VARS) + RULES + "</style>"


FEATURES = [
    ("\U0001F4AC", "Ask anything", "Ask a question, or tell Mentora what to do: “make 10 questions from chapter 2”, “turn this into a table”, “explain it in Pidgin”."),
    ("\U0001F4CC", "Answers you can check", "Every answer points to the page or slide it came from, and says so plainly when your notes don't cover something."),
    ("\U0001F9ED", "Learn step by step", "Big notes are taught in small parts, at your pace. Stuck? Say so and Mentora explains it a simpler way."),
    ("\U0001F4DD", "Quizzes and exams", "Practice quizzes, exam papers and assignments with marking guides, ready to download as Word files."),
    ("\U0001F4C8", "Knows what's hard for you", "Mentora tracks your weak topics and builds your study plan, so you spend time where it counts."),
    ("\U0001F399️", "Talk to it", "Switch on the voice assistant to speak your questions and hear the answers read back."),
]
STEPS = [("1", "Add your notes"), ("2", "Ask or choose what to do"), ("3", "Learn with page references")]

LOGO = "<div class='logo'><i>\U0001F393</i>Mentora</div>"


def landing_html() -> tuple:
    feats = "".join(f"<div class='fcard'><div class='ic'>{i}</div><b>{t}</b><p>{d}</p></div>" for i, t, d in FEATURES)
    steps = "<div class='startsteps'>" + "".join(f"<span><b>{n}</b>{t}</span>" for n, t in STEPS) + "</div>"
    hero = ("<div class='hero-wrap'><span class='eyebrow'>Your personal AI tutor</span>"
            "<h1 class='hero-h'>Study smarter from <span class='grad'>your own notes</span></h1>"
            "<p class='hero-p'>Add your notes, slides or textbooks. Mentora teaches them step by step, answers your questions and quizzes you, "
            "and always shows where each answer came from.</p></div>")
    return hero, feats, steps
