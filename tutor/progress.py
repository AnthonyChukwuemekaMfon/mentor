"""Remembering what the student finds hard: per-topic accuracy, a Leitner box (spaced repetition) and a study plan."""
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field

DAY = 86400
# days until a topic is due again, by box (1 = shaky ... 5 = solid)
INTERVALS = {1: 0, 2: 1, 3: 3, 4: 7, 5: 16}


@dataclass
class Topic:
    name: str
    doc: str = ""
    where: str = ""
    asked: int = 0
    right: int = 0
    box: int = 1
    due: float = 0.0
    last: float = 0.0
    recent: list = field(default_factory=list)       # last 6 results, 1 = right, 0 = wrong

    @property
    def accuracy(self) -> float:
        return self.right / self.asked if self.asked else 0.0

    @property
    def recent_accuracy(self) -> float:
        last = self.recent[-4:]                           # the latest few answers matter most: improvement should show
        return sum(last) / len(last) if last else 0.0


class Tracker:
    def __init__(self):
        self.topics: dict = {}
        self.questions_asked = 0            # chat questions, used to spot topics the student keeps asking about
        self.asked_about: dict = {}

    def _get(self, name: str, doc: str = "", where: str = "") -> Topic:
        key = name.strip().lower()
        if key not in self.topics:
            self.topics[key] = Topic(name.strip(), doc, where)
        t = self.topics[key]
        if where and not t.where:
            t.doc, t.where = doc, where
        return t

    def record(self, name: str, correct: float, doc: str = "", where: str = "", now: float | None = None) -> Topic:
        """correct: 1, 0.5 or 0. A right answer moves the topic up a box; a wrong one sends it back to box 1."""
        now = time.time() if now is None else now
        t = self._get(name, doc, where)
        t.asked += 1
        t.right += correct
        t.recent = (t.recent + [correct])[-6:]
        t.last = now
        if correct >= 1:
            t.box = min(5, t.box + 1)
        elif correct >= 0.5:
            t.box = max(1, t.box)
        else:
            t.box = 1
        t.due = now + INTERVALS[t.box] * DAY
        return t

    def note_question(self, name: str, doc: str = "", where: str = "") -> None:
        """The student asked about this topic in chat. Asking again and again is a weak signal worth keeping."""
        t = self._get(name, doc, where)
        self.asked_about[t.name.lower()] = self.asked_about.get(t.name.lower(), 0) + 1
        self.questions_asked += 1

    # -- views ----------------------------------------------------------------------------------
    def weak(self, min_attempts: int = 2) -> list:
        """Topics the student is getting wrong, worst first. Needs a few attempts so one slip is not a 'weakness'."""
        out = [t for t in self.topics.values() if t.asked >= min_attempts and t.recent_accuracy < 0.7]
        return sorted(out, key=lambda t: (t.recent_accuracy, -t.asked))

    def due(self, now: float | None = None) -> list:
        now = time.time() if now is None else now
        return sorted((t for t in self.topics.values() if t.asked and t.due <= now), key=lambda t: t.due)

    def strong(self) -> list:
        return sorted((t for t in self.topics.values() if t.asked >= 2 and t.recent_accuracy >= 0.85 and t.box >= 3),
                      key=lambda t: -t.box)

    def repeated_asks(self, n: int = 3) -> list:
        return [name for name, c in sorted(self.asked_about.items(), key=lambda x: -x[1]) if c >= n]

    def mastery(self) -> float:
        seen = [t for t in self.topics.values() if t.asked]
        return round(sum((t.box - 1) / 4 for t in seen) / len(seen), 2) if seen else 0.0

    def plan(self, now: float | None = None) -> list:
        """A short, ordered study plan: weakest first, then what is due for review."""
        steps, seen = [], set()
        for t in self.weak():
            steps.append((t.name, f"Re-learn: you got {t.right:g} of {t.asked} right. Ask for a mini-lesson, then retake a quiz."))
            seen.add(t.name)
        for t in self.due(now):
            if t.name not in seen:
                steps.append((t.name, "Review: it is time to check you still remember this."))
        return steps[:6]

    # -- saving ---------------------------------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps({"v": 1, "topics": {k: asdict(t) for k, t in self.topics.items()}, "asked": self.asked_about,
                           "n": self.questions_asked})

    @classmethod
    def from_json(cls, raw: str) -> "Tracker":
        tr = cls()
        try:
            d = json.loads(raw)
            for k, v in d.get("topics", {}).items():
                tr.topics[k] = Topic(**{f: v[f] for f in Topic.__dataclass_fields__ if f in v})
            tr.asked_about = {str(k): int(v) for k, v in d.get("asked", {}).items()}
            tr.questions_asked = int(d.get("n", 0))
        except (ValueError, TypeError, KeyError):
            pass
        return tr


class Store:
    """Local SQLite file: progress plus the uploaded files, so a student's library survives a restart (personal use only)."""

    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v BLOB);"
                              "CREATE TABLE IF NOT EXISTS files(name TEXT PRIMARY KEY, data BLOB, added REAL);")

    def save_progress(self, tr: Tracker) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv VALUES('progress', ?)", (tr.to_json(),))
        self.db.commit()

    def load_progress(self) -> Tracker:
        row = self.db.execute("SELECT v FROM kv WHERE k='progress'").fetchone()
        return Tracker.from_json(row[0]) if row else Tracker()

    def save_file(self, name: str, data: bytes) -> None:
        self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (name, data, time.time()))
        self.db.commit()

    def files(self) -> list:
        return self.db.execute("SELECT name, data FROM files ORDER BY added").fetchall()

    def delete_file(self, name: str) -> None:
        self.db.execute("DELETE FROM files WHERE name=?", (name,))
        self.db.commit()
