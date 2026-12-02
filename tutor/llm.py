"""Language-model engines for Mentora: Gemini (online, needs a key) or a local model through Ollama (offline).

Both expose  .status()  and  .stream(messages, temperature, max_tokens, grounding)  and yield text chunks.
Without either, Mentora still works: retrieval and extractive answers need no model at all."""
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

HOST = os.environ.get("MENTORA_OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("MENTORA_MODEL", "qwen2.5:3b-instruct")
OPTIONS = {"temperature": 0.3, "top_p": 0.9, "num_ctx": 4096, "num_predict": 700, "repeat_penalty": 1.08}


class LocalLLM:
    rich = False        # small local model: keep replies short

    def __init__(self, host: str = HOST, model: str = MODEL, timeout: float = 120.0):
        self.host, self.model, self.timeout = host.rstrip("/"), model, timeout
        self._cache = (0.0, "offline")

    # -- availability ------------------------------------------------------------------
    def status(self, max_age: float = 8.0) -> str:
        """'ready', 'no_model' (Ollama runs but the model isn't pulled) or 'offline'."""
        now = time.time()
        if now - self._cache[0] < (45.0 if self._cache[1] == "offline" else max_age):
            return self._cache[1]
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=2) as r:
                names = [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
            want = self.model if ":" in self.model else self.model + ":latest"
            ok = want in names
            st = "ready" if ok else "no_model"
        except (urllib.error.URLError, OSError, ValueError):
            st = "offline"
        self._cache = (now, st)
        return st

    def warm(self) -> None:
        """Load the model into memory now, so the first reply is not the slow one."""
        try:
            req = urllib.request.Request(self.host + "/api/generate", data=json.dumps(
                {"model": self.model, "keep_alive": "30m"}).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=120).read()
        except (OSError, ValueError):
            pass

    def pull(self):
        """Download the model through Ollama. Yields (message, bytes_done, bytes_total)."""
        req = urllib.request.Request(self.host + "/api/pull", data=json.dumps({"model": self.model, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("error"):
                    raise OSError(obj["error"])
                yield obj.get("status", ""), int(obj.get("completed", 0) or 0), int(obj.get("total", 0) or 0)

    # -- generation --------------------------------------------------------------------
    def stream(self, messages: list, temperature: float | None = None, max_tokens: int | None = None,
               grounding: bool = False):
        """Yield text chunks. Raises OSError/URLError if the server stops answering."""
        opts = {**OPTIONS, **({"temperature": temperature} if temperature is not None else {}),
                **({"num_predict": max_tokens} if max_tokens else {})}
        body = json.dumps({"model": self.model, "messages": messages, "stream": True,
                           "options": opts, "keep_alive": "30m"}).encode()
        req = urllib.request.Request(self.host + "/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:
                if not line.strip():
                    continue
                obj = json.loads(line)
                piece = obj.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if obj.get("done"):
                    break


class GeminiLLM:
    """Google's Gemini through its REST API (an online engine: messages are sent to Google).

    The key is read from the environment, Streamlit secrets or typed into the app; it is never written to disk
    by Mentora and is sent in a header, not in the URL. One HTTPS connection is kept open between replies and
    the model's "thinking" is switched off or minimised, because for a short comforting reply it only adds delay.
    """
    BASE = "https://generativelanguage.googleapis.com/v1beta"
    rich = True         # capable model: fuller, warmer replies
    options = {"temperature": 0.3, "topP": 0.95, "maxOutputTokens": 1400}
    # Tried in order until the model accepts one; the choice is remembered per model for the life of the process.
    THINKING = ({"thinkingBudget": 0}, {"thinkingLevel": "minimal"}, {"thinkingLevel": "low"}, None)
    _think_ok: dict = {}

    RETRY_WAITS = (3.0, 8.0)

    def __init__(self, key: str, model: str | None = None, base: str | None = None, timeout: float = 60.0):
        self.key, self.base, self.timeout = (key or "").strip(), (base or os.environ.get("MENTORA_GEMINI_BASE") or self.BASE).rstrip("/"), timeout
        self.model = model or os.environ.get("MENTORA_GEMINI_MODEL", "") or ""
        self._cache = (0.0, "no_key")
        self.last_sources: list = []
        self._conn = None

    # -- plumbing ------------------------------------------------------------------------
    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def _connect(self, timeout: float | None = None):
        if self._conn is None:
            u = urllib.parse.urlparse(self.base)
            cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            self._conn = cls(u.netloc, timeout=timeout or self.timeout)
            self._prefix = u.path
        return self._conn

    def _request(self, method: str, path: str, body: dict | None = None, _retry: int = 0):
        """Send over the kept-alive connection (reconnecting once if it went stale). Raises HTTPError for 4xx/5xx."""
        data = None if body is None else json.dumps(body)
        headers = {"x-goog-api-key": self.key, "Content-Type": "application/json"}
        for attempt in (0, 1):
            conn = self._connect()
            try:
                conn.request(method, self._prefix + path, body=data, headers=headers)
                resp = conn.getresponse()
                break
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt:
                    raise
        if resp.status >= 400:
            detail = resp.read()                            # fully read, so the connection stays usable
            if method == "POST" and resp.status in (429, 500, 502, 503, 504) and _retry < len(self.RETRY_WAITS):
                time.sleep(self.RETRY_WAITS[_retry])        # busy or rate-limited for a moment: wait and try again
                return self._request(method, path, body, _retry + 1)
            err = urllib.error.HTTPError(self.base + path, resp.status, resp.reason, resp.headers, None)
            err.detail = detail.decode("utf-8", "ignore")[:400]
            raise err
        return resp

    def _pick_model(self, listing: dict) -> str:
        """Resolve the model to use from what the key can see.

        '' -> newest stable 'gemini-N-flash'; 'lite' -> newest 'gemini-N-flash-lite' (faster);
        an exact name -> that name if the key lists it, otherwise the automatic choice.
        """
        names = {m.get("name", "").removeprefix("models/"): m for m in listing.get("models", [])}
        want = (self.model or "").strip()
        if want and want.lower() not in ("lite", "flash-lite", "fast") and want in names:
            return want
        suffix = "-flash-lite" if want.lower() in ("lite", "flash-lite", "fast") else "-flash"
        best, best_v = "", -1.0
        for name, m in names.items():
            hit = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)" + re.escape(suffix), name)
            if hit and "generateContent" in m.get("supportedGenerationMethods", ["generateContent"]):
                if float(hit.group(1)) > best_v:
                    best, best_v = name, float(hit.group(1))
        return best or "gemini-2.5-flash"

    def status(self, max_age: float = 600.0) -> str:
        """'ready', 'no_key', 'bad_key' or 'offline'. Checked at most every ten minutes (offline: every minute)."""
        if not self.key:
            return "no_key"
        now = time.time()
        age = now - self._cache[0]
        if age < (60.0 if self._cache[1] == "offline" else max_age):
            return self._cache[1]
        try:
            self._connect(timeout=4)                       # short connect timeout so being offline never freezes the app
            resp = self._request("GET", "/models?pageSize=200")
            listing = json.loads(resp.read())
            self.model = self._pick_model(listing)
            if self._conn is not None and self._conn.sock is not None:
                self._conn.sock.settimeout(self.timeout)   # connection is now warm for the first reply
            st = "ready"
        except urllib.error.HTTPError as e:
            st = "bad_key" if e.code in (400, 401, 403) else "offline"
        except (http.client.HTTPException, OSError, ValueError):
            self.close()
            st = "offline"
        self._cache = (now, st)
        return st

    @staticmethod
    def to_contents(messages: list) -> tuple:
        """Chat messages -> (system text, Gemini 'contents'), merging consecutive turns from the same side."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents: list = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "model" if m["role"] == "assistant" else "user"
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"][0]["text"] += "\n" + m["content"]
            else:
                contents.append({"role": role, "parts": [{"text": m["content"]}]})
        if contents and contents[0]["role"] == "model":      # Gemini wants the chat to open with the user
            contents.insert(0, {"role": "user", "parts": [{"text": "(conversation started)"}]})
        return system, contents

    def _open_stream(self, body: dict, options: dict | None = None):
        model = self.model or "gemini-2.5-flash"
        path = f"/models/{model}:streamGenerateContent?alt=sse"
        known = self._think_ok.get(model, "unknown")
        attempts = [known] if known != "unknown" else list(self.THINKING)
        last = None
        for think in attempts:
            cfg = {**self.options, **(options or {})}
            if think:
                cfg["thinkingConfig"] = think
            try:
                resp = self._request("POST", path, {**body, "generationConfig": cfg})
                self._think_ok[model] = think
                return resp
            except urllib.error.HTTPError as e:
                if e.code != 400:                           # a real error (quota, bad key): do not keep guessing
                    raise
                last = e
        raise last

    def stream(self, messages: list, temperature: float | None = None, max_tokens: int | None = None,
               grounding: bool = False):
        """grounding=True lets Gemini search Google for current information; the pages it used end up in self.last_sources."""
        if not self.model:
            self.status(max_age=0)
        system, contents = self.to_contents(messages)
        body = {"contents": contents, "systemInstruction": {"parts": [{"text": system}]}}
        if grounding:
            body["tools"] = [{"google_search": {}}]
        self.last_sources = []                              # web pages Gemini used when grounding is on: [{"title", "url"}]
        opts = {}
        if temperature is not None:
            opts["temperature"] = temperature
        if max_tokens:
            opts["maxOutputTokens"] = max_tokens
        resp = self._open_stream(body, opts)
        done = False
        try:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    obj = json.loads(line[5:])
                except ValueError:
                    continue
                for cand in obj.get("candidates", [])[:1]:
                    for ch in (cand.get("groundingMetadata") or {}).get("groundingChunks", []):
                        web = ch.get("web") or {}
                        if web.get("uri") and web["uri"] not in [x["url"] for x in self.last_sources]:
                            self.last_sources.append({"title": web.get("title") or web["uri"], "url": web["uri"]})
                    for part in cand.get("content", {}).get("parts", []):
                        if part.get("text") and not part.get("thought"):
                            yield part["text"]
            resp.read()                                     # drain, so the connection can serve the next reply
            resp.close()
            done = True
        finally:
            if not done:                                    # abandoned or failed mid-stream: connection is unusable
                self.close()


def explain(e: Exception) -> str:
    """A plain-English reason for a failed Gemini call."""
    code = getattr(e, "code", None)
    detail = getattr(e, "detail", "") or ""
    if code == 429:
        return ("Gemini says you've used up its free limit for now (too many requests per minute, or today's free quota). "
                "Wait a minute and try again, or use a key from a project with billing. Free keys allow only a few requests per minute.")
    if code in (401, 403):
        return "Gemini rejected the key (it may be wrong, revoked, or not allowed for this model). Create a new key at aistudio.google.com/apikey and paste it again."
    if code == 404:
        return "Gemini could not find the model Mentora asked for. Remove any MENTORA_GEMINI_MODEL setting so Mentora picks one automatically."
    if code == 400:
        return "Gemini rejected the request" + (f" ({detail[:160]})" if detail else "") + ". Try again, or ask for a smaller part of the file."
    if code in (500, 502, 503, 504):
        return "Gemini is overloaded right now. Wait a moment and try again."
    if isinstance(e, (TimeoutError, OSError)):
        return "I couldn't reach Gemini (network problem or timeout). Check your internet connection and try again."
    return "Gemini did not answer (" + type(e).__name__ + "). Try again in a moment."
