# Mentora: your personal AI tutor (RAG)

Upload lecture notes, slides and textbooks. Mentora teaches from **your own materials**, shows the page or slide each answer came from,
quizzes you, writes exam questions, and keeps track of the topics you struggle with. You can talk to it and it can talk back.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```
Click **Try it with sample notes**, or upload your own PDF / DOCX / PPTX / TXT / MD files in the sidebar.

## Make it smarter (optional, free)
Without any key Mentora still works: it searches your notes and answers with the most relevant sentences, each cited. For full
teaching-style explanations, quizzes written by AI and marking of written answers, add a **Gemini API key** (Google AI Studio, free):
put it in `.streamlit/secrets.toml` (`GEMINI_API_KEY = "..."`) or, when deployed, in Streamlit Cloud's Settings, Secrets. The app has no key box on purpose: visitors never see or enter a key.
Or run a local model with Ollama (`ollama pull qwen2.5:3b-instruct`); it is used automatically when running on your own computer.
Never put a key in the code or in GitHub.

## What makes it more useful than a general chatbot
| | General chatbot | Mentora |
|---|---|---|
| Answers from *your* course | Guesses from the internet | Retrieves from your files; cites `file, p. 4` / `slide 3` |
| When it does not know | Often makes something up | Says "not in your materials" (strict mode), or labels general knowledge as such |
| Can you check it? | Rarely | Every answer has numbered sources with the passage, and a "how well covered" badge |
| Remembers what you find hard | No | Quiz results feed a per-topic tracker with spaced review; hard topics are explained more simply next time |
| Test you | Only if asked | Quizzes, exam papers and assignments with a marking guide, exported to Word |

Honest limits: it cannot know anything that is not in your files (in strict mode), scanned PDFs without text need OCR first,
and small local models explain less well than Gemini.

## How it avoids making things up (with an AI engine)
No system can promise zero errors, so Mentora stacks defences, and the last one is code, not the model's good behaviour:
1. **Retrieval first.** Keyword search (BM25 + TF-IDF) and, with a Gemini key, meaning-based search (embeddings) are fused. The model only sees the best passages from *your* files.
2. **Quote-or-remove.** The model must return each claim with a word-for-word quote and a source number. The code checks that the quote really is in that passage, that the claim adds no new number, does not flip a "not", and does not bring in ideas missing from the quote. Anything that fails is removed. If nothing survives, you get "I couldn't back an answer with your notes" and not a guess. One retry is allowed, with the reasons it was rejected.
3. **The model may refuse.** It can say the notes don't answer the question. Weak matches are passed to it to judge, and its claims still have to pass step 2.
4. **Honest labels.** A confidence badge, numbered sources with the quote used, and any analogy is labelled "not from your notes". With "Only use my materials" off, general knowledge is labelled as such and is *not* verified.
5. **Follow-ups** ("why is that bad?") are rewritten into full questions by the model before searching. Quiz questions whose answer is not in the source passage are dropped.

What this cannot do: it proves a claim is *supported by a quote*, not that the notes themselves are right; a claim that is a loose paraphrase of its quote can still slip through the keyword test; and verified answers appear all at once rather than streaming. Turn **Verify every claim** off for streaming (less strict).

## Summaries and the latest information (Gemini)
Open **Summarize**, pick a file, a style (short summary, key points, study notes, explain simply) and optionally a page range.
- **The summary comes only from your file.** Long files are read in parts and combined; every point carries its page or slide, and any line citing a page that does not exist is dropped (if the whole summary is bad, it is replaced by a plain extract with a warning). Very long files are sampled evenly: pick a page range to cover the rest.
- **Latest information:** switch on *Also check the web for what has changed*. Gemini then uses **Google Search grounding** to list what is new and what in your notes may be outdated, with links to the pages it used. It appears in a separate section labelled "not from your notes", is never mixed into the summary, and can still be wrong, so check the links.
- Download the result as Markdown or Word. Without a Gemini key you get a basic extract (central sentences with pages) and no web check.
Needs a Gemini key (see above). Search grounding may have its own, smaller limits on Google's free tier; if the web check fails, the summary still works.

## Voice
- **Ask by voice:** the microphone button on the Learn page (Chrome or Edge; needs internet for recognition and microphone permission).
- **Hear lessons:** choose *Female* or *Male* teacher voice in the sidebar. The answer is read aloud and the words appear as they are spoken.
  You can change the exact voice, speed, pause and stop. Voices come from your device, so what you hear depends on your browser and system
  (Windows and Edge have the most natural English voices). If your device has no voice of the chosen gender, pitch is shifted so the two still differ.
- Browsers may need one click on **Listen** the first time before they allow sound. Nothing is recorded or stored by Mentora.

## Where your data goes
On your own computer: files and progress are saved in `data/mentora.db`. On a public host (Streamlit Cloud, Hugging Face): nothing is saved on the server,
uploads are limited (25 MB, 10 files) and you download/upload a progress file to keep your history. Set `MENTORA_PUBLIC=1` to force this mode.
With a Gemini key, your question and the matching passages are sent to Google. Without one, nothing leaves your machine.
Optional limits: `MENTORA_MAX_AI_PER_HOUR`, `MENTORA_DAILY_AI_CAP`.

## How it works
`tutor/ingest.py` reads files into pages/slides/sections and splits them into overlapping passages. `tutor/index.py` finds passages with BM25 and TF-IDF
combined by reciprocal-rank fusion (no model download), and scores how well the notes cover a question. `tutor/answer.py` builds the grounded prompt, checks the
citations the model returns (invented source numbers are removed) and falls back to quoting the notes if the model is unavailable.
`tutor/quiz.py` makes and marks quizzes and exams; `tutor/progress.py` does the Leitner spaced-repetition tracking. Voice lives in `components/`.
FAISS/Chroma were not needed at this scale (a whole textbook is a few thousand passages); swap in embeddings in `index.py` if you index a library.

## Tests
`pip install pytest && pytest` (177 tests, including cheating-model tests: invented quotes, numbers and negations are all caught, and a fake Gemini server for embeddings) and `python tests/eval_retrieval.py`: on 31 hand-written questions over the 4 sample files the right page is
in the top 3 for 97% (MRR 0.97), and 12/12 off-topic questions are refused. That set is small and I tuned against it, so expect lower on your own, messier files.


## The website-style interface, voice assistant and instructions

- **Landing page**: upload your files (or try the sample notes), then use the top navigation: Chat, Summarize, Quiz, Exams, Progress.
- **Tell it anything**: the chat box follows instructions over your files, e.g. "summarise pages 3 to 5 in 5 bullets", "make 10 multiple choice questions on inflation",
  "create an exam paper", "turn the economics notes into a table", "explain it in Pidgin", "write a 3-day study plan". Summaries, quizzes and exams are routed to
  their own tools; everything else is done by the AI engine from your passages, with [n] source references that are checked. Without a Gemini key or local model,
  Mentora can only show the matching passages for such instructions.
- **Voice assistant**: switch on "Voice assistant" in Chat. Tap the orb, speak, press the red button when done; Mentora answers aloud in a male or female voice
  (sidebar) while the words appear as they are spoken, then listens again. Uses your browser's built-in speech (Chrome or Edge); no key needed.

## Upload flow, gradual teaching and themes

- After you upload a file Mentora tells you how big it is and asks what to do: teach it step by step, summarise, quiz, exam paper, show the outline, or type your own request.
- **Teach step by step** splits the file into parts (about 650 words each, at heading changes) and teaches one at a time. After each part: Next, Explain simpler, Another example,
  Test me on this (questions, answers hidden until you open them), Repeat, Outline, or Jump to any part. Typing "next" or "continue" also works. Needs a Gemini key or local model;
  without one it shows the part's passages.
- Switch **Light theme** at the top of the sidebar.


## Carry on where you stopped (browser storage)

Close the tab, come back tomorrow, and Mentora offers **Continue where I stopped**: your chat, the lesson part you were on, what you find hard and how the session was going come back.
- **Where it lives:** in your own browser (localStorage), compressed (JSON, then zlib, then base64) so it stays small. Nothing extra is sent to a server.
- **On a shared site** (Streamlit Cloud etc., where the server keeps nothing) the text of your uploaded notes is kept in the browser too, so your library comes back. If your notes are too big for the browser's limit, Mentora keeps everything else, tells you which file did not fit, and asks you to upload it again.
- **On your own computer** the files already live in `data/mentora.db`, so only the chat and your place are kept in the browser.
- **Control:** sidebar, *Remember my session in this browser* (turn off on a shared computer) and *Forget this session on this device*. Saved copies expire after 60 days.
- **Safety:** whatever the browser holds is treated as untrusted. It is size-limited, checked field by field, and a damaged or edited value is ignored. A saved session is never overwritten before you choose Continue or Start fresh.
- Code: `tutor/snapshot.py`, `tutor/localstore.py`, `components/local_store/`.

## Noticing when you are struggling (`tutor/learner.py`)

A good tutor changes what it does when someone is lost, tired or losing heart. Mentora keeps a small picture of how the session is going, from what you type, which buttons you press and your quiz and check-question results:
- **"I don't understand"** after a lesson part explains that part again in simpler words, and does not mistake it for an answer to the check question.
- **Pressing *Explain simpler* twice** on the same part makes Mentora change approach (the first two ideas only, in tiny steps) instead of repeating itself.
- **Feelings are answered as feelings.** "I'm so stupid, I can't do this" gets a kind line and a smaller step, not "this isn't in your notes". Tired students are offered a break; "my exam is tomorrow" gets a quick plan, not an exam paper.
- **The AI is told** (notes added to the prompt) to use very simple words, one idea at a time, and not to praise too much or promise they will pass. The reading level drops to *simple* while a student is struggling.
- **"Check yourself" answers are marked.** Type your answer to the check question and Mentora marks it against that part of your notes (CORRECT / PARTLY / NOT YET, gently), gives a wrong answer one more try, and feeds the result into your progress tracker. Needs an AI engine.
- **Quiz results** feed the same picture; a bad quiz is met with encouragement, not a verdict.
- **Danger words** ("I want to die" and similar) get a fixed, kind message that points to a trusted person and emergency services, with no AI-written text and no lesson.

Honest limits: these are plain English keyword rules. They miss a lot, they only work in English, and nobody (students, teachers, counsellors) has validated them. They change how gently and slowly Mentora teaches; they never block a lesson, and Mentora does not diagnose anyone. It is a study tool, not support for someone in real difficulty. The AI side was tested here with a scripted stand-in for Gemini, not the real service.


## Look and flow
- Opens on a home page with a **Get started** button; the upload screen appears only after you click it (nothing to upload on the front page or sidebar until then).
- Light theme by default; dark mode toggle is in the sidebar once you have added notes.
- Lessons and open-ended answers follow a tutor structure: what you'll achieve, a real-life scenario, the idea in simple words, step-by-step detail, recap and a check question. Ask for a specific format (table, flashcards, N questions) and you get exactly that instead.
