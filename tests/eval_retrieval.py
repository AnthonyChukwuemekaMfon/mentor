"""Retrieval check on the four sample files. Small and hand-written, so treat the numbers as a sanity check, not a benchmark.
Run:  python tests/eval_retrieval.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tutor import ingest
from tutor.index import Index, support

IN = [  # (question, expected file + location fragment)
    ("what is overfitting", "Machine_Learning_Basics.pdf, p. 2"), ("why do we use a validation set", "p. 2"),
    ("what is cross-validation", "p. 2"), ("how does gradient descent work", "p. 3"), ("what is the learning rate", "p. 3"),
    ("what is linear regression", "p. 3"), ("how is precision calculated", "p. 4"), ("what is recall", "p. 4"),
    ("what is the F1 score", "p. 4"), ("what is a confusion matrix", "p. 4"), ("how does a decision tree decide", "p. 5"),
    ("what is a random forest", "p. 5"), ("what is backpropagation", "p. 6"), ("what is an activation function", "p. 6"),
    ("what is supervised learning", "p. 1"), ("difference between classification and regression", "p. 1"),
    ("what is photosynthesis", "Photosynthesis_Slides.pptx, slide 1"), ("where does photosynthesis take place", "slide 1"),
    ("what happens in the light-dependent reactions", "slide 2"), ("what is the Calvin cycle", "slide 3"),
    ("what does RuBisCO do", "slide 3"), ("what affects the rate of photosynthesis", "slide 4"), ("what is a limiting factor", "slide 4"),
    ("what is the law of demand", "Basic_Economics_Notes.docx, section 1"), ("what shifts the supply curve", "section 1"),
    ("what is price elasticity of demand", "section 2"), ("what is inelastic demand", "section 2"), ("what is inflation", "section 3"),
    ("what causes demand-pull inflation", "section 3"), ("what is spaced repetition", "Study_Tips.txt"), ("what is active recall", "Study_Tips.txt"),
]
OUT = ["who is the president of France", "how do I bake bread", "what is the capital of Nigeria", "who won the world cup in 2010",
       "how do vaccines work", "what is the boiling point of mercury", "explain the plot of Hamlet", "how to change a car tyre",
       "what is the population of Lagos", "write a python function to sort a list", "what is blockchain", "how many moons does Jupiter have"]

ix = Index()
for f in sorted((ROOT / "samples").iterdir()):
    pages, _ = ingest.load(f.name, f.read_bytes())
    ix.add(ingest.chunk_pages(pages, len(ix.chunks)))
hit1 = hit3 = mrr = 0.0
misses = []
for q, where in IN:
    hits = ix.search(q, 5)
    rank = next((i for i, h in enumerate(hits, 1) if where in h.chunk.cite), None)
    hit1 += rank == 1; hit3 += bool(rank and rank <= 3); mrr += 1 / rank if rank else 0
    if not rank or rank > 3:
        misses.append((q, [h.chunk.cite for h in hits[:3]]))
n = len(IN)
print(f"in-scope questions: {n}   hit@1 {hit1 / n:.0%}   hit@3 {hit3 / n:.0%}   MRR {mrr / n:.2f}")
ok_in = sum(support(q, ix.search(q, 3))[0] in ("medium", "high") for q, _ in IN)
ok_out = sum(support(q, ix.search(q, 3))[0] in ("none", "low") for q in OUT)
print(f"answered when it should: {ok_in}/{n}   refused when it should: {ok_out}/{len(OUT)}")
for m in misses:
    print("  miss:", m)
