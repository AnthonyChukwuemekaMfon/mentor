import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from tutor import ingest
from tutor.index import Index


@pytest.fixture(scope="session")
def idx():
    ix = Index()
    for f in sorted((ROOT / "samples").iterdir()):
        pages, _ = ingest.load(f.name, f.read_bytes())
        ix.add(ingest.chunk_pages(pages, len(ix.chunks)))
    return ix


class FakeLLM:
    def __init__(self, text="", boom=False):
        self.text, self.boom, self.calls = text, boom, []

    def stream(self, messages, temperature=None, max_tokens=None, grounding=False):
        self.calls.append(messages)
        if self.boom:
            raise OSError("down")
        for i in range(0, len(self.text), 12):
            yield self.text[i:i + 12]
