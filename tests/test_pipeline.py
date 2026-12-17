"""Unit tests that need no database, plus one integration test that runs only if a DB is reachable.

Run: pytest -q
"""
import os

import pytest

from rag.ask import route
from rag.chunking import split_text
from rag.embeddings import HashEmbedder


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about internships." for i in range(60))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 240 for c in chunks)          # size + a little slack for the overlap
    assert chunks[0][-20:].split()[-1] in chunks[1]    # the end of chunk 0 is repeated in chunk 1


def test_short_text_is_one_chunk():
    assert split_text("Short text.", size=200, overlap=40) == ["Short text."]


def test_embeddings_are_normalised():
    v = HashEmbedder(dim=64).embed(["internship agreement"])[0]
    assert len(v) == 64
    assert abs(sum(x * x for x in v) - 1.0) < 1e-6


@pytest.mark.parametrize("question,expected", [
    ("How many students per program?", "sql"),
    ("Average GPA by program", "sql"),
    ("How many credits do I need to move to the next year?", "rag"),  # the trap
    ("What is the deadline to sign the agreement?", "rag"),
])
def test_router(question, expected):
    assert route(question) == expected


@pytest.mark.skipif(not os.getenv("RUN_DB_TESTS"), reason="set RUN_DB_TESTS=1 with a database running")
def test_hybrid_search_finds_the_internship_duration():
    from rag.retrieve import hybrid_search
    hits = hybrid_search("How long must the end-of-studies internship last?", k=5)
    assert any("between 20 and 26 weeks" in h.content for h in hits)
