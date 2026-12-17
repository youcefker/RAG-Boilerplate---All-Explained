"""Step 4: find the chunks most likely to contain the answer.

Three strategies, so you can compare them with eval/evaluate.py:
- vector_search : semantic similarity with pgvector (finds paraphrases)
- keyword_search: PostgreSQL full-text search (finds exact names, IDs, rare terms)
- hybrid_search : both, merged with Reciprocal Rank Fusion (RRF), all in one SQL query

Plus an optional reranking step with a cross-encoder.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .db import connect
from .embeddings import get_embedder


@dataclass
class Hit:
    id: int
    source: str
    content: str
    metadata: dict
    score: float


def _embed_query(question: str) -> np.ndarray:
    return np.array(get_embedder().embed([question])[0])


def _to_hits(rows) -> list[Hit]:
    return [Hit(*row) for row in rows]


def vector_search(question: str, k: int = 5, filters: dict | None = None) -> list[Hit]:
    """`<=>` is pgvector's cosine DISTANCE operator, so 1 - distance = cosine similarity.

    ORDER BY embedding <=> query LIMIT k is the pattern the HNSW index accelerates.
    The metadata filter (JSONB containment @>) is applied in the same query.
    """
    q = _embed_query(question)
    with connect() as conn:
        conn.execute("SET hnsw.ef_search = 40")  # search-time width: higher = better recall, slower
        rows = conn.execute(
            """SELECT id, source, content, metadata, 1 - (embedding <=> %(q)s) AS score
               FROM chunks
               WHERE metadata @> %(f)s::jsonb
               ORDER BY embedding <=> %(q)s
               LIMIT %(k)s""",
            {"q": q, "f": json.dumps(filters or {}), "k": k},
        ).fetchall()
    return _to_hits(rows)


def keyword_search(question: str, k: int = 5, filters: dict | None = None) -> list[Hit]:
    """websearch_to_tsquery parses the question like a search engine. We join the words
    with OR so a chunk matching only some of them can still be found, ranked by ts_rank_cd."""
    or_query = " or ".join(question.replace('"', " ").split())
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, source, content, metadata, ts_rank_cd(tsv, query) AS score
               FROM chunks, websearch_to_tsquery('english', %(q)s) AS query
               WHERE tsv @@ query AND metadata @> %(f)s::jsonb
               ORDER BY score DESC
               LIMIT %(k)s""",
            {"q": or_query, "f": json.dumps(filters or {}), "k": k},
        ).fetchall()
    return _to_hits(rows)


HYBRID_SQL = """
WITH semantic AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %(emb)s) AS rank
    FROM chunks
    WHERE metadata @> %(f)s::jsonb
    ORDER BY embedding <=> %(emb)s
    LIMIT %(pool)s
),
keyword AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, query) DESC) AS rank
    FROM chunks, websearch_to_tsquery('english', %(q)s) AS query
    WHERE tsv @@ query AND metadata @> %(f)s::jsonb
    ORDER BY ts_rank_cd(tsv, query) DESC
    LIMIT %(pool)s
)
SELECT c.id, c.source, c.content, c.metadata,
       COALESCE(1.0 / (%(rrf_k)s + s.rank), 0) + COALESCE(1.0 / (%(rrf_k)s + kw.rank), 0) AS score
FROM semantic s
FULL OUTER JOIN keyword kw ON s.id = kw.id
JOIN chunks c ON c.id = COALESCE(s.id, kw.id)
ORDER BY score DESC
LIMIT %(k)s
"""


def hybrid_search(question: str, k: int = 5, filters: dict | None = None,
                  pool: int = 20, rrf_k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (rrf_k + rank).

    RRF only uses ranks, so we never have to compare a cosine similarity with a
    ts_rank score (they live on different scales). rrf_k = 60 is the usual default.
    """
    or_query = " or ".join(question.replace('"', " ").split())
    with connect() as conn:
        conn.execute("SET hnsw.ef_search = 40")
        rows = conn.execute(
            HYBRID_SQL,
            {"emb": _embed_query(question), "q": or_query, "f": json.dumps(filters or {}),
             "pool": pool, "rrf_k": rrf_k, "k": k},
        ).fetchall()
    return _to_hits(rows)


_reranker = None


def rerank(question: str, hits: list[Hit], top_n: int = 3) -> list[Hit]:
    """A cross-encoder reads (question, chunk) TOGETHER, so it judges relevance much better
    than comparing two separate vectors. It is too slow for the whole base, so we use it only
    on the top candidates: retrieve broadly (k=20), rerank, keep the best 3 to 5."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    scores = _reranker.predict([(question, h.content) for h in hits])
    for h, s in zip(hits, scores):
        h.score = float(s)
    return sorted(hits, key=lambda h: h.score, reverse=True)[:top_n]


STRATEGIES = {"vector": vector_search, "keyword": keyword_search, "hybrid": hybrid_search}
