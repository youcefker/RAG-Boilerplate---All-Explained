"""Database schema and connection helpers.

Run `python -m rag.db --reset` to (re)create the tables.

Design choices worth explaining in an interview:
- One table holds the text, the metadata (JSONB) and the vector. Filters, joins and
  vector search happen in ONE SQL query, in ONE database you already know how to back up.
- `tsv` is a generated full-text column: PostgreSQL keeps it in sync automatically.
  It powers keyword search (good for names, IDs, exact terms) next to vector search.
- HNSW index for fast approximate nearest-neighbour search on the vectors.
- `content_hash` makes ingestion idempotent: re-running it does not duplicate chunks.
"""
from __future__ import annotations

import argparse

import psycopg
from pgvector.psycopg import register_vector

from . import config

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT NOT NULL,
    chunk_index   INT  NOT NULL,
    content       TEXT NOT NULL,
    metadata      JSONB NOT NULL DEFAULT '{{}}',
    content_hash  TEXT NOT NULL UNIQUE,
    embedding     VECTOR({config.EMBEDDING_DIM}) NOT NULL,
    tsv           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Approximate nearest neighbour index. vector_cosine_ops matches the <=> operator.
-- m = links per node, ef_construction = build-time search width (quality vs build speed).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

-- Full-text index for keyword search.
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

-- Index for metadata filters such as metadata @> '{{"doc_type": "pdf"}}'.
CREATE INDEX IF NOT EXISTS chunks_metadata_gin ON chunks USING gin (metadata jsonb_path_ops);

-- Structured data lives in a normal table: counts and averages are SQL questions, not RAG questions.
CREATE TABLE IF NOT EXISTS students (
    student_id         TEXT PRIMARY KEY,
    name               TEXT,
    program            TEXT,
    year               INT,
    gpa                NUMERIC(4, 2),
    internship_status  TEXT,
    scholarship        BOOLEAN,
    advisor            TEXT
);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)  # lets psycopg send/receive numpy arrays as VECTOR
    return conn


def init_db(reset: bool = False) -> None:
    with connect() as conn:
        if reset:
            conn.execute("DROP TABLE IF EXISTS chunks, students")
        conn.execute(SCHEMA)
    print("Schema ready." + (" (tables were reset)" if reset else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the RAG schema.")
    parser.add_argument("--reset", action="store_true", help="drop and recreate the tables")
    init_db(parser.parse_args().reset)
