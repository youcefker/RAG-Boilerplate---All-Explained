"""Steps 1 to 3 of the pipeline: load -> chunk -> embed -> store.

Usage:  python -m rag.ingest data/

Incremental by design: each chunk is identified by a hash of its content. Re-running
the script skips unchanged chunks and removes chunks that no longer exist in a file,
so you only pay for embedding what actually changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .chunking import chunk_documents
from .db import connect, init_db
from .embeddings import get_embedder
from .loaders import load_folder


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_students_table(conn, folder: Path) -> None:
    """Copy the structured CSV into the `students` table for SQL questions."""
    path = folder / "students.csv"
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with conn.cursor() as cur:
        for r in rows:
            cur.execute(
                """INSERT INTO students VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (student_id) DO UPDATE SET
                     name=EXCLUDED.name, program=EXCLUDED.program, year=EXCLUDED.year, gpa=EXCLUDED.gpa,
                     internship_status=EXCLUDED.internship_status, scholarship=EXCLUDED.scholarship,
                     advisor=EXCLUDED.advisor""",
                (r["student_id"], r["name"], r["program"], int(r["year"]), float(r["gpa"]),
                 r["internship_status"], r["scholarship"].lower() == "yes", r["advisor"]),
            )
    print(f"students table: {len(rows)} rows upserted")


def ingest(folder: str) -> None:
    folder = Path(folder)
    init_db()
    t0 = time.time()

    print("1. Loading files")
    docs = load_folder(folder)

    print("2. Chunking")
    chunks = chunk_documents(docs)
    print(f"  {len(chunks)} chunks")

    with connect() as conn:
        existing = {h for (h,) in conn.execute("SELECT content_hash FROM chunks")}
        new = [c for c in chunks if _hash(c.text) not in existing]
        print(f"3. Embedding {len(new)} new chunk(s) ({len(chunks) - len(new)} unchanged, skipped)")

        if new:
            vectors = get_embedder().embed([c.text for c in new])
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (source, chunk_index, content, metadata, content_hash, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (content_hash) DO NOTHING""",
                    [(c.source, c.chunk_index, c.text, json.dumps(c.metadata), _hash(c.text), np.array(v))
                     for c, v in zip(new, vectors)],
                )

        # Remove chunks that disappeared from the source files (edited or deleted content).
        current = [_hash(c.text) for c in chunks]
        deleted = conn.execute(
            "DELETE FROM chunks WHERE NOT (content_hash = ANY(%s))", (current,)
        ).rowcount
        if deleted:
            print(f"  removed {deleted} stale chunk(s)")

        load_students_table(conn, folder)
        total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    print(f"Done: {total} chunks in the database ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a folder of documents into pgvector.")
    parser.add_argument("folder", nargs="?", default="data")
    ingest(parser.parse_args().folder)
