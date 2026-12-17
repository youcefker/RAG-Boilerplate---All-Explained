"""Step 6: the full question-answering flow, with a small router.

Not every question is a RAG question:
- "What is the deadline to sign an internship agreement?"  -> text search (RAG)
- "How many students are in the Data & AI program?"       -> a COUNT in SQL

Embeddings are bad at counting and averaging, so the router sends aggregate questions
to the structured `students` table. Here the router is a simple keyword rule, to keep the
code readable. In production an LLM with tool calling would choose the tool (exercise 4).

Usage:
  python -m rag.ask "What is the minimum internship duration?"
  python -m rag.ask "How many students per program?"
  python -m rag.ask "What happens if I fail an exam?" --strategy vector --show-chunks
  python -m rag.ask "Scholarship criteria" --filter doc_type=pdf
"""
from __future__ import annotations

import argparse
import re

from .db import connect
from .generate import generate_answer
from .retrieve import STRATEGIES, rerank

AGGREGATE_WORDS = re.compile(r"\b(how many|number of|count|average|mean|per program|per year|by program)\b", re.I)
# The question must ALSO be about the students table. Without this, "How many credits do I need?"
# would be sent to SQL by mistake: a nice example of why keyword routers are fragile.
TABLE_WORDS = re.compile(r"\b(students?|gpa|scholarship holders|interns)\b", re.I)

# Whitelisted, parameter-free SQL templates. Never let free text become SQL directly.
SQL_TEMPLATES = {
    "count_by_program": ("Students per program",
                         "SELECT program, count(*) FROM students GROUP BY program ORDER BY program"),
    "count_by_year": ("Students per year",
                      "SELECT year, count(*) FROM students GROUP BY year ORDER BY year"),
    "avg_gpa_by_program": ("Average GPA per program",
                           "SELECT program, round(avg(gpa), 2) FROM students GROUP BY program ORDER BY program"),
    "internship_status": ("Students per internship status",
                          "SELECT internship_status, count(*) FROM students GROUP BY internship_status"),
    "scholarship": ("Scholarship holders", "SELECT count(*) FILTER (WHERE scholarship), count(*) FROM students"),
}


def route(question: str) -> str:
    return "sql" if AGGREGATE_WORDS.search(question) and TABLE_WORDS.search(question) else "rag"


def pick_template(question: str) -> str:
    q = question.lower()
    if "gpa" in q or "average" in q or "grade" in q:
        return "avg_gpa_by_program"
    if "intern" in q:
        return "internship_status"
    if "scholar" in q:
        return "scholarship"
    if "year" in q:
        return "count_by_year"
    return "count_by_program"


def answer_with_sql(question: str) -> str:
    title, sql = SQL_TEMPLATES[pick_template(question)]
    with connect() as conn:
        conn.execute("SET default_transaction_read_only = on")  # extra safety: read-only session
        rows = conn.execute(sql).fetchall()
    lines = [f"{title} (from the students table):"]
    lines += ["  " + " | ".join(str(x) for x in row) for row in rows]
    return "\n".join(lines) + f"\n  SQL: {sql}"


def answer(question: str, strategy: str = "hybrid", k: int = 5, filters: dict | None = None,
           use_rerank: bool = False, show_chunks: bool = False) -> str:
    if route(question) == "sql":
        return "[route: SQL]\n" + answer_with_sql(question)

    hits = STRATEGIES[strategy](question, k=20 if use_rerank else k, filters=filters)
    if use_rerank and hits:
        hits = rerank(question, hits, top_n=k)

    out = [f"[route: RAG, strategy: {strategy}{' + rerank' if use_rerank else ''}]"]
    if show_chunks:
        for i, h in enumerate(hits, start=1):
            preview = h.content.replace("\n", " ")[:110]
            out.append(f"  [{i}] score={h.score:.3f} {h.source}: {preview}...")
    out.append(generate_answer(question, hits))
    out.append("Sources: " + ", ".join(f"[{i}] {h.source}" for i, h in enumerate(hits, start=1)))
    return "\n".join(out)


def _parse_filters(items: list[str]) -> dict:
    return dict(item.split("=", 1) for item in items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Ask a question to the RAG system.")
    p.add_argument("question")
    p.add_argument("--strategy", choices=list(STRATEGIES), default="hybrid")
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--filter", nargs="*", default=[], help="metadata filters, e.g. doc_type=pdf")
    p.add_argument("--rerank", action="store_true", help="rerank with a cross-encoder (downloads a model)")
    p.add_argument("--show-chunks", action="store_true")
    a = p.parse_args()
    print(answer(a.question, a.strategy, a.k, _parse_filters(a.filter), a.rerank, a.show_chunks))
