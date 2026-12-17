"""Optional web API around the RAG system.

Run:   uvicorn app:app --reload
Try:   http://127.0.0.1:8000/docs  (interactive Swagger page generated from the Pydantic models)
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag.ask import route, answer_with_sql
from rag.generate import generate_answer
from rag.retrieve import STRATEGIES

app = FastAPI(title="pgvector RAG practice")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["How long is the end-of-studies internship?"])
    strategy: str = Field("hybrid", pattern="^(vector|keyword|hybrid)$")
    k: int = Field(4, ge=1, le=20)
    filters: dict[str, str] = {}


class Source(BaseModel):
    number: int
    source: str
    score: float
    excerpt: str


class AskResponse(BaseModel):
    route: str
    answer: str
    sources: list[Source] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if route(req.question) == "sql":
        return AskResponse(route="sql", answer=answer_with_sql(req.question))
    hits = STRATEGIES[req.strategy](req.question, k=req.k, filters=req.filters)
    sources = [Source(number=i, source=h.source, score=round(h.score, 4), excerpt=h.content[:200])
               for i, h in enumerate(hits, start=1)]
    return AskResponse(route="rag", answer=generate_answer(req.question, hits), sources=sources)
