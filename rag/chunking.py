"""Step 2: split documents into chunks small enough to embed and to fit in a prompt.

Strategy (recursive splitting, the same idea as LangChain's RecursiveCharacterTextSplitter):
1. Try to split on paragraphs, then on lines, then on sentences, then on words.
2. Pack the pieces into chunks of about CHUNK_SIZE characters.
3. Repeat the end of the previous chunk (CHUNK_OVERLAP) at the start of the next one,
   so a sentence cut at a boundary is still complete in one of the two chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .loaders import Document


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int
    metadata: dict


SEPARATORS = ["\n\n", "\n", r"(?<=[.!?]) ", " "]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size or not seps:
        return [text]
    sep, rest = seps[0], seps[1:]
    parts = re.split(sep, text) if sep.startswith("(?") else text.split(sep)
    pieces = []
    for p in parts:
        pieces.extend(_split(p, size, rest) if len(p) > size else [p])
    return [p for p in pieces if p.strip()]


def split_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    pieces = _split(text, size, SEPARATORS)
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # start the overlap on a word boundary
            current = tail[tail.find(" ") + 1:] if " " in tail else tail
        current = f"{current} {piece}" if current else piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_documents(docs: list[Document]) -> list[Chunk]:
    chunks = []
    for doc in docs:
        # Contextual header: prepend where the text comes from. This small trick
        # helps both retrieval and the LLM ("this paragraph is from the internship guide").
        header = f"[{doc.source}"
        if "section" in doc.metadata:
            header += f" > {doc.metadata['section']}"
        if "page" in doc.metadata:
            header += f" > page {doc.metadata['page']}"
        header += "]"
        for i, piece in enumerate(split_text(doc.text)):
            chunks.append(Chunk(f"{header}\n{piece}", doc.source, i, dict(doc.metadata)))
    return chunks
