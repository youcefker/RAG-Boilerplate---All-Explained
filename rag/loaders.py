"""Step 1 of the pipeline: read files of several types into plain text + metadata.

Each loader returns a list of Document objects. A "document" is one logical unit:
a PDF page, a Markdown section, or one CSV row. Keeping that structure (instead of
one giant string per file) gives better chunks and precise citations later.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    text: str
    source: str                      # file name, used for citations
    metadata: dict = field(default_factory=dict)


def load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # a scanned PDF would give empty text here -> it would need OCR
            docs.append(Document(text, path.name, {"doc_type": "pdf", "page": i}))
    return docs


def load_markdown(path: Path) -> list[Document]:
    """Split on headings so every section keeps its title as context."""
    content = path.read_text(encoding="utf-8")
    sections = re.split(r"\n(?=#{1,3} )", content)
    docs = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        title = section.splitlines()[0].lstrip("# ").strip()
        docs.append(Document(section, path.name, {"doc_type": "markdown", "section": title}))
    return docs


def load_text(path: Path) -> list[Document]:
    return [Document(path.read_text(encoding="utf-8").strip(), path.name, {"doc_type": "text"})]


def load_csv(path: Path) -> list[Document]:
    """One row -> one small document written as 'column: value' lines.

    Tables are a classic RAG trap: if you cut a table in the middle, the values lose
    their column names. Serialising each row keeps every value next to its meaning.
    """
    docs = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = "\n".join(f"{k}: {v}" for k, v in row.items())
            meta = {"doc_type": "csv_row"}
            # Promote useful columns to metadata so we can filter on them in SQL.
            for key in ("student_id", "program", "year"):
                if key in row:
                    meta[key] = row[key]
            docs.append(Document(text, path.name, meta))
    return docs


LOADERS = {".pdf": load_pdf, ".md": load_markdown, ".txt": load_text, ".csv": load_csv}


def load_folder(folder: str | Path) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).iterdir()):
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            print(f"  skip {path.name} (no loader for {path.suffix})")
            continue
        loaded = loader(path)
        print(f"  {path.name}: {len(loaded)} document(s)")
        docs.extend(loaded)
    return docs
