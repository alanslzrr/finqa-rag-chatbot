"""The chatbot as it was before this package, kept only as the baseline of the evaluation.

Its corpus had one document per question, so a page with three questions appeared three times.
Each document put the opening text before the table, was embedded whole with all-mpnet-base-v2
(which reads 384 tokens) and was cut to 1,500 characters before generation.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from finqa_rag.data.finqa import SPLITS, page_id_of, read_split
from finqa_rag.retrieval.embedder import Embedder
from finqa_rag.retrieval.index import embed_cached

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
RETRIEVED_DOCUMENTS = 2
CHARACTER_LIMIT = 1500

SYSTEM_PROMPT = """You are a financial analyst assistant.

INSTRUCTIONS:
- Answer the user's question using ONLY the retrieved financial context provided below.
- Cite your sources using the FinQA document IDs (e.g., "According to Document 1 (FinQA ID: \
xxx)...").
- If the user asks about a live stock price or current market data, use the \
get_live_stock_snapshot tool.
- If the retrieved context does not contain enough information to answer, say: "I do not have \
enough information in the provided documents to answer this question."
- Do not fabricate facts, numbers, calculations, or market prices.
- Reply in the same language the user used in their question.
- Use clear formatting: bullet points for lists, bold for key figures."""


@dataclass(frozen=True, slots=True)
class Document:
    question_id: str
    page_id: str
    text: str


def _join(values: Sequence[Any]) -> str:
    return " ".join(str(value).strip() for value in values if value and str(value).strip())


def _serialize_table(table: Sequence[Sequence[Any]]) -> str:
    rows = [[str(cell).strip() for cell in row if str(cell).strip()] for row in table]
    rows = [row for row in rows if row]
    if not rows:
        return "No financial table available."
    header, *body = rows
    if not body:
        return " | ".join(header)
    lines = []
    for row in body:
        names = [header[n] if n < len(header) else f"column_{n + 1}" for n in range(len(row))]
        lines.append("; ".join(f"{name}: {cell}" for name, cell in zip(names, row, strict=True)))
    return "\n".join(lines)


def document_text(record: dict[str, Any]) -> str:
    return (
        "Financial report context:\n"
        f"{_join(record['pre_text']) or 'No opening context available.'}\n\n"
        "Financial table:\n"
        f"{_serialize_table(record['table'])}\n\n"
        "Additional report context:\n"
        f"{_join(record['post_text']) or 'No extra context available.'}"
    )


def load_documents(raw_dir: Path) -> list[Document]:
    return [
        Document(record["id"], page_id_of(record["id"]), document_text(record))
        for split in SPLITS
        for record in read_split(raw_dir, split)
    ]


def format_prompt(question: str, documents: Sequence[Document]) -> str:
    sections = [f"Question: {question}", "---", "Retrieved financial context:"]
    for number, document in enumerate(documents, start=1):
        text = document.text[:CHARACTER_LIMIT]
        if len(document.text) > CHARACTER_LIMIT:
            text += "\n[... document truncated]"
        sections.append(f"### Document {number} (FinQA ID: {document.question_id})\n{text}")
    sections.append("---")
    return "\n\n".join(sections)


class OriginalRetriever:
    """Nearest documents by embedding distance, duplicates included."""

    def __init__(self, documents: Sequence[Document], embedder: Embedder, cache_dir: Path) -> None:
        self.documents = list(documents)
        self._embedder = embedder
        # Identical texts have identical vectors: embed each one once.
        texts = list(dict.fromkeys(document.text for document in documents))
        row = {text: n for n, text in enumerate(texts)}
        vectors = embed_cached(texts, embedder, cache_dir)
        self._vectors = vectors[[row[document.text] for document in documents]]

    def search_many(self, questions: Sequence[str], k: int) -> list[list[Document]]:
        scores = self._embedder.encode_queries(questions) @ self._vectors.T
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return [[self.documents[n] for n in row] for row in order]
