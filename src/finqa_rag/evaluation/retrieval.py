"""Page-level retrieval evaluation.

The dev split is used to compare designs; the test split is scored with the chosen design and a
few reference rows. The corpus is always every page of the three splits (2,789 pages).
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from finqa_rag.chunking import ChunkingConfig, Unit
from finqa_rag.data.finqa import Page, Question, load_pages, load_questions
from finqa_rag.evaluation.metrics import (
    RECALL_CUTOFFS,
    bootstrap,
    hits_at,
    rank_of,
    reciprocal_ranks,
)
from finqa_rag.evaluation.original import EMBEDDING_MODEL as ORIGINAL_MODEL
from finqa_rag.evaluation.original import OriginalRetriever, load_documents
from finqa_rag.retrieval.embedder import Embedder, SentenceTransformerEmbedder
from finqa_rag.retrieval.index import chunk_pages, embed_cached
from finqa_rag.retrieval.retriever import Fusion, Mode, PageRetriever, RetrievalConfig, Scope

logger = logging.getLogger(__name__)

SELECTED_MODEL = "BAAI/bge-small-en-v1.5"
#: Ranks beyond this one count as misses in recall and as zero in MRR.
DEPTH = 100
DEFAULT_CHUNKING = ChunkingConfig()


@dataclass(frozen=True, slots=True)
class Variant:
    """One row of the evaluation."""

    key: str
    description: str
    retrieval: RetrievalConfig
    chunking: ChunkingConfig = DEFAULT_CHUNKING
    embedding_model: str = SELECTED_MODEL
    company_given: bool = False


SELECTED = Variant("hybrid", "BM25 + bge-small, units", RetrievalConfig())

TEST_VARIANTS = (
    Variant(
        "dense-mpnet",
        "all-mpnet-base-v2, units",
        RetrievalConfig(mode=Mode.DENSE),
        embedding_model=ORIGINAL_MODEL,
    ),
    Variant("dense-bge-small", "bge-small-en-v1.5, units", RetrievalConfig(mode=Mode.DENSE)),
    Variant("bm25", "BM25, units", RetrievalConfig(mode=Mode.BM25)),
    SELECTED,
    replace(
        SELECTED,
        key="hybrid-company",
        description="BM25 + bge-small, units, company given",
        company_given=True,
    ),
)


def dev_variants() -> list[Variant]:
    """The grid behind the defaults: unit size, filing header, dense model and fusion."""
    bm25 = RetrievalConfig(mode=Mode.BM25)
    grid = [
        Variant(f"bm25-{words}w", f"BM25, units of {words} words", bm25, ChunkingConfig(words))
        for words in (80, 120, 200, 300)
    ]
    grid.append(
        Variant(
            "bm25-200w-no-header",
            "BM25, units of 200 words without filing header",
            bm25,
            ChunkingConfig(200, filing_header=False),
        )
    )
    models = (ORIGINAL_MODEL, "BAAI/bge-base-en-v1.5", SELECTED_MODEL)
    for model in models:
        name = model.split("/")[-1]
        grid.append(
            Variant(
                f"dense-{name}",
                f"{name}, units of 200 words",
                RetrievalConfig(mode=Mode.DENSE),
                embedding_model=model,
            )
        )
        for fusion in Fusion:
            for weight in (0.25, 0.5, 1.0):
                grid.append(
                    Variant(
                        f"hybrid-{name}-{fusion}-{weight:g}",
                        f"BM25 + {name}, {fusion} fusion, dense weight {weight:g}",
                        RetrievalConfig(fusion=fusion, dense_weight=weight),
                        embedding_model=model,
                    )
                )
    return grid


class RetrievalLab:
    """Shares embeddings and models between the variants of one run."""

    def __init__(self, raw_dir: Path, cache_dir: Path) -> None:
        self.raw_dir = raw_dir
        self._cache_dir = cache_dir
        self.pages: list[Page] = load_pages(raw_dir)
        self._embedders: dict[str, Embedder] = {}
        self._units: dict[ChunkingConfig, list[Unit]] = {}

    def embedder(self, model: str) -> Embedder:
        if model not in self._embedders:
            self._embedders[model] = SentenceTransformerEmbedder(model)
        return self._embedders[model]

    def retriever(self, variant: Variant) -> PageRetriever:
        units = self._units.setdefault(variant.chunking, chunk_pages(self.pages, variant.chunking))
        if variant.retrieval.mode is Mode.BM25:
            return PageRetriever(self.pages, units, config=variant.retrieval)
        embedder = self.embedder(variant.embedding_model)
        vectors = embed_cached([unit.text for unit in units], embedder, self._cache_dir)
        return PageRetriever(self.pages, units, vectors, embedder, variant.retrieval)

    def original(self) -> OriginalRetriever:
        return OriginalRetriever(
            load_documents(self.raw_dir), self.embedder(ORIGINAL_MODEL), self._cache_dir
        )

    def rank(self, variant: Variant, questions: Sequence[Question]) -> list[list[str]]:
        scopes = [
            Scope(ticker=question.page_id.split("/")[0]) if variant.company_given else None
            for question in questions
        ]
        results = self.retriever(variant).search_many([q.text for q in questions], DEPTH, scopes)
        return [[hit.page.page_id for hit in hits] for hits in results]

    def rank_original(self, questions: Sequence[Question]) -> list[list[str]]:
        results = self.original().search_many([q.text for q in questions], DEPTH)
        return [[document.page_id for document in documents] for documents in results]


def search_latency(lab: RetrievalLab, questions: Sequence[Question]) -> dict[str, float]:
    """Milliseconds per question for the selected variant, one question at a time."""
    retriever = lab.retriever(SELECTED)
    retriever.search(questions[0].text, 3)
    timings = []
    for question in questions:
        started = time.perf_counter()
        retriever.search(question.text, 3)
        timings.append(1000 * (time.perf_counter() - started))
    return {
        "questions": len(timings),
        "median": round(float(np.median(timings)), 1),
        "p95": round(float(np.percentile(timings, 95)), 1),
    }


def summarise(questions: Sequence[Question], rankings: Sequence[Sequence[str]]) -> dict[str, Any]:
    ranks = [rank_of(items, q.page_id) for q, items in zip(questions, rankings, strict=True)]
    groups = [question.page_id for question in questions]
    summary: dict[str, Any] = {
        f"recall@{cutoff}": bootstrap(hits_at(ranks, cutoff), groups=groups).as_dict()
        for cutoff in RECALL_CUTOFFS
    }
    summary["mrr"] = bootstrap(reciprocal_ranks(ranks), groups=groups).as_dict()
    return summary


def evaluate(
    lab: RetrievalLab, split: str, variants: Sequence[Variant]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summary rows and per-question ranks."""
    questions = load_questions(lab.raw_dir, split)
    rows: list[dict[str, Any]] = []
    ranks: dict[str, list[int | None]] = {}

    def run(key: str, description: str, rank: Callable[[], list[list[str]]]) -> dict[str, Any]:
        started = time.perf_counter()
        rankings = rank()
        row = {"key": key, "description": description, **summarise(questions, rankings)}
        ranks[key] = [
            rank_of(items, q.page_id) for q, items in zip(questions, rankings, strict=True)
        ]
        logger.info(
            "%-45s R@1 %.3f R@3 %.3f R@10 %.3f MRR %.3f (%.0f s)",
            key,
            row["recall@1"]["mean"],
            row["recall@3"]["mean"],
            row["recall@10"]["mean"],
            row["mrr"]["mean"],
            time.perf_counter() - started,
        )
        rows.append(row)
        return row

    run(
        "original",
        "Original: all-mpnet-base-v2, one uncut document per question",
        lambda: lab.rank_original(questions),
    )
    for variant in variants:

        def rank(variant: Variant = variant) -> list[list[str]]:
            return lab.rank(variant, questions)

        row = run(variant.key, variant.description, rank)
        row["config"] = {
            **asdict(variant.retrieval),
            "chunking": asdict(variant.chunking),
            "embedding_model": (
                None if variant.retrieval.mode is Mode.BM25 else variant.embedding_model
            ),
            "company_given": variant.company_given,
        }
    details = [
        {"question_id": question.question_id, "ranks": {key: ranks[key][n] for key in ranks}}
        for n, question in enumerate(questions)
    ]
    return rows, details
