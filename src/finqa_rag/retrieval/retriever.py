"""Page retrieval: search units, rank their parent pages."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from finqa_rag.chunking import Unit
from finqa_rag.data.finqa import Page
from finqa_rag.retrieval.bm25 import BM25Index
from finqa_rag.retrieval.embedder import Embedder
from finqa_rag.retrieval.fusion import reciprocal_rank_fusion, standard_score_fusion


class Mode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class Fusion(StrEnum):
    STANDARD_SCORE = "standard-score"
    RECIPROCAL_RANK = "reciprocal-rank"


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Defaults were chosen on the dev split (``results/retrieval_dev.json``)."""

    mode: Mode = Mode.HYBRID
    fusion: Fusion = Fusion.STANDARD_SCORE
    dense_weight: float = 0.5
    k1: float = 1.2
    b: float = 0.75


@dataclass(frozen=True, slots=True)
class Scope:
    """Restrict the search to a company or to one of its annual reports."""

    ticker: str | None = None
    year: int | None = None

    def allows(self, page: Page) -> bool:
        return (self.ticker is None or page.ticker == self.ticker) and (
            self.year is None or page.year == self.year
        )


@dataclass(frozen=True, slots=True)
class Hit:
    page: Page
    score: float
    #: Unit that matched best, shown as the reason why the page was retrieved.
    unit: Unit


class PageRetriever:
    def __init__(
        self,
        pages: Sequence[Page],
        units: Sequence[Unit],
        vectors: NDArray[np.float32] | None = None,
        embedder: Embedder | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        if self.config.mode is not Mode.BM25 and (vectors is None or embedder is None):
            raise ValueError(f"mode {self.config.mode} needs vectors and an embedder")
        self.pages = list(pages)
        self._units = list(units)
        self._vectors = vectors
        self._embedder = embedder

        position = {page.page_id: n for n, page in enumerate(self.pages)}
        parents = np.array([position[unit.page_id] for unit in self._units], dtype=np.int64)
        # Units grouped by page, so that a page's best unit is one ``reduceat`` call.
        self._order = np.argsort(parents, kind="stable")
        grouped = parents[self._order]
        self._starts = np.flatnonzero(np.r_[True, np.diff(grouped) > 0])
        self._parents = parents
        self._indexed_pages = grouped[self._starts]
        self._bm25 = (
            BM25Index([unit.text for unit in self._units], k1=self.config.k1, b=self.config.b)
            if self.config.mode is not Mode.DENSE
            else None
        )

    def _to_pages(self, unit_scores: NDArray[np.float32]) -> NDArray[np.float32]:
        """A page scores as its best unit; a page without units ranks last."""
        result = np.full(len(self.pages), unit_scores.min(), dtype=np.float32)
        result[self._indexed_pages] = np.maximum.reduceat(unit_scores[self._order], self._starts)
        return result

    def _score(
        self, query: str, vector: NDArray[np.float32] | None
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Scores of all pages and the unit scores used to pick the passage shown."""
        lexical = self._bm25.scores(query) if self._bm25 is not None else None
        dense = self._vectors @ vector if self._vectors is not None and vector is not None else None
        if self.config.mode is Mode.BM25 and lexical is not None:
            return self._to_pages(lexical), lexical
        if self.config.mode is Mode.DENSE and dense is not None:
            return self._to_pages(dense), dense
        if lexical is None or dense is None:
            raise RuntimeError("hybrid search needs both score lists")
        weights = [1.0, self.config.dense_weight]
        lists = [self._to_pages(lexical), self._to_pages(dense)]
        if self.config.fusion is Fusion.RECIPROCAL_RANK:
            pages = reciprocal_rank_fusion(lists, weights)
        else:
            pages = standard_score_fusion(lists, weights)
        return pages, standard_score_fusion([lexical, dense], weights)

    def _embed(self, queries: Sequence[str]) -> list[NDArray[np.float32] | None]:
        if self.config.mode is Mode.BM25 or self._embedder is None:
            return [None] * len(queries)
        return list(self._embedder.encode_queries(queries))

    def _allowed(self, scope: Scope | None) -> NDArray[np.bool_]:
        if scope is None:
            return np.ones(len(self.pages), dtype=np.bool_)
        return np.array([scope.allows(page) for page in self.pages], dtype=np.bool_)

    def search_many(
        self, queries: Sequence[str], k: int, scopes: Sequence[Scope | None] | None = None
    ) -> list[list[Hit]]:
        scopes = scopes if scopes is not None else [None] * len(queries)
        results = []
        for query, vector, scope in zip(queries, self._embed(queries), scopes, strict=True):
            page_scores, unit_scores = self._score(query, vector)
            allowed = self._allowed(scope)
            ranked = np.argsort(-np.where(allowed, page_scores, -np.inf), kind="stable")
            hits = []
            for page_number in ranked[: min(k, int(allowed.sum()))]:
                members = np.flatnonzero(self._parents == page_number)
                if members.size == 0:
                    continue
                best = members[int(np.argmax(unit_scores[members]))]
                hits.append(
                    Hit(self.pages[page_number], float(page_scores[page_number]), self._units[best])
                )
            results.append(hits)
        return results

    def search(self, query: str, k: int, scope: Scope | None = None) -> list[Hit]:
        """The ``k`` best pages for a question, best first."""
        return self.search_many([query], k, [scope])[0]
