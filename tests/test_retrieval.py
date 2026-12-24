from pathlib import Path

import numpy as np
import pytest

from conftest import HashEmbedder, make_page
from finqa_rag.chunking import ChunkingConfig, chunk_page
from finqa_rag.retrieval.bm25 import BM25Index, tokenize
from finqa_rag.retrieval.fusion import ranks, reciprocal_rank_fusion, standard_score_fusion
from finqa_rag.retrieval.index import IndexNotFoundError, build_index, embed_cached, load_index
from finqa_rag.retrieval.retriever import Fusion, Mode, PageRetriever, RetrievalConfig, Scope

PAGES = [
    make_page("ETR/2016/page_23.pdf", table=(("net revenue", "5,829"),)),
    make_page("ETR/2015/page_9.pdf", table=(("pension obligations", "77"),), before=(), after=()),
    make_page("JPM/2016/page_5.pdf", table=(("trading assets", "354,441"),), before=(), after=()),
]


def scores(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def test_tokenize_joins_thousands_and_drops_stopwords() -> None:
    assert tokenize("What is the $5,829.5 of R&D in 2015?") == ["5829.5", "r&d", "2015"]


def test_tokenize_drops_possessives() -> None:
    assert tokenize("Snap-on's results") == ["snap", "results"]


def test_tokenize_keeps_enumerations_apart() -> None:
    assert tokenize("2014,2015") == ["2014", "2015"]


def test_bm25_ranks_the_matching_text_and_survives_unknown_terms() -> None:
    index = BM25Index(["net revenue 5829", "trading assets", "pension plan"])
    assert int(np.argmax(index.scores("trading assets"))) == 1
    assert not index.scores("zzz").any()
    assert not index.scores("").any()


def test_ranks_break_ties_by_position() -> None:
    assert ranks(scores(1, 3, 1)).tolist() == [2, 1, 3]


def test_reciprocal_rank_fusion_values() -> None:
    fused = reciprocal_rank_fusion([scores(3, 2, 1), scores(1, 3, 2)], [1.0, 0.5], k=60)
    assert fused == pytest.approx([1 / 61 + 0.5 / 63, 1 / 62 + 0.5 / 61, 1 / 63 + 0.5 / 62])


def test_standard_score_fusion_keeps_margins() -> None:
    lexical, dense = scores(100, 1, 0), scores(0.1, 0.2, 0.3)
    assert int(np.argmax(standard_score_fusion([lexical, dense], [1.0, 0.5]))) == 0


def test_standard_score_fusion_ignores_a_constant_list() -> None:
    fused = standard_score_fusion([scores(1, 2, 3), scores(5, 5, 5)], [1.0, 1.0])
    assert np.argsort(-fused).tolist() == [2, 1, 0]


@pytest.mark.parametrize("fuse", [reciprocal_rank_fusion, standard_score_fusion])
def test_fusion_rejects_mismatched_input(fuse: object) -> None:
    with pytest.raises(ValueError, match="weight"):
        fuse([scores(1, 2)], [1.0, 2.0])  # type: ignore[operator]
    with pytest.raises(ValueError, match="length"):
        fuse([scores(1, 2), scores(1)], [1.0, 1.0])  # type: ignore[operator]


@pytest.mark.parametrize("mode", list(Mode))
@pytest.mark.parametrize("fusion", list(Fusion))
def test_every_mode_finds_the_page(mode: Mode, fusion: Fusion, embedder: HashEmbedder) -> None:
    units = [unit for page in PAGES for unit in chunk_page(page)]
    vectors = embedder.encode_documents([unit.text for unit in units])
    config = RetrievalConfig(mode=mode, fusion=fusion)
    retriever = PageRetriever(PAGES, units, vectors, embedder, config)
    hits = retriever.search("trading assets", k=2)
    assert hits[0].page.page_id == "JPM/2016/page_5.pdf"
    assert hits[0].unit.kind == "table"
    assert len(hits) == 2


def bm25_retriever() -> PageRetriever:
    units = [unit for page in PAGES for unit in chunk_page(page)]
    return PageRetriever(PAGES, units, config=RetrievalConfig(mode=Mode.BM25))


def test_scope_limits_company_and_year() -> None:
    retriever = bm25_retriever()
    found = retriever.search("trading assets", 5, Scope("ETR"))
    assert {hit.page.ticker for hit in found} == {"ETR"}
    only = retriever.search("trading assets", 5, Scope("ETR", 2015))
    assert [hit.page.page_id for hit in only] == ["ETR/2015/page_9.pdf"]
    assert retriever.search("trading assets", 5, Scope("XXX")) == []


def test_each_page_is_returned_once() -> None:
    page_ids = [hit.page.page_id for hit in bm25_retriever().search("net revenue etr 2016", 10)]
    assert sorted(page_ids) == sorted({page.page_id for page in PAGES})


def test_dense_mode_requires_vectors() -> None:
    with pytest.raises(ValueError, match="needs vectors"):
        PageRetriever(PAGES, [])


def test_index_round_trip(tmp_path: Path, embedder: HashEmbedder) -> None:
    built = build_index(PAGES, embedder, ChunkingConfig(), tmp_path)
    loaded = load_index(tmp_path, "hash")
    assert loaded.pages == built.pages
    assert loaded.units == built.units
    assert np.array_equal(loaded.vectors, built.vectors)


def test_index_errors_name_the_command(tmp_path: Path, embedder: HashEmbedder) -> None:
    with pytest.raises(IndexNotFoundError, match="finqa-rag index"):
        load_index(tmp_path, "hash")
    build_index(PAGES, embedder, ChunkingConfig(), tmp_path)
    with pytest.raises(IndexNotFoundError, match="built with hash"):
        load_index(tmp_path, "another-model")


def test_embedding_cache_is_reused(tmp_path: Path, embedder: HashEmbedder) -> None:
    first = embed_cached(["a", "b"], embedder, tmp_path)
    embedder.encode_documents = None  # type: ignore[assignment, method-assign]
    assert np.array_equal(first, embed_cached(["a", "b"], embedder, tmp_path))
