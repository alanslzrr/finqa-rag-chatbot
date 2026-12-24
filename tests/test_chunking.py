from itertools import pairwise

import pytest

from conftest import make_page
from finqa_rag.chunking import ChunkingConfig, chunk_page, markdown_table, sentence_windows


def test_the_table_is_one_unit_with_every_row() -> None:
    rows = tuple((f"line {n}", str(n)) for n in range(200))
    units = chunk_page(make_page(table=rows), ChunkingConfig(max_words=20))
    tables = [unit for unit in units if unit.kind == "table"]
    assert len(tables) == 1
    assert all(f"line {n} | {n}" in tables[0].text for n in range(200))


def test_units_point_to_their_page_and_carry_the_filing() -> None:
    units = chunk_page(make_page())
    assert {unit.page_id for unit in units} == {"ETR/2016/page_23.pdf"}
    assert all(unit.text.startswith("ETR 2016 ") for unit in units)
    assert len({unit.unit_id for unit in units}) == len(units)


def test_table_unit_includes_the_sentence_that_introduces_it() -> None:
    assert "net revenue is shown below." in chunk_page(make_page())[0].text


def test_header_can_be_disabled() -> None:
    units = chunk_page(make_page(), ChunkingConfig(filing_header=False))
    assert not any(unit.text.startswith("ETR") for unit in units)


def test_page_without_table_has_only_text_units() -> None:
    assert {unit.kind for unit in chunk_page(make_page(table=()))} == {"text"}


def test_windows_cover_every_sentence_and_overlap() -> None:
    sentences = [f"s{n} a b c" for n in range(10)]
    windows = list(sentence_windows(sentences, max_words=12, overlap=1))
    assert {sentence for window in windows for sentence in window} == set(sentences)
    assert all(left[-1] == right[0] for left, right in pairwise(windows))
    assert all(sum(len(s.split()) for s in window) <= 12 for window in windows)


def test_long_sentence_is_kept_whole() -> None:
    long = " ".join(["word"] * 50)
    assert (long,) in list(sentence_windows(["short one", long, "end"], max_words=10, overlap=1))


@pytest.mark.parametrize("overlap", [1, 3, 10])
def test_windows_always_advance(overlap: int) -> None:
    assert len(list(sentence_windows(["a b"] * 8, max_words=4, overlap=overlap))) <= 8


def test_windows_of_nothing() -> None:
    assert list(sentence_windows([], max_words=5, overlap=1)) == []


def test_markdown_table_pads_short_rows_and_escapes_pipes() -> None:
    assert markdown_table([("a|b", "2016"), ("x",)]) == "| a\\|b | 2016 |\n| --- | --- |\n| x |  |"
