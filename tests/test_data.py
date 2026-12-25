import hashlib
import json
from pathlib import Path

import httpx
import pytest

from finqa_rag.data import download
from finqa_rag.data.finqa import clean_cell, clean_text, load_pages, load_questions, page_id_of
from finqa_rag.data.units import stated_units

RECORD = {
    "id": "ETR/2016/page_23.pdf-2",
    "pre_text": ["management 2019s discussion .", "."],
    "post_text": ["( $ 66 million net-of-tax )"],
    "table": [["", "2016"], ["other", "$ 2014"]],
    "table_ori": [["", "<i>2016</i>"], ["Other<sup>1</sup>", "$—"], ["", ""]],
    "qa": {
        "question": "what is  the company 2019s change?\\\\n",
        "answer": "94",
        "exe_ans": 94,
        "program": "subtract(5829, 5735)",
        "gold_inds": {"table_1": "..."},
    },
}


def write_splits(directory: Path) -> None:
    for split in ("train", "dev"):
        directory.joinpath(f"{split}.json").write_text("[]")
    second = RECORD | {"id": "ETR/2016/page_23.pdf-3"}
    directory.joinpath("test.json").write_text(json.dumps([RECORD, second]))


def test_questions_of_one_page_share_a_single_document(tmp_path: Path) -> None:
    write_splits(tmp_path)
    pages, questions = load_pages(tmp_path), load_questions(tmp_path, "test")
    assert [page.page_id for page in pages] == ["ETR/2016/page_23.pdf"]
    assert {question.page_id for question in questions} == {"ETR/2016/page_23.pdf"}
    assert (pages[0].ticker, pages[0].year, pages[0].number) == ("ETR", 2016, 23)


def test_page_uses_the_printed_table_and_not_the_normalised_one(tmp_path: Path) -> None:
    write_splits(tmp_path)
    page = load_pages(tmp_path)[0]
    # The normalised cell says "$ 2014" where the filing prints a nil dash.
    assert page.table == (("", "2016"), ("Other1", "$—"))
    assert page.before == ("management's discussion.",)


def test_question_keeps_both_references(tmp_path: Path) -> None:
    write_splits(tmp_path)
    question = load_questions(tmp_path, "test")[0]
    assert question.text == "what is the company's change?"
    assert (question.executed_answer, question.written_answer) == (94.0, "94")


@pytest.mark.parametrize(
    ("text", "units"),
    [
        ("net revenue was as follows (in millions):", {1e6}),
        ("| Year ended December 31,(in thousands) |", {1e3}),
        ("operating revenues millions of dollars 2009", {1e6}),
        ("how much in million dollars?", {1e6}),
        ("(in $millions) and a facility of $1.4 billion", {1e6, 1e9}),
        # An amount with its own word says nothing about the other figures.
        ("a net capital of $4.7 billion", {1.0, 1e9}),
        ("a new $1.5-billion facility", {1.0, 1e9}),
        ("total 40,264", {1.0}),
    ],
)
def test_stated_units(text: str, units: set[float]) -> None:
    assert stated_units(text) == units


def test_units_come_from_the_question_and_its_page(tmp_path: Path) -> None:
    write_splits(tmp_path)
    assert load_questions(tmp_path, "test")[0].units == {1.0, 1e6}
    record = json.loads(json.dumps(RECORD))
    record["qa"]["question"] = "what is the change in thousands?"
    tmp_path.joinpath("test.json").write_text(json.dumps([record]))
    assert load_questions(tmp_path, "test")[0].units == {1e3, 1e6}


def test_missing_data_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="finqa-rag download"):
        load_pages(tmp_path)


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("the company 2019s results", "the company's results"),
        ("the 201cplan 201d was approved", 'the "plan" was approved'),
        ("in 2014 , $ 5 ( net )", "in 2014, $5 (net)"),
    ],
)
def test_clean_text(raw: str, clean: str) -> None:
    assert clean_text(raw) == clean


def test_clean_cell_drops_markup() -> None:
    assert clean_cell(" <i>Total</i>  assets<sup>2</sup> ") == "Total assets2"


def test_page_id_of() -> None:
    assert page_id_of("ADI/2009/page_49.pdf-1") == "ADI/2009/page_49.pdf"


def client_returning(body: bytes) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body)))


def test_download_verifies_the_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(download.SPLIT_SHA256, "dev", hashlib.sha256(b"[]").hexdigest())
    path = download.download_split("dev", tmp_path, client_returning(b"[]"))
    assert path.read_bytes() == b"[]"


def test_download_rejects_a_changed_file(tmp_path: Path) -> None:
    with pytest.raises(download.ChecksumError):
        download.download_split("dev", tmp_path, client_returning(b"changed"))
    assert list(tmp_path.iterdir()) == []
