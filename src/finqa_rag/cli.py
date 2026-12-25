"""Command line entry point: one command per step."""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from finqa_rag.config import Settings, get_settings

logger = logging.getLogger("finqa_rag")

RESULTS_DIR = Path("results")


def _download(settings: Settings, _: argparse.Namespace) -> int:
    import httpx

    from finqa_rag.data.download import ChecksumError, download_finqa

    try:
        paths = download_finqa(settings.raw_dir)
    except (httpx.HTTPError, ChecksumError) as error:
        # Some messages of httpx are empty and others have a second line with a link.
        reason = str(error).partition("\n")[0] or type(error).__name__
        print(f"error: FinQA was not downloaded: {reason}", file=sys.stderr)
        return 1
    for path in paths:
        print(path)
    return 0


def _index(settings: Settings, _: argparse.Namespace) -> int:
    from finqa_rag.chunking import ChunkingConfig
    from finqa_rag.data.finqa import load_pages
    from finqa_rag.retrieval.embedder import SentenceTransformerEmbedder
    from finqa_rag.retrieval.index import build_index

    pages = load_pages(settings.raw_dir)
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    index = build_index(pages, embedder, ChunkingConfig(), settings.index_dir)
    print(f"{len(index.pages)} pages, {len(index.units)} units -> {settings.index_dir}")
    return 0


def _ask(settings: Settings, args: argparse.Namespace) -> int:
    return asyncio.run(_ask_once(settings, args))


async def _ask_once(settings: Settings, args: argparse.Namespace) -> int:
    from finqa_rag.generation.assistant import Completed, TextDelta, ToolUsed
    from finqa_rag.generation.ollama import ModelError
    from finqa_rag.retrieval.retriever import Scope
    from finqa_rag.service import build_assistant, build_client, build_retriever

    scope = Scope(args.company.upper() if args.company else None, args.year)
    hits = build_retriever(settings).search(args.question, settings.retrieved_pages, scope)
    async with build_client(settings) as client:
        assistant = build_assistant(settings, client)
        try:
            async for event in assistant.stream(args.question, [hit.page for hit in hits]):
                match event:
                    case TextDelta(text=text):
                        print(text, end="", flush=True)
                    case ToolUsed(call=call, result=result):
                        print(f"[{call.name}] {result.content}", file=sys.stderr)
                    case Completed():
                        print("\n")
        except ModelError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    for number, hit in enumerate(hits, start=1):
        print(f"[{number}] {hit.page.title}")
    return 0


def _ui(_: Settings, args: argparse.Namespace) -> int:
    app = Path(__file__).parent / "ui" / "app.py"
    # Chainlit reads its configuration, welcome page and public files from this directory.
    environment = {**os.environ, "CHAINLIT_APP_ROOT": str(app.parent)}
    command = [sys.executable, "-m", "chainlit", "run", str(app), "--port", str(args.port)]
    if args.headless:
        command.append("--headless")
    return subprocess.call(command, env=environment)  # noqa: S603


def _evaluate_corpus(settings: Settings, args: argparse.Namespace) -> int:
    from finqa_rag.evaluation.corpus import describe_corpus

    _write_json(args.output_dir / "corpus.json", describe_corpus(settings.raw_dir))
    return 0


def _evaluate_retrieval(settings: Settings, args: argparse.Namespace) -> int:
    from finqa_rag.data.finqa import load_questions
    from finqa_rag.evaluation.environment import describe
    from finqa_rag.evaluation.retrieval import (
        TEST_VARIANTS,
        RetrievalLab,
        dev_variants,
        evaluate,
        search_latency,
    )

    lab = RetrievalLab(settings.raw_dir, settings.cache_dir)
    variants = TEST_VARIANTS if args.split == "test" else dev_variants()
    rows, details = evaluate(lab, args.split, variants)
    summary = {
        "split": args.split,
        "questions": len(details),
        "bootstrap": "95 % percentile interval, 2,000 resamples of pages",
        "corpus_pages": len(lab.pages),
        "environment": describe(),
        "rows": rows,
    }
    if args.split == "test":
        questions = load_questions(settings.raw_dir, "test")[:200]
        summary["search_latency_ms"] = search_latency(lab, questions)
    _write_json(args.output_dir / f"retrieval_{args.split}.json", summary)
    if args.split == "test":
        path = args.output_dir / "retrieval_test_ranks.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in details), encoding="utf-8")
    return 0


def _evaluate_answers(settings: Settings, args: argparse.Namespace) -> int:
    return asyncio.run(_run_answers(settings, args))


async def _run_answers(settings: Settings, args: argparse.Namespace) -> int:
    from finqa_rag.evaluation.answers import RETRIEVED_PAGES, SEED, run
    from finqa_rag.evaluation.environment import describe
    from finqa_rag.evaluation.retrieval import RetrievalLab
    from finqa_rag.generation.ollama import ModelError
    from finqa_rag.service import build_client

    lab = RetrievalLab(settings.raw_dir, settings.cache_dir)
    async with build_client(settings) as client:
        try:
            metadata = {
                "split": args.split,
                "seed": SEED,
                "retrieved_pages": RETRIEVED_PAGES,
                "generation": await client.describe(),
                "environment": describe(),
            }
            if difference := _record_run(args.output_dir, args.split, metadata):
                print(f"error: {difference}", file=sys.stderr)
                return 1
            complete = await run(
                client,
                lab,
                args.split,
                args.conditions,
                args.sample,
                args.output_dir / f"answers_{args.split}.jsonl",
                args.max_minutes,
            )
        except ModelError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    print("complete" if complete else "incomplete: run the same command again")
    return 0


def _record_run(folder: Path, split: str, metadata: dict[str, Any]) -> str | None:
    """Store how a run is made. Returns why stored answers cannot be continued, if so.

    Stored answers keep the description they were made with, because the report quotes it.
    """
    from finqa_rag.evaluation.answers import read_records

    path = folder / f"answers_{split}_run.json"
    if not path.exists() or not read_records(folder / f"answers_{split}.jsonl"):
        _write_json(path, metadata)
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(metadata))
    pairs = [(name, stored[name], current[name]) for name in ("seed", "retrieved_pages")]
    for section, names in (
        ("generation", ("model", "digest", "options")),
        ("environment", ("machine",)),
    ):
        pairs += [(name, stored[section].get(name), current[section].get(name)) for name in names]
    changed = [f"{name} is {new}, not {old}" for name, old, new in pairs if old != new]
    if not changed:
        return None
    return (
        f"{folder} holds answers of another run ({'; '.join(changed)}). "
        "Use --output-dir with a new folder."
    )


def _report(settings: Settings, args: argparse.Namespace) -> int:
    from finqa_rag.data.finqa import load_questions
    from finqa_rag.evaluation import readme, report

    results: Path = args.results_dir
    ranks = results / "retrieval_test_ranks.jsonl"
    retrieval = readme.load_json(results / "retrieval_test.json")
    _write_json(results / "retrieval_test.json", report.rescore_retrieval(retrieval, ranks))
    answers = {}
    for split in ("dev", "test"):
        questions = load_questions(settings.raw_dir, split)
        records = report.rescore_answers(results / f"answers_{split}.jsonl", questions)
        run = readme.load_json(results / f"answers_{split}_run.json")
        answers[split] = {**run, **report.summarise_answers(records)}
        _write_json(results / f"answers_{split}.json", answers[split])
    report.draw_answers(answers["test"], args.chart)
    print(args.chart)

    text = args.readme.read_text(encoding="utf-8")
    args.readme.write_text(readme.fill(text, readme.sections(results)), encoding="utf-8")
    print(args.readme)
    return 0


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)


def build_parser() -> argparse.ArgumentParser:
    from finqa_rag.evaluation.conditions import CONDITIONS, TEST_CONDITIONS

    parser = argparse.ArgumentParser(prog="finqa-rag", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help="fetch FinQA at its pinned commit").set_defaults(
        run=_download
    )
    commands.add_parser("index", help="chunk and embed the filing pages").set_defaults(run=_index)

    ask = commands.add_parser("ask", help="answer one question in the terminal")
    ask.add_argument("question")
    ask.add_argument("--company", metavar="TICKER", help="search only this company")
    ask.add_argument("--year", type=int, help="search only annual reports of this year")
    ask.set_defaults(run=_ask)

    ui = commands.add_parser("ui", help="start the chat interface")
    ui.add_argument("--port", type=int, default=8000)
    ui.add_argument("--headless", action="store_true", help="do not open a browser")
    ui.set_defaults(run=_ui)

    evaluate = commands.add_parser("evaluate", help="measure retrieval or answers")
    targets = evaluate.add_subparsers(dest="target", required=True)

    corpus = targets.add_parser("corpus", help="count duplicates, cut tables and label noise")
    corpus.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    corpus.set_defaults(run=_evaluate_corpus)

    retrieval = targets.add_parser("retrieval", help="recall and MRR at page level")
    retrieval.add_argument("--split", choices=("dev", "test"), default="dev")
    retrieval.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    retrieval.set_defaults(run=_evaluate_retrieval)

    answers = targets.add_parser("answers", help="numeric accuracy with the local model")
    answers.add_argument("--split", choices=("dev", "test"), default="dev")
    answers.add_argument("--sample", type=int, default=120, help="questions per condition")
    answers.add_argument(
        "--conditions", nargs="+", choices=tuple(CONDITIONS), default=list(TEST_CONDITIONS)
    )
    answers.add_argument("--max-minutes", type=float, default=20.0, help="stop and resume later")
    answers.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    answers.set_defaults(run=_evaluate_answers)

    report = commands.add_parser(
        "report", help="score the stored results again and fill the README"
    )
    report.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    report.add_argument("--readme", type=Path, default=Path("README.md"))
    report.add_argument("--chart", type=Path, default=Path("docs/images/answers.png"))
    report.set_defaults(run=_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logger.setLevel(logging.INFO if args.verbose else logging.WARNING)
    try:
        return int(args.run(get_settings(), args))
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
