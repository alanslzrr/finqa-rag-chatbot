"""Build, store and load the page index.

The index directory holds ``pages.jsonl``, ``units.jsonl``, ``vectors.npy`` and a manifest with
everything that determines its content. The corpus has a few thousand pages, so search is an
exact matrix product and needs no approximate index.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from finqa_rag.chunking import ChunkingConfig, Unit, chunk_page
from finqa_rag.data.download import FINQA_COMMIT
from finqa_rag.data.finqa import Page
from finqa_rag.retrieval.embedder import Embedder

FORMAT_VERSION = 1


class IndexNotFoundError(FileNotFoundError):
    """The index has not been built, or was built by an incompatible version."""


@dataclass(frozen=True, slots=True)
class PageIndex:
    pages: list[Page]
    units: list[Unit]
    vectors: NDArray[np.float32]
    embedding_model: str


def embed_cached(texts: Sequence[str], embedder: Embedder, cache_dir: Path) -> NDArray[np.float32]:
    """Document vectors, computed once for a given model and list of texts."""
    key = hashlib.sha256(json.dumps([embedder.model_name, list(texts)]).encode()).hexdigest()[:24]
    path = cache_dir / f"{key}.npy"
    if path.exists():
        cached: NDArray[np.float32] = np.load(path)
        return cached
    vectors = embedder.encode_documents(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def chunk_pages(pages: Sequence[Page], config: ChunkingConfig) -> list[Unit]:
    return [unit for page in pages for unit in chunk_page(page, config)]


def build_index(
    pages: Sequence[Page], embedder: Embedder, config: ChunkingConfig, index_dir: Path
) -> PageIndex:
    units = chunk_pages(pages, config)
    vectors = embedder.encode_documents([unit.text for unit in units])
    index_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(index_dir / "pages.jsonl", [asdict(page) for page in pages])
    _write_jsonl(index_dir / "units.jsonl", [asdict(unit) for unit in units])
    np.save(index_dir / "vectors.npy", vectors)
    manifest = {
        "format": FORMAT_VERSION,
        "finqa_commit": FINQA_COMMIT,
        "embedding_model": embedder.model_name,
        "chunking": asdict(config),
        "pages": len(pages),
        "units": len(units),
    }
    # Written last: an interrupted build leaves no manifest and is not loaded.
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return PageIndex(list(pages), units, vectors, embedder.model_name)


def load_index(index_dir: Path, embedding_model: str) -> PageIndex:
    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise IndexNotFoundError(f"No index in {index_dir}. Run `finqa-rag index` first.")
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != FORMAT_VERSION or manifest["embedding_model"] != embedding_model:
        raise IndexNotFoundError(
            f"The index in {index_dir} was built with {manifest['embedding_model']}, not "
            f"{embedding_model}. Run `finqa-rag index` again."
        )
    pages = [
        Page(
            page_id=row["page_id"],
            before=tuple(row["before"]),
            table=tuple(tuple(cells) for cells in row["table"]),
            after=tuple(row["after"]),
            split=row["split"],
        )
        for row in _read_jsonl(index_dir / "pages.jsonl")
    ]
    units = [Unit(**row) for row in _read_jsonl(index_dir / "units.jsonl")]
    return PageIndex(pages, units, np.load(index_dir / "vectors.npy"), embedding_model)


def _write_jsonl(path: Path, rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]
