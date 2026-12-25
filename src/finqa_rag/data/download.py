"""Reproducible download of FinQA from a pinned commit of its public repository."""

import hashlib
import logging
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

FINQA_REPOSITORY = "https://github.com/czyssrs/FinQA"
FINQA_COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
_RAW_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/{commit}/dataset/{name}.json"

SPLIT_SHA256 = {
    "train": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "dev": "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    "test": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}


class ChecksumError(RuntimeError):
    """The downloaded file is not the one the results were computed with."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def download_split(name: str, target_dir: Path, client: httpx.Client) -> Path:
    """Fetch one split unless a file with the expected checksum is already present."""
    expected = SPLIT_SHA256[name]
    target = target_dir / f"{name}.json"
    if target.exists() and file_sha256(target) == expected:
        logger.info("%s is present and verified", target)
        return target

    target_dir.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    url = _RAW_URL.format(commit=FINQA_COMMIT, name=name)
    logger.info("downloading %s", url)
    with client.stream("GET", url) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for block in response.iter_bytes():
                handle.write(block)

    actual = file_sha256(partial)
    if actual != expected:
        partial.unlink()
        raise ChecksumError(f"{name}.json has SHA-256 {actual}, expected {expected}")
    return partial.replace(target)


def download_finqa(target_dir: Path, transport: httpx.BaseTransport | None = None) -> list[Path]:
    timeout = httpx.Timeout(60.0, connect=10.0)
    with httpx.Client(timeout=timeout, follow_redirects=True, transport=transport) as client:
        return [download_split(name, target_dir, client) for name in SPLIT_SHA256]
