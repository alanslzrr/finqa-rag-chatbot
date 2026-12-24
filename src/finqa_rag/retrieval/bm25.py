"""BM25 over page units with a tokeniser that suits financial text."""

import logging
import re
from collections.abc import Sequence

import bm25s
import numpy as np
from numpy.typing import NDArray

# The library logs every index build at debug level through its own handler.
logging.getLogger("bm25s").setLevel(logging.WARNING)

_TOKEN = re.compile(r"[a-z]+(?:&[a-z]+)?|\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_POSSESSIVE = re.compile(r"['\u2019]s\b")
_STOPWORDS = """
a an and are as at be by did do does during for from had has have how if in is it its many much
of on or that the these this those to was were what which with
"""
STOPWORDS = frozenset(_STOPWORDS.split())


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers; ``5,829`` and ``5829`` are the same token."""
    text = _POSSESSIVE.sub("", _THOUSANDS.sub("", text.lower()))
    return [token for token in _TOKEN.findall(text) if token not in STOPWORDS]


class BM25Index:
    def __init__(self, texts: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._size = len(texts)
        self._model = bm25s.BM25(k1=k1, b=b)
        self._model.index([tokenize(text) for text in texts], show_progress=False)

    def scores(self, query: str) -> NDArray[np.float32]:
        """One score per text, zero when no query term occurs in it."""
        tokens = [token for token in tokenize(query) if token in self._model.vocab_dict]
        if not tokens:
            return np.zeros(self._size, dtype=np.float32)
        return np.asarray(self._model.get_scores(tokens), dtype=np.float32)
