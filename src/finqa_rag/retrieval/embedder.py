"""Sentence embeddings behind a small protocol, so that tests need no model."""

import logging
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

#: Instruction that each model expects in front of a query (from its model card).
QUERY_PROMPTS = {
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    def encode_documents(self, texts: Sequence[str]) -> NDArray[np.float32]: ...

    def encode_queries(self, texts: Sequence[str]) -> NDArray[np.float32]: ...


class SentenceTransformerEmbedder:
    """Loads the model on first use; vectors are unit length, so dot product is cosine."""

    def __init__(self, model_name: str, *, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._batch_size = batch_size
        self._query_prompt = QUERY_PROMPTS.get(model_name, "")
        logger.info("loading embedding model %s", model_name)
        self._model = SentenceTransformer(model_name)

    def _encode(self, texts: Sequence[str], *, progress: bool) -> NDArray[np.float32]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=progress,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return self._encode(texts, progress=len(texts) > 1000)

    def encode_queries(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return self._encode([self._query_prompt + text for text in texts], progress=False)
