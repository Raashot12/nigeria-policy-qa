"""The real embedding model: sentence-transformers' MiniLM, run on the CPU.

The model (about 90 MB) is downloaded on first use and cached by Hugging Face, so creating a
``SentenceTransformerEmbedder`` is instant and costs nothing until ``embed`` is called. Tests use
``FakeEmbedder`` instead and never download anything.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


class SentenceTransformerEmbedder:
    """Turns texts into normalised vectors with a sentence-transformers model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None  # loaded on the first call to embed

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """Return one vector per text, each of length 1, as ``float32``."""
        if self._model is None:
            self._model = _load_model(self.model_name)
        vectors = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


def _load_model(model_name: str) -> Any:
    """Load the model (imported here, so ``import policy_qa`` stays fast and needs no PyTorch)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")
