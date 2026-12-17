"""
Sentence-Transformer embedding model — lazy loader with retry + Windows
page-file error handling.
"""

import gc
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

EMBEDDING_DIM = 768  # all-mpnet-base-v2 output dimension

_embedding_model = None


def get_embedding_model() -> "SentenceTransformer":
    """Lazy-load and cache the SentenceTransformer on CPU."""
    global _embedding_model
    if _embedding_model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        gc.collect()
        _embedding_model = SentenceTransformer("all-mpnet-base-v2", device="cpu")
        _embedding_model.eval()
        for p in _embedding_model.parameters():
            p.requires_grad_(False)
        gc.collect()
    return _embedding_model


def encode_topics_safe(topics: list, debug_info: list):
    """Encode topics with retries + actionable error on Windows page-file exhaustion."""
    import torch

    last_err = None
    for attempt in range(2):
        try:
            model = get_embedding_model()
            with torch.inference_mode():
                emb = model.encode(
                    topics,
                    show_progress_bar=False,
                    batch_size=1,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                )
            return emb
        except OSError as e:
            last_err = e
            if getattr(e, "winerror", None) == 1455 or "1455" in str(e) or "paging file" in str(e).lower():
                debug_info.append(
                    "[FATAL] Windows ran out of virtual memory (OS error 1455). "
                    "Increase the page file: System Properties → Advanced → Performance "
                    "Settings → Advanced → Virtual memory → Change. "
                    "Recommended: System managed, or Initial=8192 MB / Max=16384 MB."
                )
                global _embedding_model
                _embedding_model = None
                gc.collect()
            else:
                debug_info.append(f"Embedding OSError (attempt {attempt + 1}): {e}")
        except Exception as e:
            last_err = e
            debug_info.append(f"Embedding error (attempt {attempt + 1}): {e}")
        gc.collect()
    raise last_err if last_err else RuntimeError("Unknown embedding failure")
