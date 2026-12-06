"""
Person 1 starting point for FR3 (embedding generation).

NOTE — honesty check on provenance: the previous benchmark session referenced
porting `mean_pooling`/`embed_texts` directly from `benchmark_embeddings.py`
(the script that produced the recall numbers in ARCHITECTURE.md §6). That
script wasn't part of this handoff's file set, so it isn't ported here —
this is a fresh implementation against jina-embeddings-v2-base-code's
documented model card convention (mean pooling with attention-mask weighting,
L2-normalized output). It should be numerically equivalent, but don't assume
that without checking: before trusting this for real ingestion, re-run it
against a few chunks from the original 34-chunk benchmark set and confirm
the similarity scores match what benchmark_embeddings.py produced. If they
don't match, trust the original script, not this file.

Requires: pip install transformers torch einops
"""

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import config

_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL_NAME)
        _model = AutoModel.from_pretrained(config.EMBEDDING_MODEL_NAME, trust_remote_code=True)
        _model.eval()
    return _tokenizer, _model


def _mean_pooling(model_output, attention_mask) -> torch.Tensor:
    token_embeddings = model_output[0]  # (batch, seq_len, hidden)
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def embed_texts(texts: list[str], batch_size: int = 8) -> list[list[float]]:
    """Embed a batch of code chunks. Returns L2-normalized vectors as plain lists
    (ready for Chroma, which expects list[float], not tensors)."""
    tokenizer, model = _load()
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=config.EMBEDDING_MAX_TOKENS,
                return_tensors="pt",
            )
            output = model(**encoded)
            pooled = _mean_pooling(output, encoded["attention_mask"])
            normalized = F.normalize(pooled, p=2, dim=1)
            all_embeddings.extend(normalized.tolist())

    return all_embeddings


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]


if __name__ == "__main__":
    # Quick smoke test — does NOT replace re-verifying against benchmark_embeddings.py
    sample = ["function togglePlayback() { audio.paused ? audio.play() : audio.pause(); }"]
    vecs = embed_texts(sample)
    print(f"embedded {len(sample)} chunk(s) -> dim {len(vecs[0])}")
