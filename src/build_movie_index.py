"""Build and persist batched 384-d movie embeddings and FAISS CPU IndexFlatIP.

Reuses the existing cached paraphrase-multilingual-MiniLM-L12-v2 model.
Run:
    python -m src.build_movie_index
    python -m src.build_movie_index --force
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBED_BATCH_SIZE,
    EMBEDDING_DIM,
    MODEL_NAME,
    MOVIE_EMBEDDINGS_PATH,
    MOVIE_IDS_PATH,
    MOVIE_INDEX_PATH,
    MOVIE_META_PATH,
    MOVIES_CATALOG_CSV,
)
from src.preprocessing import build_movie_catalog

logger = logging.getLogger(__name__)


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build exact cosine-similarity FAISS index (inner product on L2-normalized vectors)."""
    vectors = np.ascontiguousarray(embeddings.astype("float32"))
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_movie_index(force: bool = False, batch_size: int = EMBED_BATCH_SIZE) -> dict:
    """Generate/load movie embeddings and persist FAISS index + metadata."""
    if not MOVIES_CATALOG_CSV.exists() or force:
        catalog = build_movie_catalog()
    else:
        catalog = pd.read_csv(MOVIES_CATALOG_CSV)
        catalog["embedding_text"] = catalog["embedding_text"].fillna("").astype(str)

    if (
        not force
        and MOVIE_EMBEDDINGS_PATH.exists()
        and MOVIE_IDS_PATH.exists()
        and MOVIE_INDEX_PATH.exists()
        and MOVIE_META_PATH.exists()
    ):
        meta = json.loads(MOVIE_META_PATH.read_text(encoding="utf-8"))
        if meta.get("count") == len(catalog) and meta.get("model_name") == MODEL_NAME:
            logger.info("Existing movie index is up to date (%d items). Skipping rebuild.", len(catalog))
            return meta

    t0 = time.perf_counter()
    logger.info("Loading sentence-transformer model: %s (CPU)", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    load_sec = time.perf_counter() - t0

    texts = catalog["embedding_text"].fillna("").astype(str).tolist()
    ids = catalog["movieId"].astype("int64").to_numpy()

    logger.info("Encoding %d movies in batches of %d...", len(texts), batch_size)
    t_enc = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.ascontiguousarray(embeddings.astype("float32"))
    enc_sec = time.perf_counter() - t_enc

    if embeddings.shape != (len(catalog), EMBEDDING_DIM):
        raise ValueError(
            f"Unexpected embedding shape {embeddings.shape}, expected ({len(catalog)}, {EMBEDDING_DIM})"
        )

    # Extra safety L2 normalization before saving + indexing
    faiss.normalize_L2(embeddings)
    index = build_faiss_index(embeddings)

    MOVIE_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MOVIE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.save(MOVIE_EMBEDDINGS_PATH, embeddings)
    np.save(MOVIE_IDS_PATH, ids)
    faiss.write_index(index, str(MOVIE_INDEX_PATH))

    meta = {
        "modality": "movie",
        "model_name": MODEL_NAME,
        "embedding_dim": int(embeddings.shape[1]),
        "count": int(len(catalog)),
        "index_type": "IndexFlatIP",
        "normalized": True,
        "batch_size": int(batch_size),
        "model_load_seconds": round(load_sec, 2),
        "encode_seconds": round(enc_sec, 2),
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    MOVIE_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Persisted movie embeddings (%s), IDs, FAISS index (%s, %d vectors) in %.1fs.",
        embeddings.shape,
        MOVIE_INDEX_PATH.name,
        index.ntotal,
        enc_sec,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MoodMuse movie embeddings and FAISS index.")
    parser.add_argument("--force", action="store_true", help="Rebuild catalog, embeddings, and index.")
    parser.add_argument("--batch-size", type=int, default=EMBED_BATCH_SIZE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_movie_index(force=args.force, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
