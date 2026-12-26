"""KGRec-Music ingestion, preprocessing, embedding, and FAISS indexing pipeline.

Data source & licensing:
    KGRec-Music (Oramas, Ostuni, Vigliensoni — UPF Music Technology Group)
    License: Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)
    Third-party sources: Songfacts.com (descriptions) and Last.fm (tags & implicit
    user-item interactions, derivative work under Last.fm API ToS §4.1).
    Restricted strictly to non-commercial academic/educational use.

Important data honesty note:
    The official KGRec-Music release anonymizes song titles and artist names; each
    item is identified solely by its integer ID (1..8640) alongside its Songfacts
    textual story, Last.fm tags, and implicit interaction count. MoodMuse NEVER
    fabricates song titles, artists, or mismatched album artwork.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBED_BATCH_SIZE,
    EMBEDDING_DIM,
    KGREC_DIR,
    MODEL_NAME,
    MUSIC_CATALOG_CSV,
    MUSIC_EMBEDDINGS_PATH,
    MUSIC_IDS_PATH,
    MUSIC_INDEX_PATH,
    MUSIC_META_PATH,
)

logger = logging.getLogger(__name__)

# Clean Penn-Treebank style artifacts in Songfacts descriptions
PTB_REPLACEMENTS = [
    ("-LRB-", "("),
    ("-RRB-", ")"),
    ("-LSB-", "["),
    ("-RSB-", "]"),
    ("``", '"'),
    ("''", '"'),
]

# Drop noisy / spam / meta / NSFW Last.fm tags while keeping genuine genre & mood descriptors
MUSIC_NOISE_TAGS = {
    "other", "general", "shit", "good-stuff", "seen-live", "favorites", "favorite",
    "favourite", "favourites", "love-at-first-listen", "awesome", "great", "best",
    "amazing", "cool", "nice", "good", "bad", "fuck", "fucking", "vagina-power",
    "vaginal", "botany-songs", "the-word-lawn", "calendar-songs", "present-participle",
    "songs-with-individual-pictures", "songs-which-are-played-in-hm-stores",
    "me-gusta", "my-music", "my-favorites", "stream", "owned", "check-out",
    "under-2000-listeners", "all", "misc", "random", "unknown", "untitled",
    "spotify", "youtube", "itunes", "mp3", "album", "single", "song", "track",
    "music", "fip", "kat-fm", "relevant-magazine", "0", "1", "2", "3",
}


def find_kgrec_music_root(base_dir: Path = KGREC_DIR) -> Path | None:
    """Locate the extracted KGRec-music directory containing descriptions/."""
    candidates = [
        base_dir / "KGRec-dataset" / "KGRec-music",
        base_dir / "KGRec-music",
        base_dir,
    ]
    for c in candidates:
        if (c / "descriptions").is_dir():
            return c
    return None


def clean_songfacts_text(raw: str, max_chars: int = 1200) -> str:
    """Clean spacing and Penn Treebank tokens without altering factual content."""
    if not raw:
        return ""
    text = raw.strip()
    for src, dst in PTB_REPLACEMENTS:
        text = text.replace(src, dst)
    # Collapse whitespace before punctuation
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r'"\s+', '"', text)
    text = re.sub(r'\s+"', '"', text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        cut = text[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        text = f"{cut}..."
    return text


def clean_lastfm_tags(raw: str, max_tags: int = 16) -> list[str]:
    """Normalize space-separated hyphenated Last.fm tags and drop noisy tags."""
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw.split():
        low = tok.strip().lower()
        if not low or low in MUSIC_NOISE_TAGS:
            continue
        if len(low) < 3 or len(low) > 28:
            continue
        # Skip pure decades like 90s/2010s only if they're single-digit/weird; keep decades readable
        if re.fullmatch(r"\d+", low):
            continue
        if any(bad in low for bad in ("fuck", "shit", "vagina", "penis", "bitch", "porn", "nazi")):
            continue
        pretty = low.replace("-", " ").strip()
        if pretty in seen:
            continue
        seen.add(pretty)
        out.append(pretty)
        if len(out) >= max_tags:
            break
    return out


def load_interaction_counts(kgrec_root: Path) -> dict[int, int]:
    """Aggregate real play/interaction counts per item ID from implicit_lf_dataset.csv."""
    for fname in ("implicit_lf_dataset.csv", "implicit_lf_dataset.txt"):
        fpath = kgrec_root / fname
        if fpath.exists():
            logger.info("Reading KGRec-Music interactions from %s", fpath)
            df = pd.read_csv(fpath, sep="\t", header=None, usecols=[1], names=["item_id"])
            counts = df["item_id"].value_counts()
            return {int(k): int(v) for k, v in counts.items()}
    return {}


def build_music_embedding_text(title: str, tags: list[str], description: str) -> str:
    """Create a rich, faithful text document for semantic embedding."""
    parts: list[str] = []
    if tags:
        parts.append(f"Moods and genres: {', '.join(tags[:14])}.")
    if description:
        # Focus embedding window on the first ~550 chars where song theme/story is densest
        parts.append(description[:550])
    if not parts:
        parts.append(title)
    return " ".join(parts).strip()


def build_music_catalog(output_path: Path = MUSIC_CATALOG_CSV) -> pd.DataFrame:
    """Parse extracted KGRec-Music files into data/processed/music_catalog.csv."""
    root = find_kgrec_music_root()
    if root is None:
        raise FileNotFoundError(
            f"KGRec-Music not found under {KGREC_DIR}. "
            "Place the extracted KGRec-music folder (with descriptions/ and tags/) there."
        )

    desc_dir = root / "descriptions"
    tags_dir = root / "tags"
    counts = load_interaction_counts(root)

    desc_files = sorted(
        (p for p in desc_dir.glob("*.txt") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )
    logger.info("Parsing %d KGRec-Music items from %s", len(desc_files), root)

    records: list[dict] = []
    for df_path in desc_files:
        item_id = int(df_path.stem)
        raw_desc = df_path.read_text(encoding="utf-8", errors="replace")
        desc = clean_songfacts_text(raw_desc, max_chars=900)

        tag_path = tags_dir / f"{item_id}.txt"
        tags = (
            clean_lastfm_tags(tag_path.read_text(encoding="utf-8", errors="replace"))
            if tag_path.exists()
            else []
        )

        # Honest display title — never fabricate song names or artists
        top_moods = [t.title() for t in tags[:2]]
        display_title = f"KGRec Track #{item_id}"
        if top_moods:
            artist_label = f"{' · '.join(top_moods)} (Anonymized Songfacts entry)"
        else:
            artist_label = "Anonymized Songfacts entry"

        inter_count = counts.get(item_id, 0)
        emb_text = build_music_embedding_text(display_title, tags, desc)

        records.append({
            "musicId": item_id,
            "item_key": f"kgrec_{item_id}",
            "title": display_title,
            "artist": artist_label,
            "tags": "|".join(tags),
            "description": desc,
            "interaction_count": inter_count,
            "source": "KGRec-Music (UPF MTG / Songfacts & Last.fm)",
            "license": "CC BY-NC 3.0",
            "embedding_text": emb_text,
        })

    df = pd.DataFrame(records)
    max_c = max(float(df["interaction_count"].max()), 1.0)
    df["popularity_norm"] = (np.log1p(df["interaction_count"].astype(float)) / np.log1p(max_c)).round(4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(
        "Saved music catalog: %s (%d tracks, %d with descriptions, %d with tags)",
        output_path,
        len(df),
        int(df["description"].str.len().gt(0).sum()),
        int(df["tags"].str.len().gt(0).sum()),
    )
    return df


def build_music_index(force: bool = False, batch_size: int = EMBED_BATCH_SIZE) -> dict:
    """Build and persist 384-d embeddings and FAISS IndexFlatIP for KGRec-Music."""
    if not MUSIC_CATALOG_CSV.exists() or force:
        catalog = build_music_catalog()
    else:
        catalog = pd.read_csv(MUSIC_CATALOG_CSV)
        catalog["embedding_text"] = catalog["embedding_text"].fillna("").astype(str)

    if (
        not force
        and MUSIC_EMBEDDINGS_PATH.exists()
        and MUSIC_IDS_PATH.exists()
        and MUSIC_INDEX_PATH.exists()
        and MUSIC_META_PATH.exists()
    ):
        meta = json.loads(MUSIC_META_PATH.read_text(encoding="utf-8"))
        if meta.get("count") == len(catalog) and meta.get("model_name") == MODEL_NAME:
            logger.info("Existing music index is up to date (%d items). Skipping rebuild.", len(catalog))
            return meta

    t0 = time.perf_counter()
    logger.info("Loading sentence-transformer model: %s (CPU)", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    load_sec = time.perf_counter() - t0

    texts = catalog["embedding_text"].fillna("").astype(str).tolist()
    ids = catalog["musicId"].astype("int64").to_numpy()

    logger.info("Encoding %d KGRec-Music tracks in batches of %d...", len(texts), batch_size)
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

    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    MUSIC_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MUSIC_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.save(MUSIC_EMBEDDINGS_PATH, embeddings)
    np.save(MUSIC_IDS_PATH, ids)
    faiss.write_index(index, str(MUSIC_INDEX_PATH))

    meta = {
        "modality": "music",
        "source": "KGRec-Music (UPF MTG / Songfacts & Last.fm)",
        "license": "CC BY-NC 3.0 (Non-commercial research/educational use)",
        "titles_anonymized": True,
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
    MUSIC_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Persisted music embeddings (%s), IDs, FAISS index (%s, %d vectors) in %.1fs.",
        embeddings.shape,
        MUSIC_INDEX_PATH.name,
        index.ntotal,
        enc_sec,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MoodMuse KGRec-Music catalog, embeddings, and FAISS index.")
    parser.add_argument("--force", action="store_true", help="Rebuild catalog, embeddings, and index.")
    parser.add_argument("--batch-size", type=int, default=EMBED_BATCH_SIZE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_music_index(force=args.force, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
