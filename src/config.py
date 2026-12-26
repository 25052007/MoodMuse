"""Centralized configuration and paths for MoodMuse."""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Data paths (existing raw/processed datasets are preserved untouched)
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ML_DIR = RAW_DIR / "ml-latest-small"
KGREC_DIR = RAW_DIR / "kgrec-music"
PROCESSED_DIR = DATA_DIR / "processed"

MOVIES_ENRICHED_CSV = PROCESSED_DIR / "movies_enriched.csv"
RATINGS_CSV = ML_DIR / "ratings.csv"
TAGS_CSV = ML_DIR / "tags.csv"
LINKS_CSV = ML_DIR / "links.csv"

MOVIES_CATALOG_CSV = PROCESSED_DIR / "movies_catalog.csv"
MUSIC_CATALOG_CSV = PROCESSED_DIR / "music_catalog.csv"
DB_PATH = DATA_DIR / "moodmuse.db"

# Embedding & index persistence
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
INDEXES_DIR = BASE_DIR / "indexes"

MOVIE_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "movie_embeddings.npy"
MOVIE_IDS_PATH = EMBEDDINGS_DIR / "movie_ids.npy"
MOVIE_META_PATH = EMBEDDINGS_DIR / "movie_meta.json"
MOVIE_INDEX_PATH = INDEXES_DIR / "movies.faiss"

MUSIC_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "music_embeddings.npy"
MUSIC_IDS_PATH = EMBEDDINGS_DIR / "music_ids.npy"
MUSIC_META_PATH = EMBEDDINGS_DIR / "music_meta.json"
MUSIC_INDEX_PATH = INDEXES_DIR / "music.faiss"

# Model configuration (reuses existing cached multilingual MiniLM 384-d model)
MODEL_NAME = os.getenv(
    "MOODMUSE_MODEL_NAME", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
EMBEDDING_DIM = 384
EMBED_BATCH_SIZE = 64

# Ensure HuggingFace Hub skips xet (matches existing notebook workaround)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# TMDB configuration (kept strictly server-side; never exposed to frontend)
TMDB_READ_ACCESS_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN", "")
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_BACKDROP_BASE = "https://image.tmdb.org/t/p/w780"
