# MoodMuse Architecture

**MoodMuse — *Find what you feel.*** is a CPU-friendly semantic multimedia recommendation engine combining **MovieLens + TMDB** (movies) and **KGRec-Music** (music) in a shared 384-dimensional multilingual vector space.

## System Overview

```mermaid
flowchart LR
    U["User (React + Vite UI)"] -->|"Natural-language mood query"| API["FastAPI Backend (app/main.py)"]
    API --> ENG["MoodMuseEngine (src/recommender.py)"]
    ENG --> ENC["paraphrase-multilingual-MiniLM-L12-v2 (384-d, CPU)"]
    ENC --> MF["FAISS IndexFlatIP (movies.faiss)"]
    ENC --> SF["FAISS IndexFlatIP (music.faiss)"]
    MF --> HR["Hybrid Mood Reranker"]
    SF --> HR
    HR --> EX["Grounded Explanation Generator (src/explain.py)"]
    EX --> ART["Cached Artwork Service (TMDB / iTunes)"]
    API --> DB["SQLite (data/moodmuse.db)"]
    DB -.->|"Likes/Saves centroid & dismisses"| HR
```

## Offline Indexing Pipeline

```mermaid
flowchart TD
    ML["MovieLens raw (movies, ratings, tags, links)"] --> PREP["src/preprocessing.py"]
    TMDB["Existing movies_enriched.csv (9,734 movies)"] --> PREP
    PREP --> MC["data/processed/movies_catalog.csv"]
    MC --> BMI["src/build_movie_index.py"]
    BMI --> ME["embeddings/movie_embeddings.npy (N × 384, float32, L2)"]
    BMI --> MI["indexes/movies.faiss (IndexFlatIP)"]

    KG["KGRec-Music (CC BY-NC 3.0)"] --> MP["src/music_pipeline.py"]
    MP --> SC["data/processed/music_catalog.csv"]
    SC --> MP
    MP --> SE["embeddings/music_embeddings.npy (M × 384, float32, L2)"]
    MP --> SI["indexes/music.faiss (IndexFlatIP)"]
```

## Key Design Decisions

1. **Preserved Existing Assets**: All original datasets (`data/raw/ml-latest-small/`, `data/processed/movies_clean.csv`, `movies_tmdb.csv`, `movies_enriched.csv`), `src/fetch_tmdb.py`, and `notebooks/01_semantic_search_basics.ipynb` remain completely untouched. New derived artifacts (`movies_catalog.csv`, `music_catalog.csv`, embeddings, FAISS indexes) live alongside them.
2. **Duplicate Handling**: MovieLens contains a duplicate `tmdbId` (`4912`: *Confessions of a Dangerous Mind* mapped to both `movieId=6003` and `144606`). `src/preprocessing.py` deduplicates by `tmdbId`, retaining the record with more user ratings.
3. **Tag Hygiene**: Noisy housekeeping tags (e.g., `in netflix queue`, `imdb top 250`, `dvd`) are stripped before building semantic documents while keeping mood/theme tags (`atmospheric`, `surreal`, `nostalgic`, `thought-provoking`).
4. **Hybrid Scoring (Semantic-Dominant)**:
   - **Movies:** `0.72 × semantic + 0.14 × lexical_meta_alignment + 0.10 × bayesian_quality + 0.04 × log_popularity`
   - **Music:** `0.76 × semantic + 0.17 × lexical_meta_alignment + 0.07 × log_popularity`
   - **Personalized Mode (optional):** adds `0.10 × cos(item, liked_saved_centroid)` and excludes dismissed items.
   - Popularity is deliberately capped so nuanced mood queries surface fitting hidden gems rather than only blockbusters.
5. **Honest Cross-Modal Discovery**: Both modalities are encoded by the exact same `paraphrase-multilingual-MiniLM-L12-v2` model, allowing a movie's text embedding to query the music FAISS index (and vice versa). The UI explicitly labels this as *shared text-embedding thematic matching* — not raw audio/video perception.
6. **Grounded Explanations**: `src/explain.py` generates *"Why this matches"* text strictly from actual cosine similarity, overlapping query/mood terms present in the item's description/tags/genres, and real ratings. Nothing is hallucinated or fabricated.
7. **Secrets Protection**: `TMDB_READ_ACCESS_TOKEN` stays exclusively on the Python backend in `.env` (gitignored). Artwork URLs and optional metadata are fetched lazily and cached in SQLite (`data/moodmuse.db`).

## Data Sources & Licensing

| Dataset / API | Role | License & Attribution |
|---|---|---|
| **MovieLens Latest-Small** | Movie titles, genres, 100,836 ratings, 3,683 tags | GroupLens Research (non-commercial research/educational use) |
| **TMDB API** | Movie overviews, taglines, language, cached posters | TMDB API Terms (this product uses the TMDB API but is not endorsed or certified by TMDB) |
| **KGRec-Music** | Song titles, artists, Songfacts descriptions, Last.fm tags & play counts | **CC BY-NC 3.0** (Oramas et al., UPF MTG); Songfacts.com & Last.fm ToS restrictions apply |
| **iTunes Search API** | Optional album artwork & 30-second audio previews (cached) | Public Apple iTunes Search API |
