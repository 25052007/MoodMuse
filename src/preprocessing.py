"""Movie catalog preprocessing pipeline for MoodMuse.

Reads the existing preserved MovieLens + TMDB enriched dataset (movies_enriched.csv)
along with ratings.csv, tags.csv, and links.csv, and builds data/processed/movies_catalog.csv
without modifying any existing raw or processed files.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import (
    LINKS_CSV,
    MOVIES_CATALOG_CSV,
    MOVIES_ENRICHED_CSV,
    RATINGS_CSV,
    TAGS_CSV,
)

logger = logging.getLogger(__name__)

# Noise / housekeeping MovieLens tags that carry little semantic or mood value
NOISY_TAGS = {
    "in netflix queue",
    "netflix",
    "imdb top 250",
    "top 250",
    "watched",
    "to see",
    "to watch",
    "seen",
    "own",
    "owned",
    "dvd",
    "bluray",
    "blu-ray",
    "vhs",
    "r",
    "pg",
    "pg-13",
    "g",
    "nc-17",
    "tv",
    "movie",
    "film",
    "bad",
    "good",
    "great",
    "boring",
    "stupid",
    "terrible",
    "awesome",
    "classic",
    "favorite",
    "favourites",
    "favorites",
    "favourite",
    "seen more than once",
    "want to see",
    "have seen",
    "library",
    "criterion",
    "oscar",
    "academy award",
    "best picture",
    "imdb",
}

YEAR_RE = re.compile(r"\((\d{4})(?:[-–]\d{4})?\)\s*$")


def extract_title_and_year(raw_title: str) -> tuple[str, int | None]:
    """Split 'Toy Story (1995)' into ('Toy Story', 1995)."""
    if not isinstance(raw_title, str):
        return "", None
    s = raw_title.strip()
    m = YEAR_RE.search(s)
    if m:
        year = int(m.group(1))
        clean = s[: m.start()].strip()
        # Move trailing ", The" / ", A" / ", An" back to the front for display
        for art in (", The", ", A", ", An"):
            if clean.endswith(art):
                clean = f"{art[2:]} {clean[:-len(art)].strip()}"
                break
        return clean, year
    for art in (", The", ", A", ", An"):
        if s.endswith(art):
            return f"{art[2:]} {s[:-len(art)].strip()}", None
    return s, None


def clean_genres(raw_genres: str) -> str:
    """Normalize pipe-delimited MovieLens genres, removing '(no genres listed)'."""
    if not isinstance(raw_genres, str) or not raw_genres.strip():
        return ""
    parts = [g.strip() for g in raw_genres.split("|") if g.strip()]
    parts = [g for g in parts if g.lower() != "(no genres listed)"]
    return "|".join(dict.fromkeys(parts))


def clean_tags_for_movie(tags: Iterable[str], max_tags: int = 12) -> list[str]:
    """Deduplicate, normalize, and drop housekeeping tags for a single movie."""
    seen: dict[str, int] = {}
    display: dict[str, str] = {}
    for raw in tags:
        if not isinstance(raw, str):
            continue
        t = re.sub(r"\s+", " ", raw.strip())
        if len(t) < 2 or len(t) > 40:
            continue
        low = t.lower()
        if low in NOISY_TAGS or low.startswith("in netflix") or low.startswith("seen "):
            continue
        if low.isdigit():
            continue
        seen[low] = seen.get(low, 0) + 1
        display.setdefault(low, t)
    ranked = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))
    return [display[k] for k, _ in ranked[:max_tags]]


def compute_bayesian_ratings(ratings_df: pd.DataFrame, m: float = 15.0) -> pd.DataFrame:
    """Compute rating_count, rating_mean, and Bayesian weighted rating per movieId."""
    global_mean = float(ratings_df["rating"].mean())
    agg = (
        ratings_df.groupby("movieId")["rating"]
        .agg(rating_count="count", rating_mean="mean")
        .reset_index()
    )
    c = agg["rating_count"].astype(float)
    v = agg["rating_mean"].astype(float)
    agg["bayesian_rating"] = (c / (c + m)) * v + (m / (c + m)) * global_mean
    agg["popularity_norm"] = np.log1p(c) / np.log1p(max(float(c.max()), 1.0))
    return agg


def build_embedding_text(row: pd.Series) -> str:
    """Construct rich semantic text document for movie embedding.

    Prioritizes plot overview, tagline, genres, user mood/theme tags, and title.
    Gracefully handles missing TMDB overviews/taglines without fabricating text.
    """
    parts: list[str] = []
    title = str(row.get("display_title", "") or row.get("title", "")).strip()
    genres = str(row.get("genres_clean", "")).replace("|", ", ").strip()
    tagline = str(row.get("tagline", "")).strip()
    overview = str(row.get("overview", "")).strip()
    tags = str(row.get("tags", "")).replace("|", ", ").strip()

    if title:
        year = row.get("year")
        if pd.notna(year):
            parts.append(f"{title} ({int(year)}).")
        else:
            parts.append(f"{title}.")
    if genres:
        parts.append(f"Genres: {genres}.")
    if tagline:
        parts.append(f"Tagline: {tagline}")
    if overview:
        parts.append(overview)
    if tags:
        parts.append(f"Themes and moods: {tags}.")
    return " ".join(parts).strip()


def build_movie_catalog(
    enriched_path: Path = MOVIES_ENRICHED_CSV,
    ratings_path: Path = RATINGS_CSV,
    tags_path: Path = TAGS_CSV,
    links_path: Path = LINKS_CSV,
    output_path: Path = MOVIES_CATALOG_CSV,
) -> pd.DataFrame:
    """Build deduplicated, enriched movie catalog CSV from existing datasets."""
    logger.info("Reading existing enriched movie dataset: %s", enriched_path)
    df = pd.read_csv(enriched_path)

    # Normalize text fields cleanly
    for col in ("overview", "tagline", "original_language", "status"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        else:
            df[col] = ""

    # Clean titles & extract release year
    parsed = df["title"].apply(extract_title_and_year)
    df["display_title"] = [p[0] for p in parsed]
    df["year"] = [p[1] for p in parsed]
    df["genres_clean"] = df["genres"].apply(clean_genres)
    df["has_overview"] = df["overview"].str.len() > 0

    # Join IMDb IDs from links.csv
    if links_path.exists():
        links = pd.read_csv(links_path)[["movieId", "imdbId"]].copy()
        links["imdbId"] = links["imdbId"].apply(
            lambda x: f"tt{int(x):07d}" if pd.notna(x) else ""
        )
        df = df.merge(links, on="movieId", how="left")
        df["imdbId"] = df["imdbId"].fillna("")
    else:
        df["imdbId"] = ""

    # Aggregate ratings & Bayesian score
    ratings_df = pd.read_csv(ratings_path)
    rating_stats = compute_bayesian_ratings(ratings_df)
    global_mean = float(ratings_df["rating"].mean())
    df = df.merge(rating_stats, on="movieId", how="left")
    df["rating_count"] = df["rating_count"].fillna(0).astype(int)
    df["rating_mean"] = df["rating_mean"].fillna(0.0).round(3)
    df["bayesian_rating"] = df["bayesian_rating"].fillna(global_mean).round(4)
    df["popularity_norm"] = df["popularity_norm"].fillna(0.0).round(4)

    # Deduplicate by tmdbId (e.g., Confessions of a Dangerous Mind appears twice in MovieLens)
    # Keep the entry with more ratings, then more genres, then lower movieId
    before_dedup = len(df)
    df["_genre_len"] = df["genres_clean"].str.len()
    df = df.sort_values(
        by=["rating_count", "_genre_len", "movieId"],
        ascending=[False, False, True],
    )
    df = df.drop_duplicates(subset=["tmdbId"], keep="first")
    df = df.sort_values("movieId").drop(columns=["_genre_len"]).reset_index(drop=True)
    if before_dedup != len(df):
        logger.info("Deduplicated %d duplicate tmdbId row(s).", before_dedup - len(df))

    # Aggregate cleaned MovieLens user tags per movieId
    tags_df = pd.read_csv(tags_path)
    tag_groups = tags_df.groupby("movieId")["tag"].apply(clean_tags_for_movie)
    df["tags"] = df["movieId"].map(lambda mid: "|".join(tag_groups.get(mid, [])))

    # Construct final semantic embedding document
    df["embedding_text"] = df.apply(build_embedding_text, axis=1)

    output_cols = [
        "movieId",
        "tmdbId",
        "imdbId",
        "title",
        "display_title",
        "year",
        "genres_clean",
        "original_language",
        "overview",
        "tagline",
        "tags",
        "has_overview",
        "status",
        "rating_count",
        "rating_mean",
        "bayesian_rating",
        "popularity_norm",
        "embedding_text",
    ]
    out_df = df[output_cols].copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    logger.info(
        "Saved movie catalog: %s (%d movies, %d with overview, %d with tags)",
        output_path,
        len(out_df),
        int(out_df["has_overview"].sum()),
        int(out_df["tags"].str.len().gt(0).sum()),
    )
    return out_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_movie_catalog()
