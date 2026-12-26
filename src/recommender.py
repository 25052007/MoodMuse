"""Core MoodMuse recommendation engine.

Uses persisted 384-d paraphrase-multilingual-MiniLM-L12-v2 embeddings and
FAISS CPU IndexFlatIP indexes for both Movies (MovieLens + TMDB) and Music
(KGRec-Music, CC BY-NC 3.0).

Supports:
- Pure semantic vs. Hybrid ranking (semantic-dominant; popularity never dominates)
- Mood-aware query enrichment
- Metadata filtering & sorting
- Optional personalization via liked/saved embedding centroid and dismiss penalties
- Similar-item recommendations
- Shared-embedding cross-modal discovery (movies ↔ music in 384-d text space)
- Data-derived curated discovery collections
- Grounded "Why this matches" explanations & query refinement suggestions
"""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.collections_data import DISCOVERY_COLLECTIONS, get_collection_by_slug
from src.config import (
    EMBEDDING_DIM,
    MODEL_NAME,
    MOVIE_EMBEDDINGS_PATH,
    MOVIE_IDS_PATH,
    MOVIE_INDEX_PATH,
    MOVIE_META_PATH,
    MOVIES_CATALOG_CSV,
    MUSIC_CATALOG_CSV,
    MUSIC_EMBEDDINGS_PATH,
    MUSIC_IDS_PATH,
    MUSIC_INDEX_PATH,
    MUSIC_META_PATH,
)
from src.database import MoodMuseDB
from src.explain import (
    _extract_content_terms,
    expand_mood_query,
    explain_movie_match,
    explain_music_match,
    explain_similar_match,
    has_sad_intent,
    is_explicitly_upbeat_music,
    requests_upbeat_music,
    should_skip_comedy_movie,
    suggest_refinements,
)
from src.tmdb_artwork import ArtworkService

logger = logging.getLogger(__name__)


class ModalityIndex:
    """Loaded catalog + FAISS IndexFlatIP + L2-normalized embedding matrix for one modality."""

    def __init__(
        self,
        modality: str,
        df: pd.DataFrame,
        id_col: str,
        index: faiss.Index,
        embeddings: np.ndarray,
        ids: np.ndarray,
        meta: dict[str, Any],
    ) -> None:
        self.modality = modality
        self.df = df.reset_index(drop=True)
        self.id_col = id_col
        self.index = index
        self.embeddings = embeddings
        self.ids = ids
        self.meta = meta
        self.id_to_row: dict[int, int] = {int(v): i for i, v in enumerate(ids)}

    @property
    def count(self) -> int:
        return len(self.df)


class MoodMuseEngine:
    """Unified multimedia semantic retrieval and recommendation engine."""

    def __init__(
        self,
        db: MoodMuseDB | None = None,
        enable_artwork_network: bool = True,
        load_model: bool = True,
    ) -> None:
        self.db = db or MoodMuseDB()
        self.artwork = ArtworkService(self.db, enable_network=enable_artwork_network)
        self.model: SentenceTransformer | None = None
        self.movies: ModalityIndex | None = None
        self.music: ModalityIndex | None = None
        self._genre_options: list[str] = []
        self._language_options: list[dict[str, Any]] = []
        self._music_tag_options: list[str] = []
        self._year_bounds: dict[str, int] = {"min": 1900, "max": 2020}

        if load_model:
            self.load_model()
        self.load_indexes()

    def load_model(self) -> None:
        if self.model is not None:
            return
        t0 = time.perf_counter()
        logger.info("Loading embedding model: %s (CPU)", MODEL_NAME)
        self.model = SentenceTransformer(MODEL_NAME, device="cpu")
        logger.info("Embedding model loaded in %.2fs", time.perf_counter() - t0)

    def load_indexes(self) -> None:
        """Load persisted movie and music catalogs, embeddings, and FAISS indexes."""
        if (
            MOVIES_CATALOG_CSV.exists()
            and MOVIE_INDEX_PATH.exists()
            and MOVIE_EMBEDDINGS_PATH.exists()
            and MOVIE_IDS_PATH.exists()
        ):
            df = pd.read_csv(MOVIES_CATALOG_CSV)
            for col in ("display_title", "title", "genres_clean", "overview", "tagline", "tags", "original_language", "imdbId", "status"):
                if col in df.columns:
                    df[col] = df[col].fillna("").astype(str)
            index = faiss.read_index(str(MOVIE_INDEX_PATH))
            embeddings = np.load(MOVIE_EMBEDDINGS_PATH).astype("float32")
            ids = np.load(MOVIE_IDS_PATH).astype("int64")
            meta = json.loads(MOVIE_META_PATH.read_text(encoding="utf-8")) if MOVIE_META_PATH.exists() else {}
            self.movies = ModalityIndex("movie", df, "movieId", index, embeddings, ids, meta)
            self._compute_movie_facets()
            logger.info("Loaded movie index: %d items, dim=%d", self.movies.count, embeddings.shape[1])
        else:
            logger.warning("Movie index artifacts not found; run python -m src.build_movie_index")

        if (
            MUSIC_CATALOG_CSV.exists()
            and MUSIC_INDEX_PATH.exists()
            and MUSIC_EMBEDDINGS_PATH.exists()
            and MUSIC_IDS_PATH.exists()
        ):
            mdf = pd.read_csv(MUSIC_CATALOG_CSV)
            for col in ("title", "artist", "tags", "description", "source", "license", "item_key"):
                if col in mdf.columns:
                    mdf[col] = mdf[col].fillna("").astype(str)
            mindex = faiss.read_index(str(MUSIC_INDEX_PATH))
            membeddings = np.load(MUSIC_EMBEDDINGS_PATH).astype("float32")
            mids = np.load(MUSIC_IDS_PATH).astype("int64")
            mmeta = json.loads(MUSIC_META_PATH.read_text(encoding="utf-8")) if MUSIC_META_PATH.exists() else {}
            self.music = ModalityIndex("music", mdf, "musicId", mindex, membeddings, mids, mmeta)
            self._compute_music_facets()
            logger.info("Loaded music index: %d items, dim=%d", self.music.count, membeddings.shape[1])
        else:
            logger.info("Music index not yet built (clean integration point ready).")

    def _compute_movie_facets(self) -> None:
        if self.movies is None:
            return
        df = self.movies.df
        genre_counts: dict[str, int] = {}
        for gstr in df["genres_clean"]:
            for g in gstr.split("|"):
                if g:
                    genre_counts[g] = genre_counts.get(g, 0) + 1
        self._genre_options = [g for g, _ in sorted(genre_counts.items(), key=lambda kv: (-kv[1], kv[0]))]

        lang_counts = df["original_language"].value_counts()
        self._language_options = [
            {"code": str(code), "count": int(cnt)}
            for code, cnt in lang_counts.head(18).items()
            if str(code).strip()
        ]
        years = df["year"].dropna()
        if len(years):
            self._year_bounds = {"min": int(years.min()), "max": int(years.max())}

    def _compute_music_facets(self) -> None:
        if self.music is None:
            return
        counts: dict[str, int] = {}
        for tstr in self.music.df["tags"]:
            for t in tstr.split("|"):
                tl = t.strip().lower()
                if tl and len(tl) >= 3:
                    counts[tl] = counts.get(tl, 0) + 1
        self._music_tag_options = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:40]]

    # ── Status & Facets ──────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.movies is not None else "degraded",
            "model_name": MODEL_NAME,
            "model_loaded": self.model is not None,
            "embedding_dim": EMBEDDING_DIM,
            "movies": {
                "available": self.movies is not None,
                "count": self.movies.count if self.movies else 0,
                "index_type": self.movies.meta.get("index_type", "IndexFlatIP") if self.movies else None,
                "with_overview": int(self.movies.df["has_overview"].sum()) if self.movies and "has_overview" in self.movies.df.columns else 0,
                "built_at": self.movies.meta.get("built_at") if self.movies else None,
            },
            "music": {
                "available": self.music is not None,
                "count": self.music.count if self.music else 0,
                "index_type": self.music.meta.get("index_type", "IndexFlatIP") if self.music else None,
                "source": self.music.meta.get("source", "KGRec-Music (UPF MTG)") if self.music else None,
                "license": self.music.meta.get("license", "CC BY-NC 3.0") if self.music else None,
                "built_at": self.music.meta.get("built_at") if self.music else None,
            },
            "genres": self._genre_options,
            "languages": self._language_options,
            "year_bounds": self._year_bounds,
            "music_tags": self._music_tag_options,
            "tmdb_artwork_enabled": bool(self.artwork.enable_network),
        }

    # ── Encoding helpers ─────────────────────────────────────────────────

    def encode_query(self, text: str) -> np.ndarray:
        if self.model is None:
            self.load_model()
        vec = self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
        vec = np.ascontiguousarray(vec.astype("float32"))
        faiss.normalize_L2(vec)
        return vec

    def _compute_user_profile(self, modality_idx: ModalityIndex) -> tuple[np.ndarray | None, set[int]]:
        pos_ids, neg_ids = self.db.get_profile_ids(modality_idx.modality)
        pos_rows = [modality_idx.id_to_row[i] for i in pos_ids if i in modality_idx.id_to_row]
        neg_set = {i for i in neg_ids}
        if not pos_rows:
            return None, neg_set
        centroid = modality_idx.embeddings[pos_rows].mean(axis=0).astype("float32")
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-8:
            centroid = centroid / norm
        return centroid, neg_set

    def _lexical_overlap_score(self, query_terms: list[str], text_blob: str, tags_or_genres: set[str]) -> float:
        if not query_terms:
            return 0.0
        blob_low = text_blob.lower()
        hits = 0.0
        for qt in query_terms:
            if qt in tags_or_genres:
                hits += 1.0
            elif qt in blob_low:
                hits += 0.65
            elif len(qt) >= 5 and qt[:5] in blob_low:
                hits += 0.4
        return min(hits / max(len(query_terms), 1), 1.0)

    # ── Serializers ──────────────────────────────────────────────────────

    def _movie_row_to_dict(
        self,
        row: pd.Series,
        semantic_score: float = 0.0,
        final_score: float = 0.0,
        explanation: str = "",
        chips: list[str] | None = None,
        interaction_map: dict[int, set[str]] | None = None,
    ) -> dict[str, Any]:
        mid = int(row["movieId"])
        genres = [g for g in str(row.get("genres_clean", "")).split("|") if g]
        tags = [t for t in str(row.get("tags", "")).split("|") if t]
        year_val = row.get("year")
        year = int(year_val) if pd.notna(year_val) else None
        actions = sorted((interaction_map or {}).get(mid, set()))
        return {
            "id": mid,
            "type": "movie",
            "tmdb_id": int(row["tmdbId"]) if pd.notna(row.get("tmdbId")) else None,
            "imdb_id": str(row.get("imdbId", "")) or None,
            "title": str(row.get("display_title") or row.get("title", "")),
            "original_title": str(row.get("title", "")),
            "year": year,
            "genres": genres,
            "language": str(row.get("original_language", "")) or None,
            "overview": str(row.get("overview", "")) or None,
            "tagline": str(row.get("tagline", "")) or None,
            "tags": tags,
            "rating_mean": round(float(row.get("rating_mean", 0.0)), 2) if int(row.get("rating_count", 0)) > 0 else None,
            "rating_count": int(row.get("rating_count", 0)),
            "bayesian_rating": round(float(row.get("bayesian_rating", 0.0)), 2),
            "semantic_score": round(float(semantic_score), 4),
            "score": round(float(final_score), 4),
            "why_match": explanation,
            "match_chips": chips or [],
            "user_actions": actions,
            "poster_url": None,
            "backdrop_url": None,
            "external_url": f"https://www.themoviedb.org/movie/{int(row['tmdbId'])}" if pd.notna(row.get("tmdbId")) else None,
        }

    def _music_row_to_dict(
        self,
        row: pd.Series,
        semantic_score: float = 0.0,
        final_score: float = 0.0,
        explanation: str = "",
        chips: list[str] | None = None,
        interaction_map: dict[int, set[str]] | None = None,
    ) -> dict[str, Any]:
        mid = int(row["musicId"])
        tags = [t for t in str(row.get("tags", "")).split("|") if t]
        actions = sorted((interaction_map or {}).get(mid, set()))
        desc = str(row.get("description", "")).strip()
        return {
            "id": mid,
            "type": "music",
            "title": str(row.get("title", "")),
            "artist": str(row.get("artist", "")),
            "tags": tags,
            "description": desc or None,
            "interaction_count": int(row.get("interaction_count", 0)),
            "source": str(row.get("source", "KGRec-Music")),
            "license": str(row.get("license", "CC BY-NC 3.0")),
            "semantic_score": round(float(semantic_score), 4),
            "score": round(float(final_score), 4),
            "why_match": explanation,
            "match_chips": chips or [],
            "user_actions": actions,
            "poster_url": None,
            "preview_url": None,
            "external_url": None,
        }

    # ── Movie Search ─────────────────────────────────────────────────────

    def search_movies(
        self,
        query: str,
        top_k: int = 12,
        mode: str = "hybrid",  # "semantic" | "hybrid"
        personalized: bool = False,
        genres: list[str] | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
        min_rating: float | None = None,
        language: str | None = None,
        sort_by: str = "relevance",  # "relevance" | "semantic" | "rating" | "newest" | "oldest" | "popular"
        mood_expand: bool = True,
        fetch_artwork: bool = True,
        exclude_ids: set[int] | None = None,
        precomputed_vector: np.ndarray | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.movies is None:
            return {
                "items": [],
                "latency_ms": 0.0,
                "total_candidates": 0,
                "suggestions": [],
                "expanded_query": query,
                "personalized_active": False,
            }

        effective_query = expand_mood_query(query) if (mood_expand and precomputed_vector is None and query.strip()) else query.strip()
        qvec = precomputed_vector if precomputed_vector is not None else self.encode_query(effective_query)

        # Pull generous candidate pool so filters & personalization preserve recall
        pool_k = min(max(top_k * 18, 250), self.movies.count)
        scores, idxs = self.movies.index.search(qvec, pool_k)

        query_terms = _extract_content_terms(effective_query)
        genre_filter = {g.strip().lower() for g in (genres or []) if g.strip()}
        lang_filter = (language or "").strip().lower()
        excluded = set(exclude_ids or set())

        profile_vec, dismissed_ids = self._compute_user_profile(self.movies)
        interaction_map = self.db.get_interaction_map("movie")

        # Normalize Bayesian rating to [0, 1] across MovieLens scale (1.0 - 5.0)
        candidates: list[dict[str, Any]] = []
        df = self.movies.df

        for sem_score, row_idx in zip(scores[0], idxs[0]):
            if row_idx < 0:
                continue
            row = df.iloc[int(row_idx)]
            mid = int(row["movieId"])
            if mid in excluded or mid in dismissed_ids:
                continue

            row_genres_raw = str(row.get("genres_clean", ""))
            row_genres = [g for g in row_genres_raw.split("|") if g]
            row_genres_low = {g.lower() for g in row_genres}

            if should_skip_comedy_movie(effective_query, row_genres):
                continue
            if genre_filter and not (genre_filter & row_genres_low):
                continue
            year_val = row.get("year")
            if min_year is not None and (pd.isna(year_val) or int(year_val) < min_year):
                continue
            if max_year is not None and (pd.isna(year_val) or int(year_val) > max_year):
                continue
            rating_mean = float(row.get("rating_mean", 0.0))
            rating_count = int(row.get("rating_count", 0))
            if min_rating is not None and (rating_count == 0 or rating_mean < min_rating):
                continue
            if lang_filter and str(row.get("original_language", "")).lower() != lang_filter:
                continue

            sem = max(float(sem_score), 0.0)
            tags = [t for t in str(row.get("tags", "")).split("|") if t]
            tag_genre_set = row_genres_low | {t.lower() for t in tags}

            if mode == "semantic":
                final = sem
                pers_boost = 0.0
            else:
                # Hybrid score: semantic relevance stays strongly dominant (0.72)
                # Metadata lexical match (0.14), quality (0.10), popularity (0.04)
                meta_blob = f"{row.get('display_title', '')} {row.get('overview', '')} {row.get('tagline', '')} {' '.join(tags)} {' '.join(row_genres)}"
                lex = self._lexical_overlap_score(query_terms, meta_blob, tag_genre_set)
                quality = max(min((float(row.get("bayesian_rating", 3.5)) - 2.0) / 2.8, 1.0), 0.0)
                pop = float(row.get("popularity_norm", 0.0))
                final = 0.72 * sem + 0.14 * lex + 0.10 * quality + 0.04 * pop

                pers_boost = 0.0
                if personalized and profile_vec is not None:
                    sim_profile = max(float(np.dot(self.movies.embeddings[int(row_idx)], profile_vec)), 0.0)
                    pers_boost = 0.10 * sim_profile
                    final += pers_boost

            candidates.append({
                "row": row,
                "sem": sem,
                "final": final,
                "pers_boost": pers_boost,
                "genres": row_genres,
                "tags": tags,
                "rating_mean": rating_mean,
                "rating_count": rating_count,
                "year": int(year_val) if pd.notna(year_val) else 0,
            })

        # Sort
        if sort_by == "semantic":
            candidates.sort(key=lambda c: c["sem"], reverse=True)
        elif sort_by == "rating":
            candidates.sort(key=lambda c: (float(c["row"].get("bayesian_rating", 0.0)), c["sem"]), reverse=True)
        elif sort_by == "newest":
            candidates.sort(key=lambda c: (c["year"], c["sem"]), reverse=True)
        elif sort_by == "oldest":
            candidates.sort(key=lambda c: (c["year"] if c["year"] > 0 else 9999, -c["sem"]))
        elif sort_by == "popular":
            candidates.sort(key=lambda c: (c["rating_count"], c["sem"]), reverse=True)
        else:
            candidates.sort(key=lambda c: c["final"], reverse=True)

        selected = candidates[:top_k]
        items: list[dict[str, Any]] = []
        for c in selected:
            r = c["row"]
            why, chips = explain_movie_match(
                query=effective_query,
                semantic_score=c["sem"],
                genres=c["genres"],
                tags=c["tags"],
                overview=str(r.get("overview", "")),
                tagline=str(r.get("tagline", "")),
                rating_mean=c["rating_mean"],
                rating_count=c["rating_count"],
                personalized_boost=c["pers_boost"],
            )
            items.append(self._movie_row_to_dict(r, c["sem"], c["final"], why, chips, interaction_map))

        if fetch_artwork and items:
            self.artwork.enrich_movies(items, fetch_missing=True)

        max_sem = max((c["sem"] for c in selected), default=0.0)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "items": items,
            "latency_ms": round(latency_ms, 2),
            "total_candidates": len(candidates),
            "expanded_query": effective_query,
            "suggestions": suggest_refinements(effective_query, max_sem, len(items)) if query.strip() else [],
            "personalized_active": bool(personalized and profile_vec is not None),
        }

    # ── Music Search ─────────────────────────────────────────────────────

    def search_music(
        self,
        query: str,
        top_k: int = 12,
        mode: str = "hybrid",
        personalized: bool = False,
        tags_filter: list[str] | None = None,
        sort_by: str = "relevance",  # "relevance" | "semantic" | "popular"
        mood_expand: bool = True,
        fetch_artwork: bool = True,
        exclude_ids: set[int] | None = None,
        precomputed_vector: np.ndarray | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.music is None:
            return {
                "items": [],
                "latency_ms": 0.0,
                "total_candidates": 0,
                "suggestions": [],
                "expanded_query": query,
                "personalized_active": False,
                "available": False,
                "message": "Music index is not yet built. Run python -m src.music_pipeline to enable KGRec-Music search.",
            }

        effective_query = expand_mood_query(query) if (mood_expand and precomputed_vector is None and query.strip()) else query.strip()
        qvec = precomputed_vector if precomputed_vector is not None else self.encode_query(effective_query)

        pool_k = min(max(top_k * 18, 250), self.music.count)
        scores, idxs = self.music.index.search(qvec, pool_k)

        query_terms = _extract_content_terms(effective_query)
        req_tags = {t.strip().lower() for t in (tags_filter or []) if t.strip()}
        excluded = set(exclude_ids or set())

        profile_vec, dismissed_ids = self._compute_user_profile(self.music)
        interaction_map = self.db.get_interaction_map("music")

        df = self.music.df
        max_pop = max(float(df["popularity_norm"].max()) if "popularity_norm" in df.columns else 1.0, 1e-6)
        candidates: list[dict[str, Any]] = []

        for sem_score, row_idx in zip(scores[0], idxs[0]):
            if row_idx < 0:
                continue
            row = df.iloc[int(row_idx)]
            mid = int(row["musicId"])
            if mid in excluded or mid in dismissed_ids:
                continue

            row_tags = [t for t in str(row.get("tags", "")).split("|") if t]
            row_tags_low = {t.lower() for t in row_tags}
            description = str(row.get("description", ""))
            if (
                has_sad_intent(effective_query)
                and not requests_upbeat_music(effective_query)
                and is_explicitly_upbeat_music(row_tags, description)
            ):
                continue
            if req_tags and not (req_tags & row_tags_low):
                continue

            sem = max(float(sem_score), 0.0)
            if mode == "semantic":
                final = sem
                pers_boost = 0.0
            else:
                meta_blob = f"{row.get('title', '')} {row.get('artist', '')} {row.get('description', '')} {' '.join(row_tags)}"
                lex = self._lexical_overlap_score(query_terms, meta_blob, row_tags_low)
                pop = float(row.get("popularity_norm", 0.0)) / max_pop
                final = 0.76 * sem + 0.17 * lex + 0.07 * pop

                pers_boost = 0.0
                if personalized and profile_vec is not None:
                    sim_profile = max(float(np.dot(self.music.embeddings[int(row_idx)], profile_vec)), 0.0)
                    pers_boost = 0.10 * sim_profile
                    final += pers_boost

            candidates.append({
                "row": row,
                "sem": sem,
                "final": final,
                "pers_boost": pers_boost,
                "tags": row_tags,
                "description": description,
                "interaction_count": int(row.get("interaction_count", 0)),
            })

        if sort_by == "semantic":
            candidates.sort(key=lambda c: c["sem"], reverse=True)
        elif sort_by == "popular":
            candidates.sort(key=lambda c: (c["interaction_count"], c["sem"]), reverse=True)
        else:
            candidates.sort(key=lambda c: c["final"], reverse=True)

        selected = candidates[:top_k]
        items: list[dict[str, Any]] = []
        for c in selected:
            r = c["row"]
            why, chips = explain_music_match(
                query=effective_query,
                semantic_score=c["sem"],
                tags=c["tags"],
                description=c["description"],
                artist=str(r.get("artist", "")),
                interaction_count=c["interaction_count"],
                personalized_boost=c["pers_boost"],
            )
            items.append(self._music_row_to_dict(r, c["sem"], c["final"], why, chips, interaction_map))

        if fetch_artwork and items:
            self.artwork.enrich_music(items, fetch_missing=True)

        max_sem = max((c["sem"] for c in selected), default=0.0)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "items": items,
            "latency_ms": round(latency_ms, 2),
            "total_candidates": len(candidates),
            "expanded_query": effective_query,
            "suggestions": suggest_refinements(effective_query, max_sem, len(items)) if query.strip() else [],
            "personalized_active": bool(personalized and profile_vec is not None),
            "available": True,
        }

    # ── Item Details ─────────────────────────────────────────────────────

    def get_item(self, item_type: str, item_id: int, fetch_artwork: bool = True) -> dict[str, Any] | None:
        if item_type == "movie":
            if self.movies is None or item_id not in self.movies.id_to_row:
                return None
            row = self.movies.df.iloc[self.movies.id_to_row[item_id]]
            d = self._movie_row_to_dict(row, interaction_map=self.db.get_interaction_map("movie"))
            if fetch_artwork:
                self.artwork.enrich_movies([d], fetch_missing=True)
            return d
        if item_type == "music":
            if self.music is None or item_id not in self.music.id_to_row:
                return None
            row = self.music.df.iloc[self.music.id_to_row[item_id]]
            d = self._music_row_to_dict(row, interaction_map=self.db.get_interaction_map("music"))
            if fetch_artwork:
                self.artwork.enrich_music([d], fetch_missing=True)
            return d
        return None

    # ── Similar Items (same modality) ────────────────────────────────────

    def find_similar(
        self,
        item_type: str,
        item_id: int,
        top_k: int = 8,
        fetch_artwork: bool = True,
    ) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        if item_type == "movie":
            if self.movies is None or item_id not in self.movies.id_to_row:
                return None
            row_idx = self.movies.id_to_row[item_id]
            src_row = self.movies.df.iloc[row_idx]
            src_title = str(src_row.get("display_title") or src_row.get("title", ""))
            src_genres = {g for g in str(src_row.get("genres_clean", "")).split("|") if g}
            src_tags = {t.lower() for t in str(src_row.get("tags", "")).split("|") if t}
            qvec = np.ascontiguousarray(self.movies.embeddings[row_idx : row_idx + 1].astype("float32"))
            scores, idxs = self.movies.index.search(qvec, min(top_k * 4 + 5, self.movies.count))
            interaction_map = self.db.get_interaction_map("movie")
            _, dismissed = self._compute_user_profile(self.movies)

            items: list[dict[str, Any]] = []
            for sem_score, idx in zip(scores[0], idxs[0]):
                if idx < 0 or int(idx) == row_idx:
                    continue
                r = self.movies.df.iloc[int(idx)]
                mid = int(r["movieId"])
                if mid in dismissed:
                    continue
                g_list = [g for g in str(r.get("genres_clean", "")).split("|") if g]
                t_list = [t for t in str(r.get("tags", "")).split("|") if t]
                shared_g = sorted(src_genres & set(g_list))
                shared_t = [t for t in t_list if t.lower() in src_tags]
                sem = max(float(sem_score), 0.0)
                why, chips = explain_similar_match(src_title, shared_g, shared_t, sem)
                items.append(self._movie_row_to_dict(r, sem, sem, why, chips, interaction_map))
                if len(items) >= top_k:
                    break
            if fetch_artwork and items:
                self.artwork.enrich_movies(items, fetch_missing=True)
            return {
                "source_type": "movie",
                "source_id": item_id,
                "source_title": src_title,
                "items": items,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if item_type == "music":
            if self.music is None or item_id not in self.music.id_to_row:
                return None
            row_idx = self.music.id_to_row[item_id]
            src_row = self.music.df.iloc[row_idx]
            src_title = str(src_row.get("title", ""))
            src_tags = {t.lower() for t in str(src_row.get("tags", "")).split("|") if t}
            qvec = np.ascontiguousarray(self.music.embeddings[row_idx : row_idx + 1].astype("float32"))
            scores, idxs = self.music.index.search(qvec, min(top_k * 4 + 5, self.music.count))
            interaction_map = self.db.get_interaction_map("music")
            _, dismissed = self._compute_user_profile(self.music)

            items = []
            for sem_score, idx in zip(scores[0], idxs[0]):
                if idx < 0 or int(idx) == row_idx:
                    continue
                r = self.music.df.iloc[int(idx)]
                mid = int(r["musicId"])
                if mid in dismissed:
                    continue
                t_list = [t for t in str(r.get("tags", "")).split("|") if t]
                shared_t = [t for t in t_list if t.lower() in src_tags]
                sem = max(float(sem_score), 0.0)
                why, chips = explain_similar_match(src_title, [], shared_t, sem)
                items.append(self._music_row_to_dict(r, sem, sem, why, chips, interaction_map))
                if len(items) >= top_k:
                    break
            if fetch_artwork and items:
                self.artwork.enrich_music(items, fetch_missing=True)
            return {
                "source_type": "music",
                "source_id": item_id,
                "source_title": src_title,
                "items": items,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return None

    # ── Shared-Embedding Cross-Modal Discovery ───────────────────────────

    def cross_modal_discover(
        self,
        source_type: str,
        source_id: int,
        top_k: int = 8,
        fetch_artwork: bool = True,
    ) -> dict[str, Any] | None:
        """Project a movie's text embedding to search music (or vice versa).

        Honest note: Both modalities share the same 384-d multilingual MiniLM
        text embedding space (descriptions, genres, tags). This matches shared
        themes and moods linguistically — it is NOT raw audio/video understanding.
        """
        if source_type == "movie":
            if self.movies is None or source_id not in self.movies.id_to_row:
                return None
            row_idx = self.movies.id_to_row[source_id]
            src_row = self.movies.df.iloc[row_idx]
            src_title = str(src_row.get("display_title") or src_row.get("title", ""))
            qvec = np.ascontiguousarray(self.movies.embeddings[row_idx : row_idx + 1].astype("float32"))
            desc_query = f"{src_row.get('genres_clean', '').replace('|', ' ')} {src_row.get('tags', '').replace('|', ' ')} {src_row.get('overview', '')}"
            res = self.search_music(
                query=desc_query[:280],
                top_k=top_k,
                mode="semantic",
                mood_expand=False,
                fetch_artwork=fetch_artwork,
                precomputed_vector=qvec,
            )
            return {
                "source_type": "movie",
                "target_type": "music",
                "source_id": source_id,
                "source_title": src_title,
                "method": "shared_text_embedding_space (paraphrase-multilingual-MiniLM-L12-v2)",
                "items": res["items"],
                "latency_ms": res["latency_ms"],
                "available": self.music is not None,
            }

        if source_type == "music":
            if self.music is None or source_id not in self.music.id_to_row:
                return None
            row_idx = self.music.id_to_row[source_id]
            src_row = self.music.df.iloc[row_idx]
            src_title = str(src_row.get("title", ""))
            qvec = np.ascontiguousarray(self.music.embeddings[row_idx : row_idx + 1].astype("float32"))
            desc_query = f"{src_row.get('tags', '').replace('|', ' ')} {src_row.get('description', '')}"
            res = self.search_movies(
                query=desc_query[:280],
                top_k=top_k,
                mode="semantic",
                mood_expand=False,
                fetch_artwork=fetch_artwork,
                precomputed_vector=qvec,
            )
            return {
                "source_type": "music",
                "target_type": "movie",
                "source_id": source_id,
                "source_title": src_title,
                "method": "shared_text_embedding_space (paraphrase-multilingual-MiniLM-L12-v2)",
                "items": res["items"],
                "latency_ms": res["latency_ms"],
                "available": self.movies is not None,
            }
        return None

    # ── Discovery Collections (data-derived at runtime) ──────────────────

    def list_collections(self) -> list[dict[str, Any]]:
        out = []
        for c in DISCOVERY_COLLECTIONS:
            # Lightweight preview count without extra network latency
            out.append({
                "slug": c["slug"],
                "title": c["title"],
                "subtitle": c["subtitle"],
                "query": c["query"],
                "accent": c["accent"],
                "emoji": c["emoji"],
                "movie_genres": c["movie_genres"],
                "music_tags": c["music_tags"],
            })
        return out

    def get_collection(self, slug: str, limit: int = 8, fetch_artwork: bool = True) -> dict[str, Any] | None:
        c = get_collection_by_slug(slug)
        if not c:
            return None
        movies_res = self.search_movies(
            query=c["query"],
            top_k=limit,
            mode="hybrid",
            genres=c["movie_genres"] or None,
            fetch_artwork=fetch_artwork,
        )
        music_res = self.search_music(
            query=c["query"],
            top_k=limit,
            mode="hybrid",
            tags_filter=None,  # keep semantic diversity broad inside collections
            fetch_artwork=fetch_artwork,
        )
        return {
            **c,
            "movies": movies_res["items"],
            "music": music_res["items"],
            "latency_ms": round(movies_res["latency_ms"] + music_res["latency_ms"], 2),
        }

    # ── Hydrate saved/liked items ────────────────────────────────────────

    def get_user_items(self, action: str | None = None, fetch_artwork: bool = True) -> list[dict[str, Any]]:
        rows = self.db.get_interactions(action=action)
        movies: list[dict[str, Any]] = []
        music: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for r in rows:
            key = (r["item_type"], int(r["item_id"]))
            if key in seen:
                continue
            seen.add(key)
            item = self.get_item(r["item_type"], int(r["item_id"]), fetch_artwork=False)
            if item:
                item["last_action"] = r["action"]
                item["interacted_at"] = r["created_at"]
                if r["item_type"] == "movie":
                    movies.append(item)
                else:
                    music.append(item)
        if fetch_artwork:
            if movies:
                self.artwork.enrich_movies(movies, fetch_missing=True)
            if music:
                self.artwork.enrich_music(music, fetch_missing=True)
        combined = movies + music
        combined.sort(key=lambda x: x.get("interacted_at", ""), reverse=True)
        return combined

    # ── Utility metrics for evaluation ───────────────────────────────────

    def embedding_cosine_similarity(self, modality: str, item_ids: list[int]) -> float:
        """Compute average pairwise cosine similarity (1 - diversity) for a list of item IDs."""
        mod = self.movies if modality == "movie" else self.music
        if mod is None or len(item_ids) < 2:
            return 0.0
        rows = [mod.id_to_row[i] for i in item_ids if i in mod.id_to_row]
        if len(rows) < 2:
            return 0.0
        vecs = mod.embeddings[rows]
        sim_mat = vecs @ vecs.T
        n = len(rows)
        tri = sim_mat[np.triu_indices(n, k=1)]
        return float(np.mean(tri))

    def clamp_score(self, val: float) -> float:
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val
