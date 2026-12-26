"""Integration tests for MoodMuse engine, FAISS index, explanations, and SQLite DB."""

from pathlib import Path

import numpy as np
import pytest

from src.config import EMBEDDING_DIM, MOVIE_EMBEDDINGS_PATH, MOVIE_INDEX_PATH
from src.database import MoodMuseDB
from src.explain import (
    expand_mood_query,
    explain_movie_match,
    is_explicitly_upbeat_music,
    requests_comedy,
    should_skip_comedy_movie,
    suggest_refinements,
)
from src.recommender import MoodMuseEngine


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    db_file: Path = tmp_path_factory.mktemp("db") / "test_moodmuse.db"
    db = MoodMuseDB(db_file)
    eng = MoodMuseEngine(db=db, enable_artwork_network=False, load_model=True)
    return eng


def test_persisted_embeddings_and_faiss_shape(engine):
    assert engine.movies is not None, "Movie index must be built first."
    assert MOVIE_EMBEDDINGS_PATH.exists()
    assert MOVIE_INDEX_PATH.exists()
    assert engine.movies.embeddings.shape == (engine.movies.count, EMBEDDING_DIM)
    assert engine.movies.index.ntotal == engine.movies.count
    # Check L2 normalization (~1.0 norm)
    norms = np.linalg.norm(engine.movies.embeddings[:50], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_semantic_and_hybrid_search_return_grounded_results(engine):
    res_h = engine.search_movies("A rainy evening with someone you miss", top_k=8, mode="hybrid", fetch_artwork=False)
    res_s = engine.search_movies("A rainy evening with someone you miss", top_k=8, mode="semantic", fetch_artwork=False)
    assert len(res_h["items"]) == 8
    assert len(res_s["items"]) == 8
    assert res_h["latency_ms"] >= 0
    for item in res_h["items"]:
        assert item["title"]
        assert item["why_match"]
        assert 0.0 <= item["semantic_score"] <= 1.01


def test_filters_and_sorting(engine):
    res = engine.search_movies(
        "ambition and self-discovery",
        top_k=10,
        genres=["Drama"],
        min_year=1990,
        max_year=2015,
        min_rating=3.5,
        sort_by="rating",
        fetch_artwork=False,
    )
    assert len(res["items"]) > 0
    for it in res["items"]:
        assert "Drama" in it["genres"]
        assert 1990 <= it["year"] <= 2015
        assert it["rating_mean"] >= 3.5


def test_similar_items_excludes_self(engine):
    sample_id = int(engine.movies.df.iloc[0]["movieId"])
    sim = engine.find_similar("movie", sample_id, top_k=6, fetch_artwork=False)
    assert sim is not None
    assert len(sim["items"]) == 6
    assert all(it["id"] != sample_id for it in sim["items"])


def test_personalization_and_dismiss_persistence(engine):
    res = engine.search_movies("Nostalgia and childhood memories", top_k=5, fetch_artwork=False)
    first_id = res["items"][0]["id"]
    second_id = res["items"][1]["id"]

    engine.db.set_interaction("movie", first_id, "like")
    engine.db.set_interaction("movie", second_id, "dismiss")

    res2 = engine.search_movies("Nostalgia and childhood memories", top_k=8, personalized=True, fetch_artwork=False)
    assert res2["personalized_active"] is True
    returned_ids = [it["id"] for it in res2["items"]]
    assert second_id not in returned_ids

    # Clean up
    engine.db.remove_interaction("movie", first_id, "like")
    engine.db.remove_interaction("movie", second_id, "dismiss")


def test_explanation_and_refinements_grounded():
    why, chips = explain_movie_match(
        query="rainy nostalgic memories",
        semantic_score=0.58,
        genres=["Drama", "Romance"],
        tags=["nostalgic", "atmospheric"],
        overview="On a rainy evening, two friends recall childhood memories.",
        rating_mean=4.2,
        rating_count=120,
    )
    assert "rainy" in why.lower() or "memories" in why.lower()
    assert len(chips) > 0
    assert len(suggest_refinements("rain", 0.30, 0)) > 0


def test_rain_queries_normalize_across_english_and_hindi():
    expanded_queries = {
        expand_mood_query(query)
        for query in ("rain", "Baarish", "barish", "बारिश", "बरसात", "বৃষ্টি", "brishti", "lluvia", "pluie")
    }

    assert len(expanded_queries) == 1
    expanded = expanded_queries.pop()
    assert "nostalgic romance" in expanded
    assert "monsoon rain" in expanded


def test_baarish_search_avoids_near_title_match(engine):
    results = engine.search_movies("Baarish", top_k=8, fetch_artwork=False)

    assert "nostalgic romance" in results["expanded_query"]
    assert all(not item["title"].casefold().startswith("baar") for item in results["items"])


def test_sad_search_avoids_comedy_and_explicitly_upbeat_items(engine):
    movies = engine.search_movies("sad", top_k=12, fetch_artwork=False)
    music = engine.search_music("sad", top_k=12, fetch_artwork=False)

    assert movies["items"]
    assert all("Comedy" not in item["genres"] for item in movies["items"])
    assert music["items"]
    assert all(
        not is_explicitly_upbeat_music(item["tags"], item["description"] or "")
        for item in music["items"]
    )
    assert should_skip_comedy_movie("sad", ["Comedy", "Drama"])
    assert not should_skip_comedy_movie("sad comedy", ["Comedy", "Drama"])
    assert requests_comedy("a funny movie")


def test_collections_dynamically_retrieve(engine):
    col = engine.get_collection("rainy-day-cinema", limit=5, fetch_artwork=False)
    assert col is not None
    assert len(col["movies"]) == 5
