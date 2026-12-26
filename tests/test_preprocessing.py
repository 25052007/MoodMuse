"""Unit tests for MoodMuse preprocessing helpers."""

import pandas as pd

from src.preprocessing import (
    build_embedding_text,
    clean_genres,
    clean_tags_for_movie,
    compute_bayesian_ratings,
    extract_title_and_year,
)


def test_extract_title_and_year():
    assert extract_title_and_year("Toy Story (1995)") == ("Toy Story", 1995)
    assert extract_title_and_year("Shawshank Redemption, The (1994)") == ("The Shawshank Redemption", 1994)
    assert extract_title_and_year("Untitled Film") == ("Untitled Film", None)


def test_clean_genres():
    assert clean_genres("Drama|Romance|Drama") == "Drama|Romance"
    assert clean_genres("(no genres listed)") == ""
    assert clean_genres("") == ""


def test_clean_tags_filters_noise():
    raw = ["in netflix queue", "atmospheric", "ATMOSPHERIC", "surreal", "dvd", "1999", "x", "nostalgic"]
    cleaned = clean_tags_for_movie(raw)
    assert "atmospheric" in [t.lower() for t in cleaned]
    assert "surreal" in [t.lower() for t in cleaned]
    assert "nostalgic" in [t.lower() for t in cleaned]
    assert "in netflix queue" not in [t.lower() for t in cleaned]
    assert "dvd" not in [t.lower() for t in cleaned]
    # Deduplicated
    assert len([t for t in cleaned if t.lower() == "atmospheric"]) == 1


def test_compute_bayesian_ratings():
    ratings = pd.DataFrame([
        {"userId": 1, "movieId": 10, "rating": 5.0},
        {"userId": 2, "movieId": 20, "rating": 4.5},
        {"userId": 3, "movieId": 20, "rating": 4.5},
        {"userId": 4, "movieId": 20, "rating": 4.5},
        {"userId": 5, "movieId": 30, "rating": 2.0},
    ])
    agg = compute_bayesian_ratings(ratings, m=10.0).set_index("movieId")
    # Single 5.0 rating should be pulled down closer to global mean than a stronger sample
    assert agg.loc[10, "bayesian_rating"] < 5.0
    assert agg.loc[20, "bayesian_rating"] > agg.loc[30, "bayesian_rating"]
    assert 0.0 <= agg.loc[20, "popularity_norm"] <= 1.0


def test_build_embedding_text_handles_missing_overview():
    row = pd.Series({
        "display_title": "Mystery Film",
        "year": 2001,
        "genres_clean": "Drama|Mystery",
        "tagline": "",
        "overview": "",
        "tags": "atmospheric|quiet",
    })
    text = build_embedding_text(row)
    assert "Mystery Film (2001)." in text
    assert "Genres: Drama, Mystery." in text
    assert "Themes and moods: atmospheric, quiet." in text
    assert "Tagline:" not in text
