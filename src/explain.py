"""Grounded, honest explanation generator for MoodMuse recommendations.

Every explanation is strictly derived from actual movie/song descriptions,
genres, tags, semantic score, and metadata. Nothing is invented.
"""

from __future__ import annotations

import re
from typing import Iterable

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "can", "about", "into", "over", "after",
    "something", "someone", "movie", "movies", "film", "films", "song", "songs",
    "music", "track", "tracks", "feel", "feeling", "feels", "like", "very",
    "really", "just", "more", "most", "that", "this", "these", "those", "it",
    "its", "their", "them", "they", "you", "your", "me", "my", "we", "our",
    "who", "what", "when", "where", "which", "while", "during", "through",
    "stories", "story", "kind", "type", "want", "looking", "find", "give",
    "good", "best", "make", "makes", "made", "some", "any", "all",
}

# Lightweight mood lexicon ONLY for matching query intent to actual item text/tags/genres
MOOD_SYNONYMS: dict[str, set[str]] = {
    "rainy": {"rain", "rainy", "rainfall", "drizzle", "monsoon", "storm", "wet", "umbrella", "autumn", "fog", "gloomy", "window", "evening"},
    "nostalgia": {"nostalgic", "nostalgia", "memory", "memories", "childhood", "past", "youth", "growing", "remember", "retro", "old"},
    "melancholic": {"melancholy", "melancholic", "sad", "sorrow", "loss", "grief", "lonely", "loneliness", "bittersweet", "heartbreak", "depressing", "tearjerker"},
    "peaceful": {"peaceful", "calm", "quiet", "gentle", "serene", "soft", "ambient", "relaxing", "chill", "mellow", "soothing", "tranquil"},
    "love": {"love", "romance", "romantic", "passion", "couple", "relationship", "affection", "heart", "lover", "lovers", "crush", "falling"},
    "ambition": {"ambition", "ambitious", "dream", "dreams", "success", "struggle", "journey", "self-discovery", "discover", "career", "achieve", "determination", "passion", "purpose"},
    "lonely": {"lonely", "loneliness", "alone", "solitude", "isolated", "isolation", "night", "midnight", "empty", "miss", "missing"},
    "hopeful": {"hope", "hopeful", "uplifting", "inspiring", "inspiration", "optimistic", "triumph", "redemption", "courage", "bright"},
    "dark": {"dark", "noir", "mystery", "suspense", "psychological", "eerie", "ominous", "haunting", "thriller", "shadow", "sinister"},
    "cozy": {"cozy", "warm", "comfort", "comforting", "heartwarming", "sweet", "charming", "wholesome", "feel-good", "friendship"},
    "coming-of-age": {"coming-of-age", "adolescence", "teen", "teenage", "youth", "school", "high school", "college", "growing up", "childhood"},
}

SAD_QUERY_TERMS = MOOD_SYNONYMS["melancholic"] | {"sadness", "heartbroken", "heartbreaking"}
UPBEAT_MUSIC_TERMS = (
    "upbeat",
    "happy",
    "cheerful",
    "joyful",
    "uplifting",
    "party",
    "feel-good",
    "feel good",
    "makes me wanna dance",
)

RAIN_QUERY_ALIASES = (
    "baarish",
    "barish",
    "barsaat",
    "barsat",
    "बारिश",
    "बरसात",
    "brishti",
    "bristi",
    "বৃষ্টি",
    "বর্ষা",
    "lluvia",
    "pluie",
)

MOOD_EXPANSION_TERMS: dict[str, tuple[str, ...]] = {
    "rainy": (
        "nostalgic romance",
        "rainy evening",
        "monsoon rain",
        "memories",
        "longing",
        "quiet atmosphere",
    ),
}

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9'-]{2,}")


def _extract_content_terms(text: str) -> list[str]:
    tokens = [t.lower().strip("'-") for t in TOKEN_RE.findall(text or "")]
    return [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]


def _normalize_rain_aliases(query: str) -> str:
    normalized = query
    for alias in sorted(RAIN_QUERY_ALIASES, key=len, reverse=True):
        normalized = re.sub(
            rf"(?<!\w){re.escape(alias)}(?!\w)",
            "rain",
            normalized,
            flags=re.IGNORECASE,
        )
    return normalized


def has_sad_intent(query: str) -> bool:
    return bool(set(_extract_content_terms(query)) & SAD_QUERY_TERMS)


def requests_comedy(query: str) -> bool:
    without_negated_comedy = re.sub(
        r"\b(?:not|no|without)\s+(?:a\s+)?(?:comedy|comedies|comedic|funny|humorous)\b",
        "",
        query,
        flags=re.IGNORECASE,
    )
    return bool(re.search(r"\b(?:comedy|comedies|comedic|funny|humorous|humor)\b", without_negated_comedy, re.IGNORECASE))


def should_skip_comedy_movie(query: str, genres: Iterable[str]) -> bool:
    return has_sad_intent(query) and not requests_comedy(query) and any(
        genre.casefold() == "comedy" for genre in genres
    )


def is_explicitly_upbeat_music(tags: Iterable[str], description: str) -> bool:
    item_text = " ".join([*tags, description]).casefold()
    return any(
        re.search(rf"\b{re.escape(term)}\b", item_text)
        for term in UPBEAT_MUSIC_TERMS
    )


def requests_upbeat_music(query: str) -> bool:
    query_text = (query or "").casefold()
    return any(
        re.search(rf"\b{re.escape(term)}\b", query_text)
        for term in UPBEAT_MUSIC_TERMS
    )


def _collect_matched_terms(query: str, text_blob: str, tags: Iterable[str], genres: Iterable[str]) -> list[str]:
    q_terms = _extract_content_terms(query)
    if not q_terms:
        return []
    blob_low = text_blob.lower()
    blob_words = set(_extract_content_terms(text_blob))
    tag_set = {t.lower() for t in tags if t}
    genre_set = {g.lower() for g in genres if g}

    hits: list[str] = []
    seen: set[str] = set()

    # Direct word matches in tags/genres/description
    for qt in q_terms:
        if qt in tag_set or qt in genre_set or qt in blob_words:
            if qt not in seen:
                hits.append(qt)
                seen.add(qt)
        elif len(qt) >= 5:
            stem = qt[:5]
            for bw in blob_words:
                if bw.startswith(stem) and bw not in seen:
                    hits.append(bw)
                    seen.add(bw)
                    break

    # Mood-related actual terms present in the item's own text/tags
    if len(hits) < 3:
        for mood_key, related in MOOD_SYNONYMS.items():
            if any(qt in related or qt == mood_key for qt in q_terms):
                for rw in sorted(related):
                    if rw in tag_set or (len(rw) >= 4 and re.search(rf"\b{re.escape(rw)}\b", blob_low)):
                        if rw not in seen:
                            hits.append(rw)
                            seen.add(rw)
                            if len(hits) >= 4:
                                return hits
    return hits[:4]


def expand_mood_query(query: str) -> str:
    """Normalize supported rain aliases and add context for semantic encoding."""
    normalized_query = _normalize_rain_aliases((query or "").strip())
    q_low = normalized_query.lower()
    q_terms = set(_extract_content_terms(q_low))
    if not q_terms:
        return query.strip()

    extra: list[str] = []
    for mood_key, related in MOOD_SYNONYMS.items():
        if mood_key in q_low or (q_terms & related):
            # Add a concise hint of the matching mood family
            preferred = MOOD_EXPANSION_TERMS.get(mood_key)
            terms = preferred if preferred is not None else tuple(sorted(related))
            picks = [w for w in terms if w.casefold() not in q_terms]
            if preferred is None:
                picks = [w for w in picks if " " not in w][:3]
            if picks:
                extra.extend(picks)
    if not extra:
        return normalized_query
    dedup = list(dict.fromkeys(extra))[:6]
    return f"{normalized_query} ({', '.join(dedup)})"


def explain_movie_match(
    query: str,
    semantic_score: float,
    genres: list[str],
    tags: list[str],
    overview: str,
    tagline: str = "",
    rating_mean: float = 0.0,
    rating_count: int = 0,
    personalized_boost: float = 0.0,
) -> tuple[str, list[str]]:
    """Build a concise, grounded 'Why this matches' string and structured signal chips."""
    chips: list[str] = []
    parts: list[str] = []

    text_blob = " ".join([overview or "", tagline or "", " ".join(tags), " ".join(genres)])
    matched_terms = _collect_matched_terms(query, text_blob, tags, genres)

    # 1. Semantic strength label (honest framing of cosine similarity)
    if semantic_score >= 0.55:
        chips.append("Strong semantic match")
    elif semantic_score >= 0.40:
        chips.append("Close thematic match")
    else:
        chips.append("Related mood match")

    # 2. Grounded term / genre / tag matches
    matched_genres = [g for g in genres if g.lower() in {m.lower() for m in matched_terms}]
    matched_tags = [t for t in tags if t.lower() in {m.lower() for m in matched_terms}]

    if matched_terms:
        formatted = ", ".join(matched_terms[:3])
        parts.append(f"Shares themes of {formatted}")
        for t in matched_terms[:2]:
            chips.append(t)
    elif genres:
        g_str = " / ".join(genres[:2])
        parts.append(f"Its {g_str.lower()} tone aligns semantically with your prompt")

    if matched_tags and len(parts) < 2:
        parts.append(f"tagged \"{matched_tags[0]}\" by viewers")
    elif tags and not matched_terms:
        parts.append(f"noted for {', '.join(tags[:2])}")

    if matched_genres and matched_genres[0] not in chips:
        chips.append(matched_genres[0])

    # 3. Grounded snippet mention when overview exists
    if not overview:
        parts.append("matched from title, genres, and metadata (no TMDB overview available)")

    # 4. Community rating signal (only if actually rated)
    if rating_count >= 25 and rating_mean >= 4.0:
        chips.append(f"Rated {rating_mean:.1f}/5")
    if personalized_boost > 0.015:
        parts.append("boosted by your liked items")
        chips.append("Personalized")

    if not parts:
        explanation = f"Semantic similarity ({semantic_score:.2f}) between your prompt and its description."
    else:
        explanation = ". ".join(p[:1].upper() + p[1:] if i == 0 else p for i, p in enumerate(parts)) + "."
        # Clean awkward ". tagged" joins
        explanation = explanation.replace(". tagged", ", tagged").replace(". noted", ", noted").replace(". boosted", ", boosted")

    return explanation, chips[:4]


def explain_music_match(
    query: str,
    semantic_score: float,
    tags: list[str],
    description: str,
    artist: str = "",
    interaction_count: int = 0,
    personalized_boost: float = 0.0,
) -> tuple[str, list[str]]:
    """Build a concise, grounded explanation for a music recommendation."""
    chips: list[str] = []
    parts: list[str] = []

    text_blob = " ".join([description or "", " ".join(tags), artist or ""])
    matched_terms = _collect_matched_terms(query, text_blob, tags, [])

    if semantic_score >= 0.52:
        chips.append("Strong semantic match")
    elif semantic_score >= 0.38:
        chips.append("Close mood match")
    else:
        chips.append("Related vibe")

    matched_tags = [t for t in tags if t.lower() in {m.lower() for m in matched_terms}]
    if matched_tags:
        parts.append(f"Tagged {', '.join(matched_tags[:3])} on Last.fm")
        for t in matched_tags[:2]:
            chips.append(t)
    elif matched_terms:
        parts.append(f"Matches themes of {', '.join(matched_terms[:3])} in its song story and tags")
        for t in matched_terms[:2]:
            chips.append(t)
    elif tags:
        parts.append(f"Its {', '.join(tags[:2])} vibe aligns with your prompt")
        chips.append(tags[0])
    else:
        parts.append("Semantically closest song description to your prompt")

    if not description:
        parts.append("matched from artist, title, and Last.fm tags")

    if interaction_count >= 500:
        chips.append("Listener favourite")
    if personalized_boost > 0.015:
        parts.append("boosted by your liked tracks")
        chips.append("Personalized")

    explanation = ", ".join(parts) + "."
    return explanation[0].upper() + explanation[1:], chips[:4]


def explain_similar_match(
    source_title: str,
    shared_genres: list[str],
    shared_tags: list[str],
    semantic_score: float,
) -> tuple[str, list[str]]:
    chips: list[str] = [f"{int(round(semantic_score * 100))}% close"]
    parts = [f"Close in tone and story to {source_title}"]
    if shared_genres:
        parts.append(f"shares {', '.join(shared_genres[:2])}")
        chips.extend(shared_genres[:2])
    if shared_tags:
        parts.append(f"similar themes ({', '.join(shared_tags[:2])})")
        chips.extend(shared_tags[:1])
    return ", ".join(parts) + ".", chips[:4]


def suggest_refinements(query: str, max_score: float, result_count: int) -> list[str]:
    """Offer helpful query refinements when results are weak or broad."""
    query = _normalize_rain_aliases(query)
    q_len = len((query or "").split())
    suggestions: list[str] = []
    if result_count == 0 or max_score < 0.36:
        suggestions.extend([
            "A rainy evening with someone you miss",
            "Something peaceful but melancholic",
            "Nostalgia and childhood memories",
            "Movies about ambition and self-discovery",
        ])
    elif q_len <= 2:
        q = query.strip()
        suggestions.extend([
            f"{q} with a bittersweet ending",
            f"late-night {q} mood",
            f"hopeful {q} stories",
        ])
    return suggestions[:4]
