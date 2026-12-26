"""Curated discovery collection definitions for MoodMuse.

Every collection's items are dynamically retrieved from the real MovieLens+TMDB
and KGRec-Music FAISS vector indexes at runtime using these semantic mood queries
and metadata filters — never hardcoded item lists.
"""

from __future__ import annotations

DISCOVERY_COLLECTIONS: list[dict] = [
    {
        "slug": "rainy-day-cinema",
        "title": "Rainy Day Cinema",
        "subtitle": "Slow-burning, atmospheric stories made for overcast afternoons and window seats.",
        "query": "a rainy evening quiet atmosphere longing memories soft drama",
        "accent": "sky",
        "emoji": "🌧️",
        "movie_genres": ["Drama", "Romance"],
        "music_tags": ["rain", "melancholy", "chill", "ambient", "indie", "sad"],
    },
    {
        "slug": "midnight-melancholy",
        "title": "Midnight Melancholy",
        "subtitle": "Tender, bittersweet films and late-night tracks for when the house goes quiet.",
        "query": "peaceful but melancholic lonely night heartbreak quiet solitude bittersweet",
        "accent": "lavender",
        "emoji": "🌙",
        "movie_genres": [],
        "music_tags": ["sad", "melancholic", "night", "lonely", "slow", "ballad"],
    },
    {
        "slug": "coming-of-age",
        "title": "Coming-of-Age Stories",
        "subtitle": "Growing up, first heartbreaks, friendship, and figuring out who you want to be.",
        "query": "coming of age nostalgia childhood memories youth growing up friendship self discovery",
        "accent": "peach",
        "emoji": "🚲",
        "movie_genres": ["Drama", "Comedy"],
        "music_tags": ["nostalgia", "indie", "youth", "summer", "acoustic"],
    },
    {
        "slug": "ambition-and-becoming",
        "title": "Ambition & Becoming",
        "subtitle": "Driven dreamers, creative breakthroughs, and the cost of chasing something great.",
        "query": "ambition determination chasing dreams passion creative struggle self discovery",
        "accent": "butter",
        "emoji": "✨",
        "movie_genres": ["Drama"],
        "music_tags": ["inspiring", "uplifting", "motivational", "epic", "empowering"],
    },
    {
        "slug": "soft-romance",
        "title": "Falling in Love",
        "subtitle": "Warm, tender stories about longing, stolen glances, and unexpected connection.",
        "query": "the feeling of falling in love tender romance warm connection soulful longing",
        "accent": "coral",
        "emoji": "💌",
        "movie_genres": ["Romance"],
        "music_tags": ["love", "romantic", "sweet", "ballad", "soul"],
    },
    {
        "slug": "dreamlike-and-surreal",
        "title": "Dreamlike & Surreal",
        "subtitle": "Hypnotic worlds, bent realities, and atmospheric journeys beyond the ordinary.",
        "query": "dreamlike surreal poetic mysterious atmospheric mind bending magical realism",
        "accent": "lavender",
        "emoji": "🌀",
        "movie_genres": ["Fantasy", "Mystery", "Sci-Fi", "Drama"],
        "music_tags": ["dream", "psychedelic", "ambient", "ethereal", "atmospheric"],
    },
    {
        "slug": "sunlit-comfort",
        "title": "Sunlit Comfort",
        "subtitle": "Gentle, feel-good warmth for resetting your mood and exhaling slowly.",
        "query": "heartwarming joyful cozy comforting friendship sunny feel good warmth",
        "accent": "butter",
        "emoji": "☀️",
        "movie_genres": ["Comedy", "Animation", "Drama"],
        "music_tags": ["happy", "feel good", "sunny", "summer", "cheerful", "folk"],
    },
    {
        "slug": "neon-noir-and-secrets",
        "title": "Shadow & Suspense",
        "subtitle": "Moody mysteries, hidden truths, and taut psychological tension after dark.",
        "query": "dark psychological mystery suspense neo noir secrets obsession tension",
        "accent": "sky",
        "emoji": "🕵️",
        "movie_genres": ["Thriller", "Mystery", "Crime", "Film-Noir"],
        "music_tags": ["dark", "moody", "trip-hop", "mysterious", "noir"],
    },
]


def get_collection_by_slug(slug: str) -> dict | None:
    for c in DISCOVERY_COLLECTIONS:
        if c["slug"] == slug:
            return c
    return None
