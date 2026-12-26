"""FastAPI backend for MoodMuse — Find what you feel.

Exposes semantic & hybrid search for movies and music, similar-item discovery,
shared-embedding cross-modal exploration, data-derived discovery collections,
persistent user interactions & search history (SQLite), and health/status metrics.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.recommender import MoodMuseEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("moodmuse.api")

engine: MoodMuseEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Starting MoodMuse engine...")
    engine = MoodMuseEngine(enable_artwork_network=True, load_model=True)
    logger.info("MoodMuse engine ready.")
    yield
    logger.info("Shutting down MoodMuse backend.")


app = FastAPI(
    title="MoodMuse API",
    description="Semantic multimedia recommendation engine — Find what you feel.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_engine() -> MoodMuseEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine is still initializing.")
    return engine


# ── Pydantic Request Models ──────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    top_k: int = Field(default=12, ge=1, le=40)
    mode: Literal["hybrid", "semantic"] = "hybrid"
    personalized: bool = False
    mood_expand: bool = True
    genres: list[str] = Field(default_factory=list)
    music_tags: list[str] = Field(default_factory=list)
    min_year: int | None = Field(default=None, ge=1880, le=2030)
    max_year: int | None = Field(default=None, ge=1880, le=2030)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    language: str | None = None
    sort_by: Literal["relevance", "semantic", "rating", "newest", "oldest", "popular"] = "relevance"
    record_history: bool = True


class InteractionRequest(BaseModel):
    item_type: Literal["movie", "music"]
    item_id: int = Field(..., ge=0)
    action: Literal["like", "save", "dismiss"]


# ── Health & Status ──────────────────────────────────────────────────────

@app.get("/api/health")
def health() -> dict[str, Any]:
    return get_engine().get_status()


@app.get("/api/facets")
def facets() -> dict[str, Any]:
    status = get_engine().get_status()
    return {
        "genres": status["genres"],
        "languages": status["languages"],
        "year_bounds": status["year_bounds"],
        "music_tags": status["music_tags"],
    }


# ── Search Endpoints ─────────────────────────────────────────────────────

@app.post("/api/search")
def search_all(req: SearchRequest) -> dict[str, Any]:
    eng = get_engine()
    if req.min_year is not None and req.max_year is not None and req.min_year > req.max_year:
        raise HTTPException(status_code=400, detail="min_year cannot be greater than max_year.")

    movies_res = eng.search_movies(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        personalized=req.personalized,
        genres=req.genres or None,
        min_year=req.min_year,
        max_year=req.max_year,
        min_rating=req.min_rating,
        language=req.language,
        sort_by=req.sort_by,
        mood_expand=req.mood_expand,
    )
    music_sort = req.sort_by if req.sort_by in ("relevance", "semantic", "popular") else "relevance"
    music_res = eng.search_music(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        personalized=req.personalized,
        tags_filter=req.music_tags or None,
        sort_by=music_sort,
        mood_expand=req.mood_expand,
    )
    total_results = len(movies_res["items"]) + len(music_res["items"])
    total_latency = round(movies_res["latency_ms"] + music_res["latency_ms"], 2)

    if req.record_history:
        eng.db.add_search(
            query=req.query,
            mode=req.mode,
            filters={
                "genres": req.genres,
                "music_tags": req.music_tags,
                "min_year": req.min_year,
                "max_year": req.max_year,
                "min_rating": req.min_rating,
                "language": req.language,
                "sort_by": req.sort_by,
                "personalized": req.personalized,
            },
            result_count=total_results,
            latency_ms=total_latency,
        )

    suggestions = list(dict.fromkeys([*movies_res["suggestions"], *music_res["suggestions"]]))[:4]
    return {
        "query": req.query,
        "expanded_query": movies_res["expanded_query"],
        "mode": req.mode,
        "personalized": req.personalized,
        "personalized_active": movies_res["personalized_active"] or music_res["personalized_active"],
        "movies": movies_res["items"],
        "music": music_res["items"],
        "music_available": music_res.get("available", True),
        "music_message": music_res.get("message"),
        "counts": {
            "movies": len(movies_res["items"]),
            "music": len(music_res["items"]),
            "movie_candidates": movies_res["total_candidates"],
            "music_candidates": music_res["total_candidates"],
        },
        "latency_ms": {
            "movies": movies_res["latency_ms"],
            "music": music_res["latency_ms"],
            "total": total_latency,
        },
        "suggestions": suggestions,
    }


@app.post("/api/search/movies")
def search_movies(req: SearchRequest) -> dict[str, Any]:
    eng = get_engine()
    if req.min_year is not None and req.max_year is not None and req.min_year > req.max_year:
        raise HTTPException(status_code=400, detail="min_year cannot be greater than max_year.")
    res = eng.search_movies(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        personalized=req.personalized,
        genres=req.genres or None,
        min_year=req.min_year,
        max_year=req.max_year,
        min_rating=req.min_rating,
        language=req.language,
        sort_by=req.sort_by,
        mood_expand=req.mood_expand,
    )
    if req.record_history:
        eng.db.add_search(req.query, "movies", {"genres": req.genres}, len(res["items"]), res["latency_ms"])
    return {"query": req.query, "mode": req.mode, **res}


@app.post("/api/search/music")
def search_music(req: SearchRequest) -> dict[str, Any]:
    eng = get_engine()
    music_sort = req.sort_by if req.sort_by in ("relevance", "semantic", "popular") else "relevance"
    res = eng.search_music(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        personalized=req.personalized,
        tags_filter=req.music_tags or None,
        sort_by=music_sort,
        mood_expand=req.mood_expand,
    )
    if req.record_history:
        eng.db.add_search(req.query, "music", {"music_tags": req.music_tags}, len(res["items"]), res["latency_ms"])
    return {"query": req.query, "mode": req.mode, **res}


# ── Item Details, Similar & Cross-Modal ──────────────────────────────────

@app.get("/api/items/{item_type}/{item_id}")
def get_item(item_type: Literal["movie", "music"], item_id: int) -> dict[str, Any]:
    item = get_engine().get_item(item_type, item_id, fetch_artwork=True)
    if item is None:
        raise HTTPException(status_code=404, detail=f"{item_type.title()} {item_id} not found.")
    return item


@app.get("/api/similar/{item_type}/{item_id}")
def similar_items(
    item_type: Literal["movie", "music"],
    item_id: int,
    top_k: int = Query(default=8, ge=1, le=24),
) -> dict[str, Any]:
    res = get_engine().find_similar(item_type, item_id, top_k=top_k, fetch_artwork=True)
    if res is None:
        raise HTTPException(status_code=404, detail=f"{item_type.title()} {item_id} not found.")
    return res


@app.get("/api/cross-modal/{item_type}/{item_id}")
def cross_modal(
    item_type: Literal["movie", "music"],
    item_id: int,
    top_k: int = Query(default=8, ge=1, le=24),
) -> dict[str, Any]:
    res = get_engine().cross_modal_discover(item_type, item_id, top_k=top_k, fetch_artwork=True)
    if res is None:
        raise HTTPException(status_code=404, detail=f"{item_type.title()} {item_id} not found.")
    return res


# ── Discovery Collections ────────────────────────────────────────────────

@app.get("/api/collections")
def list_collections() -> dict[str, Any]:
    return {"collections": get_engine().list_collections()}


@app.get("/api/collections/{slug}")
def get_collection(slug: str, limit: int = Query(default=8, ge=1, le=20)) -> dict[str, Any]:
    col = get_engine().get_collection(slug, limit=limit, fetch_artwork=True)
    if col is None:
        raise HTTPException(status_code=404, detail=f"Collection '{slug}' not found.")
    return col


# ── User Interactions & Saved Library ────────────────────────────────────

@app.post("/api/interactions")
def create_interaction(req: InteractionRequest) -> dict[str, Any]:
    eng = get_engine()
    if eng.get_item(req.item_type, req.item_id, fetch_artwork=False) is None:
        raise HTTPException(status_code=404, detail=f"{req.item_type.title()} {req.item_id} not found.")
    saved = eng.db.set_interaction(req.item_type, req.item_id, req.action)
    item = eng.get_item(req.item_type, req.item_id, fetch_artwork=False)
    return {**saved, "user_actions": item["user_actions"] if item else [req.action]}


@app.delete("/api/interactions/{item_type}/{item_id}/{action}")
def delete_interaction(
    item_type: Literal["movie", "music"],
    item_id: int,
    action: Literal["like", "save", "dismiss"],
) -> dict[str, Any]:
    eng = get_engine()
    removed = eng.db.remove_interaction(item_type, item_id, action)
    item = eng.get_item(item_type, item_id, fetch_artwork=False)
    return {"removed": removed, "user_actions": item["user_actions"] if item else []}


@app.get("/api/library")
def get_library(action: Literal["like", "save", "dismiss"] | None = None) -> dict[str, Any]:
    eng = get_engine()
    items = eng.get_user_items(action=action, fetch_artwork=True)
    return {
        "items": items,
        "counts": {
            "like": len(eng.db.get_interactions(action="like")),
            "save": len(eng.db.get_interactions(action="save")),
            "dismiss": len(eng.db.get_interactions(action="dismiss")),
        },
    }


# ── Search History ───────────────────────────────────────────────────────

@app.get("/api/history")
def get_history(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
    return {"history": get_engine().db.get_search_history(limit=limit)}


@app.delete("/api/history/{history_id}")
def delete_history_item(history_id: int) -> dict[str, Any]:
    removed = get_engine().db.delete_search(history_id)
    if not removed:
        raise HTTPException(status_code=404, detail="History item not found.")
    return {"deleted": True, "id": history_id}


@app.delete("/api/history")
def clear_history() -> dict[str, Any]:
    count = get_engine().db.clear_search_history()
    return {"cleared": count}
