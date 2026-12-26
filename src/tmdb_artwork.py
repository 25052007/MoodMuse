"""Legitimate artwork & metadata lookup with SQLite caching.

- Movies: TMDB v3 API using the backend-only TMDB_READ_ACCESS_TOKEN (.env).
  Returns official TMDB image URLs (https://image.tmdb.org/t/p/w500/...).
- Music: iTunes Search API (public, no key required) for album artwork and
  30-second official audio preview URLs.
- All results are cached in SQLite so repeated lookups are instant and polite.
- Missing images or offline states are handled gracefully with None (frontend
  renders a bespoke pastel artwork card). Nothing is ever fabricated.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

from src.config import (
    TMDB_BACKDROP_BASE,
    TMDB_IMAGE_BASE,
    TMDB_READ_ACCESS_TOKEN,
)
from src.database import MoodMuseDB

logger = logging.getLogger(__name__)


class ArtworkService:
    """Lazy, cached artwork fetcher for movies (TMDB) and music (iTunes)."""

    def __init__(self, db: MoodMuseDB, enable_network: bool = True) -> None:
        self.db = db
        self.enable_network = enable_network
        self._local = threading.local()
        self._executor = ThreadPoolExecutor(max_workers=6)

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            s = requests.Session()
            self._local.session = s
        return self._local.session

    # ── Movies (TMDB) ────────────────────────────────────────────────────

    def _fetch_tmdb_movie(self, movie_id: int, tmdb_id: int) -> dict[str, Any]:
        if not self.enable_network or not TMDB_READ_ACCESS_TOKEN or not tmdb_id:
            return {"poster_url": None, "backdrop_url": None, "extra": {}, "source": "unavailable"}
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"
        headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {TMDB_READ_ACCESS_TOKEN}",
        }
        try:
            resp = self._session().get(url, headers=headers, timeout=4.0)
            if resp.status_code == 200:
                data = resp.json()
                poster_path = data.get("poster_path")
                backdrop_path = data.get("backdrop_path")
                poster_url = f"{TMDB_IMAGE_BASE}{poster_path}" if poster_path else None
                backdrop_url = f"{TMDB_BACKDROP_BASE}{backdrop_path}" if backdrop_path else None
                extra = {
                    "runtime": data.get("runtime"),
                    "release_date": data.get("release_date"),
                    "tmdb_vote_average": data.get("vote_average"),
                    "tmdb_vote_count": data.get("vote_count"),
                }
                external_url = f"https://www.themoviedb.org/movie/{int(tmdb_id)}"
                self.db.set_artwork(
                    item_type="movie",
                    item_id=movie_id,
                    poster_url=poster_url,
                    backdrop_url=backdrop_url,
                    external_url=external_url,
                    extra=extra,
                    source="tmdb",
                )
                return {
                    "poster_url": poster_url,
                    "backdrop_url": backdrop_url,
                    "external_url": external_url,
                    "extra": extra,
                    "source": "tmdb",
                }
            if resp.status_code == 404:
                self.db.set_artwork(item_type="movie", item_id=movie_id, source="tmdb_not_found")
                return {"poster_url": None, "backdrop_url": None, "extra": {}, "source": "tmdb_not_found"}
        except requests.RequestException as exc:
            logger.debug("TMDB artwork lookup failed for tmdbId=%s: %s", tmdb_id, exc)
        return {"poster_url": None, "backdrop_url": None, "extra": {}, "source": "error"}

    def enrich_movies(self, items: list[dict[str, Any]], fetch_missing: bool = True) -> list[dict[str, Any]]:
        if not items:
            return items
        ids = [int(it["id"]) for it in items]
        cached = self.db.get_artwork_bulk("movie", ids)
        missing = [
            it for it in items
            if int(it["id"]) not in cached and it.get("tmdb_id")
        ]
        if fetch_missing and self.enable_network and TMDB_READ_ACCESS_TOKEN and missing:
            # Cap live lookups per request so search latency stays crisp
            to_fetch = missing[:12]
            futures = {
                int(it["id"]): self._executor.submit(
                    self._fetch_tmdb_movie, int(it["id"]), int(it["tmdb_id"])
                )
                for it in to_fetch
            }
            for mid, fut in futures.items():
                try:
                    cached[mid] = fut.result(timeout=4.5)
                except Exception:
                    pass

        for it in items:
            art = cached.get(int(it["id"])) or {}
            it["poster_url"] = art.get("poster_url")
            it["backdrop_url"] = art.get("backdrop_url")
            if art.get("external_url"):
                it["external_url"] = art["external_url"]
            extra = art.get("extra") or {}
            if extra.get("runtime"):
                it["runtime"] = extra["runtime"]
            if extra.get("release_date"):
                it["release_date"] = extra["release_date"]
            if extra.get("tmdb_vote_average"):
                it["tmdb_vote_average"] = round(float(extra["tmdb_vote_average"]), 1)
        return items

    # ── Music (iTunes Search API — legitimate album art & previews) ──────

    def _fetch_itunes_track(self, music_id: int, title: str, artist: str) -> dict[str, Any]:
        if not self.enable_network or not title:
            return {"poster_url": None, "preview_url": None, "extra": {}, "source": "unavailable"}
        term = f"{title} {artist}".strip()
        try:
            resp = self._session().get(
                "https://itunes.apple.com/search",
                params={"term": term, "entity": "song", "limit": 1},
                timeout=3.5,
            )
            if resp.status_code == 200:
                results = resp.json().get("results") or []
                if results:
                    hit = results[0]
                    art_100 = hit.get("artworkUrl100") or ""
                    poster_url = art_100.replace("100x100bb", "500x500bb") if art_100 else None
                    preview_url = hit.get("previewUrl")
                    external_url = hit.get("trackViewUrl")
                    extra = {
                        "album": hit.get("collectionName"),
                        "release_date": (hit.get("releaseDate") or "")[:10] or None,
                        "itunes_genre": hit.get("primaryGenreName"),
                    }
                    self.db.set_artwork(
                        item_type="music",
                        item_id=music_id,
                        poster_url=poster_url,
                        preview_url=preview_url,
                        external_url=external_url,
                        extra=extra,
                        source="itunes",
                    )
                    return {
                        "poster_url": poster_url,
                        "preview_url": preview_url,
                        "external_url": external_url,
                        "extra": extra,
                        "source": "itunes",
                    }
                self.db.set_artwork(item_type="music", item_id=music_id, source="itunes_not_found")
                return {"poster_url": None, "preview_url": None, "extra": {}, "source": "itunes_not_found"}
        except requests.RequestException as exc:
            logger.debug("iTunes artwork lookup failed for '%s': %s", term, exc)
        return {"poster_url": None, "preview_url": None, "extra": {}, "source": "error"}

    def enrich_music(self, items: list[dict[str, Any]], fetch_missing: bool = True) -> list[dict[str, Any]]:
        if not items:
            return items
        ids = [int(it["id"]) for it in items]
        cached = self.db.get_artwork_bulk("music", ids)
        missing = [it for it in items if int(it["id"]) not in cached]
        if fetch_missing and self.enable_network and missing:
            to_fetch = missing[:10]
            futures = {
                int(it["id"]): self._executor.submit(
                    self._fetch_itunes_track,
                    int(it["id"]),
                    str(it.get("title", "")),
                    str(it.get("artist", "")),
                )
                for it in to_fetch
            }
            for mid, fut in futures.items():
                try:
                    cached[mid] = fut.result(timeout=4.0)
                except Exception:
                    pass

        for it in items:
            art = cached.get(int(it["id"])) or {}
            it["poster_url"] = art.get("poster_url")
            it["preview_url"] = art.get("preview_url")
            if art.get("external_url"):
                it["external_url"] = art["external_url"]
            extra = art.get("extra") or {}
            if extra.get("album"):
                it["album"] = extra["album"]
            if extra.get("release_date"):
                it["release_date"] = extra["release_date"]
        return items
