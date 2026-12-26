"""Lightweight SQLite persistence for MoodMuse.

Stores:
- User interactions (like, save, dismiss) per item (movie/music)
- Search history with counts & filters
- Cached artwork & extra metadata (TMDB posters/details, iTunes album art)
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DB_PATH


class MoodMuseDB:
    """Thread-safe SQLite store for user state and artwork caching."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_type TEXT NOT NULL CHECK(item_type IN ('movie', 'music')),
                    item_id INTEGER NOT NULL,
                    action TEXT NOT NULL CHECK(action IN ('like', 'save', 'dismiss')),
                    created_at TEXT NOT NULL,
                    UNIQUE(item_type, item_id, action)
                );

                CREATE INDEX IF NOT EXISTS idx_interactions_action
                    ON interactions(item_type, action);

                CREATE TABLE IF NOT EXISTS search_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'all',
                    filters_json TEXT NOT NULL DEFAULT '{}',
                    result_count INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_history_created
                    ON search_history(created_at DESC);

                CREATE TABLE IF NOT EXISTS artwork_cache (
                    item_type TEXT NOT NULL,
                    item_id INTEGER NOT NULL,
                    poster_url TEXT,
                    backdrop_url TEXT,
                    preview_url TEXT,
                    external_url TEXT,
                    extra_json TEXT NOT NULL DEFAULT '{}',
                    source TEXT NOT NULL DEFAULT '',
                    fetched_at TEXT NOT NULL,
                    PRIMARY KEY(item_type, item_id)
                );
                """
            )
            conn.commit()

    # ── User Interactions ────────────────────────────────────────────────

    def set_interaction(self, item_type: str, item_id: int, action: str) -> dict[str, Any]:
        """Record a user interaction. Dismiss clears like/save; like/save clear dismiss."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            if action == "dismiss":
                conn.execute(
                    "DELETE FROM interactions WHERE item_type=? AND item_id=? AND action IN ('like', 'save')",
                    (item_type, int(item_id)),
                )
            else:
                conn.execute(
                    "DELETE FROM interactions WHERE item_type=? AND item_id=? AND action='dismiss'",
                    (item_type, int(item_id)),
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO interactions(item_type, item_id, action, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (item_type, int(item_id), action, now),
            )
            conn.commit()
        return {"item_type": item_type, "item_id": int(item_id), "action": action, "created_at": now}

    def remove_interaction(self, item_type: str, item_id: int, action: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM interactions WHERE item_type=? AND item_id=? AND action=?",
                (item_type, int(item_id), action),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_interactions(
        self, action: str | None = None, item_type: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if action:
            clauses.append("action = ?")
            params.append(action)
        if item_type:
            clauses.append("item_type = ?")
            params.append(item_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT item_type, item_id, action, created_at FROM interactions {where} ORDER BY created_at DESC"
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_interaction_map(self, item_type: str) -> dict[int, set[str]]:
        """Return {item_id: {'like', 'save', ...}} for a modality."""
        result: dict[int, set[str]] = {}
        for row in self.get_interactions(item_type=item_type):
            result.setdefault(int(row["item_id"]), set()).add(row["action"])
        return result

    def get_profile_ids(self, item_type: str) -> tuple[list[int], list[int]]:
        """Return (positive_ids [like/save], dismissed_ids) for personalization."""
        pos: set[int] = set()
        neg: set[int] = set()
        for row in self.get_interactions(item_type=item_type):
            if row["action"] in ("like", "save"):
                pos.add(int(row["item_id"]))
            elif row["action"] == "dismiss":
                neg.add(int(row["item_id"]))
        return sorted(pos), sorted(neg)

    # ── Search History ───────────────────────────────────────────────────

    def add_search(
        self,
        query: str,
        mode: str = "all",
        filters: dict[str, Any] | None = None,
        result_count: int = 0,
        latency_ms: float = 0.0,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO search_history(query, mode, filters_json, result_count, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    query.strip(),
                    mode,
                    json.dumps(filters or {}),
                    int(result_count),
                    round(float(latency_ms), 2),
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_search_history(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, query, mode, filters_json, result_count, latency_ms, created_at
                FROM search_history
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["filters"] = json.loads(d.pop("filters_json"))
            except json.JSONDecodeError:
                d["filters"] = {}
            out.append(d)
        return out

    def delete_search(self, history_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM search_history WHERE id=?", (int(history_id),))
            conn.commit()
            return cur.rowcount > 0

    def clear_search_history(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM search_history")
            conn.commit()
            return cur.rowcount

    # ── Artwork / Metadata Cache ─────────────────────────────────────────

    def get_artwork_bulk(self, item_type: str, item_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not item_ids:
            return {}
        placeholders = ",".join("?" for _ in item_ids)
        sql = f"""
            SELECT item_id, poster_url, backdrop_url, preview_url, external_url, extra_json, source, fetched_at
            FROM artwork_cache
            WHERE item_type = ? AND item_id IN ({placeholders})
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, [item_type, *[int(i) for i in item_ids]]).fetchall()
        out: dict[int, dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            try:
                d["extra"] = json.loads(d.pop("extra_json"))
            except json.JSONDecodeError:
                d["extra"] = {}
            out[int(d["item_id"])] = d
        return out

    def set_artwork(
        self,
        item_type: str,
        item_id: int,
        poster_url: str | None = None,
        backdrop_url: str | None = None,
        preview_url: str | None = None,
        external_url: str | None = None,
        extra: dict[str, Any] | None = None,
        source: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO artwork_cache(
                    item_type, item_id, poster_url, backdrop_url, preview_url,
                    external_url, extra_json, source, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_type,
                    int(item_id),
                    poster_url,
                    backdrop_url,
                    preview_url,
                    external_url,
                    json.dumps(extra or {}),
                    source,
                    now,
                ),
            )
            conn.commit()
