"""SQLite storage layer: read-only recipe catalog + persistent user state."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BR_SPLIT_RE = re.compile(r"<br\s*/?>|\r?\n", re.IGNORECASE)


def resolve_data_dir(base_dir: Path) -> Path:
    """Resolve persistent data directory from RECSYS_DATA_DIR or local fallback."""
    data_dir = Path(os.environ.get("RECSYS_DATA_DIR", str(base_dir / "data")))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_to_recipe(row: sqlite3.Row) -> dict[str, Any]:
    ingredients = json.loads(row["ingredients_json"]) if row["ingredients_json"] else []
    raw_dirs = row["directions"] or ""
    steps = [s.strip() for s in _BR_SPLIT_RE.split(raw_dirs) if s.strip()]
    return {
        "id": int(row["id"]),
        "recipe_id": row["recipe_id"],
        "name": row["name"],
        "description": row["description"],
        "category": row["category"],
        "kcal": row["kcal"],
        "protein": row["protein"],
        "carbs": row["carbs"],
        "fat": row["fat"],
        "duration": row["duration"],
        "prep_steps": row["prep_steps"],
        "servings": row["servings"],
        "avg_rating": row["avg_rating"],
        "review_count": int(row["review_count"] or 0),
        "directions": raw_dirs,
        "directions_steps": steps,
        "ingredients": ingredients,
    }


class CatalogStore:
    """Read-only access to the prebuilt SQLite recipe catalog."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def recipe_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM recipes").fetchone()[0])

    def get_recipe(self, recipe_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM recipes WHERE id = ?",
                (int(recipe_id),),
            ).fetchone()
            return _row_to_recipe(row) if row is not None else None

    def get_all_recipes_meta(self) -> dict[int, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM recipes").fetchall()
            return {int(row["id"]): _row_to_recipe(row) for row in rows}

    def get_all_recipe_vectors(self) -> dict[int, dict[str, float]]:
        vectors: dict[int, dict[str, float]] = {}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ri.recipe_id, i.name, ri.tfidf
                FROM recipe_ingredients ri
                JOIN ingredients i ON i.id = ri.ingredient_id
                """
            ).fetchall()
            for row in rows:
                rid = int(row["recipe_id"])
                vec = vectors.setdefault(rid, {})
                vec[row["name"]] = float(row["tfidf"])
        return vectors

    def get_ingredient_idf(self) -> dict[str, float]:
        with self._connect() as conn:
            rows = conn.execute("SELECT name, idf FROM ingredients").fetchall()
            return {row["name"]: float(row["idf"]) for row in rows}

    def search_ingredients(self, query: str, limit: int = 12) -> list[str]:
        q = (query or "").strip().lower()
        lim = max(1, min(int(limit), 50))
        with self._connect() as conn:
            if not q:
                rows = conn.execute(
                    "SELECT name FROM ingredients ORDER BY df DESC, name ASC LIMIT ?",
                    (lim,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT name
                    FROM ingredients
                    WHERE name LIKE ?
                    ORDER BY
                        CASE WHEN name LIKE ? THEN 0 ELSE 1 END,
                        df DESC,
                        name ASC
                    LIMIT ?
                    """,
                    (f"%{q}%", f"{q}%", lim),
                ).fetchall()
            return [row["name"] for row in rows]


class UserStore:
    """Persistent SQLite storage for users, ratings, favorites, and interaction logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ratings (
                    user_id INTEGER NOT NULL,
                    recipe_id INTEGER NOT NULL,
                    rating REAL NOT NULL CHECK(rating BETWEEN 1 AND 5),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, recipe_id),
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS favorites (
                    user_id INTEGER NOT NULL,
                    recipe_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, recipe_id),
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    recipe_id INTEGER,
                    event_type TEXT NOT NULL,
                    context_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );
                """
            )
            conn.commit()

    def get_or_create_user(self, username: str) -> dict[str, Any]:
        clean = " ".join((username or "").strip().split())
        if not clean:
            clean = "Gast"
        clean = clean[:40]
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO users (username, created_at) VALUES (?, ?)",
                (clean, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, username, created_at FROM users WHERE username = ?",
                (clean,),
            ).fetchone()
            return {"id": int(row["id"]), "username": row["username"], "created_at": row["created_at"]}

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, created_at FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            if row is None:
                return None
            return {"id": int(row["id"]), "username": row["username"], "created_at": row["created_at"]}

    def list_users(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, username, created_at FROM users ORDER BY username ASC").fetchall()
            return [{"id": int(r["id"]), "username": r["username"], "created_at": r["created_at"]} for r in rows]

    def upsert_rating(self, user_id: int, recipe_id: int, rating: float) -> None:
        try:
            value = float(rating)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Rating must be a number between 1 and 5.") from exc
        if math.isnan(value) or math.isinf(value) or not (1.0 <= value <= 5.0):
            raise ValueError("Rating must be between 1 and 5.")

        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ratings (user_id, recipe_id, rating, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, recipe_id)
                DO UPDATE SET rating = excluded.rating, updated_at = excluded.updated_at
                """,
                (int(user_id), int(recipe_id), value, now),
            )
            conn.commit()

    def get_user_ratings(self, user_id: int) -> dict[int, float]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT recipe_id, rating FROM ratings WHERE user_id = ? ORDER BY updated_at DESC",
                (int(user_id),),
            ).fetchall()
            return {int(r["recipe_id"]): float(r["rating"]) for r in rows}

    def get_all_ratings(self) -> list[tuple[int, int, float]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT user_id, recipe_id, rating FROM ratings").fetchall()
            return [(int(r["user_id"]), int(r["recipe_id"]), float(r["rating"])) for r in rows]

    def toggle_favorite(self, user_id: int, recipe_id: int) -> bool:
        now = _utc_now_iso()
        with self._write_lock:
            conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
            try:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT 1 FROM favorites WHERE user_id = ? AND recipe_id = ?",
                    (int(user_id), int(recipe_id)),
                ).fetchone()
                if existing is not None:
                    conn.execute(
                        "DELETE FROM favorites WHERE user_id = ? AND recipe_id = ?",
                        (int(user_id), int(recipe_id)),
                    )
                    conn.execute("COMMIT")
                    return False
                conn.execute(
                    "INSERT INTO favorites (user_id, recipe_id, created_at) VALUES (?, ?, ?)",
                    (int(user_id), int(recipe_id), now),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def get_user_favorites(self, user_id: int) -> set[int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT recipe_id FROM favorites WHERE user_id = ?",
                (int(user_id),),
            ).fetchall()
            return {int(r["recipe_id"]) for r in rows}

    def log_interaction(
        self,
        user_id: int | None,
        recipe_id: int | None,
        event_type: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now_iso()
        ctx_json = json.dumps(context, ensure_ascii=False) if context is not None else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interactions (user_id, recipe_id, event_type, context_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    int(user_id) if user_id is not None else None,
                    int(recipe_id) if recipe_id is not None else None,
                    str(event_type),
                    ctx_json,
                    now,
                ),
            )
            conn.commit()

    def get_recent_interactions(self, user_id: int, limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 100))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, recipe_id, event_type, context_json, created_at
                FROM interactions
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(user_id), lim),
            ).fetchall()
            result = []
            for r in rows:
                ctx = json.loads(r["context_json"]) if r["context_json"] else {}
                result.append(
                    {
                        "id": int(r["id"]),
                        "user_id": int(r["user_id"]) if r["user_id"] is not None else None,
                        "recipe_id": int(r["recipe_id"]) if r["recipe_id"] is not None else None,
                        "event_type": r["event_type"],
                        "context": ctx,
                        "created_at": r["created_at"],
                    }
                )
            return result
