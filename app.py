"""Flask web application for the Feierabend- & Kuehlschrank-Food-Recommender."""

from __future__ import annotations

import logging
import math
import os
import platform
import secrets
import threading
from importlib.metadata import version
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, redirect, render_template, request, session, url_for

from recsys_core.db import CatalogStore, UserStore, resolve_data_dir
from recsys_core.recommender import ContentBasedRecommender

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CATALOG_PATH = BASE_DIR / "catalog" / "recipes.db"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_or_create_secret_key(data_dir: Path) -> str:
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    key_file = data_dir / ".secret_key"
    if key_file.is_file():
        existing = key_file.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    generated = secrets.token_hex(32)
    try:
        key_file.write_text(generated, encoding="utf-8")
    except OSError:
        logger.warning("Could not persist .secret_key in %s; using ephemeral key.", data_dir)
    return generated


def _parse_positive_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
    except (ValueError, OverflowError):
        return None
    return val if math.isfinite(val) and val > 0 else None


def _parse_ingredients_param(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [" ".join(part.strip().lower().split()) for part in raw.split(",") if part.strip()]


def create_app(
    catalog_path: Path | None = None,
    data_dir: Path | None = None,
) -> Flask:
    resolved_catalog = Path(catalog_path).resolve() if catalog_path else DEFAULT_CATALOG_PATH
    resolved_data_dir = Path(data_dir).resolve() if data_dir else resolve_data_dir(BASE_DIR)
    resolved_data_dir.mkdir(parents=True, exist_ok=True)

    flask_app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    flask_app.secret_key = _load_or_create_secret_key(resolved_data_dir)

    catalog = CatalogStore(resolved_catalog)
    user_store = UserStore(resolved_data_dir / "app.db")

    recipes_meta = catalog.get_all_recipes_meta()
    recipe_vectors = catalog.get_all_recipe_vectors()
    ingredient_idf = catalog.get_ingredient_idf()
    recommender = ContentBasedRecommender(recipes_meta, recipe_vectors, ingredient_idf)
    recommender.fit(user_store.get_all_ratings())
    fit_lock = threading.Lock()

    flask_app.extensions["catalog"] = catalog
    flask_app.extensions["user_store"] = user_store
    flask_app.extensions["recommender"] = recommender

    def _current_user() -> dict[str, Any]:
        uid = session.get("user_id")
        if uid is not None:
            user = user_store.get_user(int(uid))
            if user is not None:
                return user
        guest = user_store.get_or_create_user("Gast")
        session["user_id"] = guest["id"]
        return guest

    @flask_app.context_processor
    def inject_globals() -> dict[str, Any]:
        user = _current_user()
        return {
            "current_user": user,
            "all_users": user_store.list_users(),
            "recipe_total": len(recipes_meta),
        }

    @flask_app.get("/")
    def index():
        user = _current_user()
        raw_ingredients = request.args.get("ingredients", "").strip()
        ingredients = _parse_ingredients_param(raw_ingredients)
        max_duration = _parse_positive_float(request.args.get("max_duration"))
        max_kcal = _parse_positive_float(request.args.get("max_kcal"))
        min_protein = _parse_positive_float(request.args.get("min_protein"))
        hide_disliked = request.args.get("hide_disliked") == "1"

        favorites = user_store.get_user_favorites(user["id"])
        user_ratings = user_store.get_user_ratings(user["id"])

        if ingredients or max_duration or max_kcal or min_protein:
            user_store.log_interaction(
                user["id"],
                None,
                "search",
                {
                    "ingredients": ingredients,
                    "max_duration": max_duration,
                    "max_kcal": max_kcal,
                    "min_protein": min_protein,
                },
            )

        recs = recommender.recommend_with_context(
            user_id=user["id"],
            ingredients=ingredients,
            max_duration=max_duration,
            max_kcal=max_kcal,
            min_protein=min_protein,
            favorites=favorites,
            hide_disliked=hide_disliked,
            k=12,
        )

        quick_ingredients = catalog.search_ingredients("", limit=10)
        return render_template(
            "index.html",
            recommendations=recs,
            raw_ingredients=raw_ingredients,
            selected_ingredients=ingredients,
            max_duration=max_duration,
            max_kcal=max_kcal,
            min_protein=min_protein,
            hide_disliked=hide_disliked,
            favorites=favorites,
            user_ratings=user_ratings,
            quick_ingredients=quick_ingredients,
        )

    @flask_app.get("/recipe/<int:recipe_id>")
    def recipe_detail(recipe_id: int):
        recipe = catalog.get_recipe(recipe_id)
        if recipe is None:
            abort(404)
        user = _current_user()
        user_store.log_interaction(user["id"], recipe_id, "view", {"name": recipe["name"]})

        user_ratings = user_store.get_user_ratings(user["id"])
        favorites = user_store.get_user_favorites(user["id"])
        matched_tokens = _parse_ingredients_param(request.args.get("ingredients"))
        similar = recommender.similar_recipes(recipe_id, k=6)

        return render_template(
            "recipe.html",
            recipe=recipe,
            user_rating=user_ratings.get(recipe_id),
            is_favorite=recipe_id in favorites,
            matched_tokens=matched_tokens,
            similar_recipes=similar,
            favorites=favorites,
        )

    @flask_app.get("/profile")
    def profile():
        user = _current_user()
        user_ratings = user_store.get_user_ratings(user["id"])
        favorites = user_store.get_user_favorites(user["id"])
        top_ingredients = recommender.user_top_ingredients(user["id"], favorites=favorites, limit=10)
        interactions = user_store.get_recent_interactions(user["id"], limit=20)

        rated_items = [
            {"recipe": recipes_meta[rid], "rating": rating}
            for rid, rating in user_ratings.items()
            if rid in recipes_meta
        ]
        favorite_items = [recipes_meta[rid] for rid in favorites if rid in recipes_meta]

        return render_template(
            "profile.html",
            rated_items=rated_items,
            favorite_items=favorite_items,
            top_ingredients=top_ingredients,
            interactions=interactions,
            recipes_meta=recipes_meta,
        )

    @flask_app.post("/user/switch")
    def switch_user():
        username = (request.form.get("username") or "").strip()
        user = user_store.get_or_create_user(username or "Gast")
        session["user_id"] = user["id"]
        next_target = request.form.get("next") or "index"
        if next_target == "profile":
            return redirect(url_for("profile"))
        return redirect(url_for("index"))

    @flask_app.post("/api/rate")
    def api_rate():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON object"}), 400
        raw_rid = payload.get("recipe_id")
        raw_rating = payload.get("rating")
        try:
            recipe_id = int(raw_rid)
        except (TypeError, ValueError, OverflowError):
            return jsonify({"error": "Invalid recipe_id"}), 400

        if recipe_id not in recipes_meta:
            return jsonify({"error": "Recipe not found"}), 404

        user = _current_user()
        try:
            user_store.upsert_rating(user["id"], recipe_id, raw_rating)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        rating_val = float(raw_rating)
        user_store.log_interaction(user["id"], recipe_id, "rate", {"rating": rating_val})
        with fit_lock:
            recommender.fit(user_store.get_all_ratings())
        return jsonify({"status": "ok", "recipe_id": recipe_id, "rating": rating_val})

    @flask_app.post("/api/favorite")
    def api_favorite():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON object"}), 400
        try:
            recipe_id = int(payload.get("recipe_id"))
        except (TypeError, ValueError, OverflowError):
            return jsonify({"error": "Invalid recipe_id"}), 400

        if recipe_id not in recipes_meta:
            return jsonify({"error": "Recipe not found"}), 404

        user = _current_user()
        favorited = user_store.toggle_favorite(user["id"], recipe_id)
        user_store.log_interaction(user["id"], recipe_id, "favorite", {"favorited": favorited})
        return jsonify({"status": "ok", "recipe_id": recipe_id, "favorited": favorited})

    @flask_app.get("/api/ingredients")
    def api_ingredients():
        q = request.args.get("q", "")
        matches = catalog.search_ingredients(q, limit=12)
        return jsonify({"ingredients": matches})

    @flask_app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "framework": "Flask",
                "python": platform.python_version(),
                "flask": version("flask"),
                "recipes": len(recipes_meta),
            }
        )

    return flask_app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
