"""Build a compact read-only SQLite recipe catalog with precomputed TF-IDF weights.

Runs locally against the raw All-Recipes CSV and TSV review files so the
deployed Flask web app stays lightweight and self-contained.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def normalize_ingredients(raw_value: str | None) -> list[str]:
    """Parse an ingredients_list Python-list string into unique lowercase names."""
    if not raw_value:
        return []
    text = raw_value.strip()
    if not text:
        return []

    parsed: list[str]
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, (list, tuple, set)):
            parsed = [str(item) for item in obj]
        else:
            parsed = [str(obj)]
    except (ValueError, SyntaxError):
        parsed = [part for part in text.strip("[]").split(",")]

    seen: set[str] = set()
    cleaned: list[str] = []
    for item in parsed:
        name = " ".join(item.strip().strip("'\"").lower().split())
        if name and name not in seen:
            seen.add(name)
            cleaned.append(name)
    return cleaned


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    s = value.strip()
    if not s or s.upper() == "NULL":
        return None
    try:
        num = float(s)
    except ValueError:
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _parse_int(value: str | None) -> int | None:
    num = _parse_float(value)
    if num is None:
        return None
    return int(round(num))


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    s = value.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


def _aggregate_reviews(reviews_csv: Path) -> dict[str, tuple[int, float]]:
    """Stream TSV reviews and return {recipe_id: (count, rating_sum)}."""
    counts: dict[str, int] = {}
    sums: dict[str, float] = {}
    if not reviews_csv.is_file():
        return {}

    with reviews_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if not header:
            return {}
        try:
            recipe_idx = header.index("recipe_id")
            rating_idx = header.index("rating")
        except ValueError:
            recipe_idx, rating_idx = 1, 3

        for row in reader:
            if len(row) <= max(recipe_idx, rating_idx):
                continue
            rid = row[recipe_idx].strip()
            if not rid:
                continue
            rating = _parse_float(row[rating_idx])
            counts[rid] = counts.get(rid, 0) + 1
            if rating is not None and 1.0 <= rating <= 5.0:
                sums[rid] = sums.get(rid, 0.0) + rating

    return {rid: (cnt, sums.get(rid, 0.0)) for rid, cnt in counts.items()}


def build_catalog(
    recipes_csv: Path,
    reviews_csv: Path,
    output_db: Path,
    limit: int = 5000,
) -> dict[str, int]:
    """Build SQLite catalog database and return summary statistics."""
    review_stats = _aggregate_reviews(reviews_csv)

    candidates: list[tuple[tuple, dict]] = []
    seen_recipe_urls: set[str] = set()
    used_ids: set[int] = set()
    fallback_id = 1

    with recipes_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            recipe_url = (row.get("recipe_id") or "").strip()
            name = _clean_text(row.get("recipe_name"))
            directions = _clean_text(row.get("recipe_directions"))
            ingredients = normalize_ingredients(row.get("ingredients_list"))

            if not recipe_url or not name or not directions or not ingredients:
                continue
            if recipe_url in seen_recipe_urls:
                continue
            seen_recipe_urls.add(recipe_url)

            raw_idx = _parse_int(row.get(""))
            if raw_idx is not None and raw_idx > 0 and raw_idx not in used_ids:
                int_id = raw_idx
            else:
                while fallback_id in used_ids:
                    fallback_id += 1
                int_id = fallback_id
                fallback_id += 1
            used_ids.add(int_id)

            kcal = _parse_float(row.get("kcal"))
            protein = _parse_float(row.get("protein"))
            carbs = _parse_float(row.get("carbohydrates"))
            fat = _parse_float(row.get("fat"))
            duration = _parse_float(row.get("duration"))
            prep_steps = _parse_int(row.get("preperation_steps") or row.get("preparation_steps"))
            servings = _parse_float(row.get("servings"))
            csv_avg_rating = _parse_float(row.get("avg_rating"))

            rev_count, rev_sum = review_stats.get(recipe_url, (0, 0.0))
            if rev_count > 0 and rev_sum > 0:
                avg_rating = round(rev_sum / rev_count, 4)
            else:
                avg_rating = csv_avg_rating

            has_full_nutrition = int(
                kcal is not None and protein is not None and carbs is not None and fat is not None
            )
            has_duration = int(duration is not None and duration > 0)

            rank_key = (
                has_full_nutrition,
                has_duration,
                rev_count,
                avg_rating if avg_rating is not None else 0.0,
                -int_id,
            )

            candidates.append(
                (
                    rank_key,
                    {
                        "id": int_id,
                        "recipe_id": recipe_url,
                        "name": name,
                        "description": _clean_text(row.get("recipe_description")),
                        "category": _clean_text(row.get("recipe_category_name")) or "Recipes",
                        "kcal": kcal,
                        "protein": protein,
                        "carbs": carbs,
                        "fat": fat,
                        "duration": duration,
                        "prep_steps": prep_steps,
                        "servings": servings,
                        "avg_rating": avg_rating,
                        "review_count": rev_count,
                        "directions": directions,
                        "ingredients": ingredients,
                    },
                )
            )

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = [entry for _, entry in candidates[:limit]]

    # Compute document frequency and smooth IDF across selected recipes
    n_docs = len(selected)
    df_counter: Counter[str] = Counter()
    for recipe in selected:
        for ing in recipe["ingredients"]:
            df_counter[ing] += 1

    idf_map: dict[str, float] = {
        ing: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        for ing, df in df_counter.items()
    }

    output_db.parent.mkdir(parents=True, exist_ok=True)
    if output_db.exists():
        output_db.unlink()

    with sqlite3.connect(output_db) as conn:
        conn.executescript(
            """
            CREATE TABLE recipes (
                id INTEGER PRIMARY KEY,
                recipe_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                kcal REAL,
                protein REAL,
                carbs REAL,
                fat REAL,
                duration REAL,
                prep_steps INTEGER,
                servings REAL,
                avg_rating REAL,
                review_count INTEGER NOT NULL DEFAULT 0,
                directions TEXT NOT NULL,
                ingredients_json TEXT NOT NULL
            );

            CREATE TABLE ingredients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                df INTEGER NOT NULL,
                idf REAL NOT NULL
            );

            CREATE TABLE recipe_ingredients (
                recipe_id INTEGER NOT NULL,
                ingredient_id INTEGER NOT NULL,
                tfidf REAL NOT NULL,
                PRIMARY KEY (recipe_id, ingredient_id),
                FOREIGN KEY (recipe_id) REFERENCES recipes(id),
                FOREIGN KEY (ingredient_id) REFERENCES ingredients(id)
            );
            """
        )

        ing_id_map: dict[str, int] = {}
        for ing, df in sorted(df_counter.items()):
            cur = conn.execute(
                "INSERT INTO ingredients (name, df, idf) VALUES (?, ?, ?)",
                (ing, df, idf_map[ing]),
            )
            ing_id_map[ing] = int(cur.lastrowid)

        recipe_rows = []
        ri_rows = []
        for recipe in selected:
            recipe_rows.append(
                (
                    recipe["id"],
                    recipe["recipe_id"],
                    recipe["name"],
                    recipe["description"],
                    recipe["category"],
                    recipe["kcal"],
                    recipe["protein"],
                    recipe["carbs"],
                    recipe["fat"],
                    recipe["duration"],
                    recipe["prep_steps"],
                    recipe["servings"],
                    recipe["avg_rating"],
                    recipe["review_count"],
                    recipe["directions"],
                    json.dumps(recipe["ingredients"], ensure_ascii=False),
                )
            )
            ings = recipe["ingredients"]
            raw_weights = [(ing_id_map[ing], idf_map[ing]) for ing in ings]
            norm = math.sqrt(sum(w * w for _, w in raw_weights)) or 1.0
            for ing_id, weight in raw_weights:
                ri_rows.append((recipe["id"], ing_id, weight / norm))

        conn.executemany(
            """
            INSERT INTO recipes (
                id, recipe_id, name, description, category,
                kcal, protein, carbs, fat, duration,
                prep_steps, servings, avg_rating, review_count,
                directions, ingredients_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            recipe_rows,
        )
        conn.executemany(
            "INSERT INTO recipe_ingredients (recipe_id, ingredient_id, tfidf) VALUES (?, ?, ?)",
            ri_rows,
        )

        conn.executescript(
            """
            CREATE INDEX idx_ingredients_name ON ingredients(name);
            CREATE INDEX idx_ri_ingredient ON recipe_ingredients(ingredient_id);
            CREATE INDEX idx_ri_recipe ON recipe_ingredients(recipe_id);
            """
        )
        conn.commit()
        conn.execute("VACUUM")

    return {
        "recipes": n_docs,
        "ingredients": len(ing_id_map),
        "size_bytes": output_db.stat().st_size,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build SQLite recipe catalog from All-Recipes CSV/TSV.")
    parser.add_argument("--recipes-csv", type=Path, default=base_dir.parent / "data" / "all_recipe.csv")
    parser.add_argument("--reviews-csv", type=Path, default=base_dir.parent / "data" / "all_recipe_reviews.csv")
    parser.add_argument("--output-db", type=Path, default=base_dir / "catalog" / "recipes.db")
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()

    stats = build_catalog(args.recipes_csv, args.reviews_csv, args.output_db, limit=args.limit)
    size_mb = stats["size_bytes"] / (1024 * 1024)
    print(
        f"Built catalog at {args.output_db}: "
        f"{stats['recipes']} recipes, {stats['ingredients']} ingredients, {size_mb:.2f} MB"
    )


if __name__ == "__main__":
    main()
