# Pantry & Weeknight Food Recommender

Web application for the course **Recommender Systems (73110, WS 26/27, University of Regensburg)** based on the All-Recipes dataset.

## Overview

The assistant helps users decide what to cook on weeknights or while grocery shopping by matching available pantry ingredients, cooking time limits, nutrition targets (`kcal`, protein), and a learned personal taste profile — with transparent explanations and diversity reranking to avoid monotonous top-N lists.

## Architecture

![System Architecture](docs/architecture.svg)

- **Catalog database:** Prebuilt, compact SQLite database (`catalog/recipes.db`, read-only in the repo) containing 5,000 complete, well-reviewed recipes and precomputed L2-normalized TF-IDF ingredient weights.
- **User database:** Persistent SQLite database under `RECSYS_DATA_DIR/app.db` (outside the Git repository) storing user profiles, ratings, favorites, and interaction logs.
- **Recommender:** Content-based TF-IDF cosine similarity with a Bayesian quality prior (cold-start), user taste profile, hard context filters, and MMR-inspired diversity reranking. Interface-compatible (`fit`, `predict`, `recommend`) with the course Lab-Framework for offline evaluation in Stage 2.

## Local Setup & Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The application then runs locally at `http://127.0.0.1:5000`.

### Rebuild the catalog (local only, requires raw datasets)

```bash
python scripts/build_catalog.py \
  --recipes-csv ../data/all_recipe.csv \
  --reviews-csv ../data/all_recipe_reviews.csv \
  --output-db catalog/recipes.db \
  --limit 5000
```

### Run tests

```bash
python -m unittest discover -s tests -v
```

## University Server Deployment

- Entry point: `from app import app` in `app.py` (WSGI-compatible, `debug=False` on import).
- All links, static assets, and API calls use `url_for(...)` and work automatically under `/groupN/`.
- Persistent user state is stored under `RECSYS_DATA_DIR` (local fallback: `./data/app.db`).
- No external APIs, no external CDNs (fonts are self-hosted in `static/fonts/`), no heavy ML dependencies (`requirements.txt` contains only `Flask`).
