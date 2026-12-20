# Requirements Sketch: Pantry & Weeknight Food Recommender

**Course:** Recommender Systems (73110, WS 26/27, University of Regensburg)  
**Author:** Edmond (Solo Project)

## 1. Context & Problem Statement

On busy weeknights or while grocery shopping, people frequently face the same question: *"What can I cook today using the ingredients I already have at home — fitting my available time, nutrition goals, and personal taste?"* Standard recipe portals support keyword search, but rarely combine pantry availability with nutrition and time constraints, personal feedback learning, and diversity in the top results.

## 2. Target Audience & Core Use Cases

1. **Situational Pantry Cold-Start:** Users enter ingredients they have on hand (e.g., chicken, broccoli, garlic) and immediately receive relevant recipes — even without prior ratings.
2. **Context & Nutrition Filters:** Optional hard constraints for maximum cooking time (minutes), maximum calories (`kcal`), and minimum protein (g).
3. **Personalization & Feedback Loop:** Users rate recipes on a 1–5 star scale and save favorites. The system updates a personal taste profile and optionally hides poorly rated recipes.
4. **Diversity & Explainability:** MMR-inspired diversity reranking prevents near-duplicate recipes from dominating the top positions. Every recommendation displays clear reasons (*"Matches 3 of your ingredients"*, *"Matches your taste profile"*).

## 3. Data & Persistence

- **Recipe & review data:** All-Recipes dataset (`all_recipe.csv` with ingredients, nutrition, duration, preparation steps; `all_recipe_reviews.csv` with user reviews).
- **Persistence (SQLite):** Clean separation between a compact, read-only recipe catalog committed to the repository (`catalog/recipes.db`) and a persistent user database (`RECSYS_DATA_DIR/app.db`) for profiles, ratings, favorites, and interaction logs (`search`, `view`, `rate`, `favorite`).

## 4. Roadmap (Stage 1 → Stage 2)

- **Stage 1 (Deployment MVP, December 2026):** Production-ready Flask web application with a content-based TF-IDF recommender, context filters, SQLite persistence, and a Lab-Framework-compatible recommender interface (`fit`, `predict`, `recommend`).
- **Stage 2 (Oral Defense, April 2027):** Extension to a hybrid recommender combining Collaborative Filtering trained on the review dataset with systematic offline evaluation (`NDCG@10`, `Recall@10`, `RMSE`) against course baselines (`TopPopular`, `UserKNN`, `FunkSVD`).
