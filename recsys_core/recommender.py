"""Content-based TF-IDF food recommender with Lab-compatible BaseRecommender API."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

# Scoring and diversity constants (documented for tuning & oral defense)
BAYESIAN_PRIOR_WEIGHT = 10.0
DEFAULT_GLOBAL_RATING = 4.3
MMR_LAMBDA = 0.85  # 0.85 relevance vs 0.15 diversity penalty
MMR_CANDIDATE_POOL_MULTIPLIER = 4
MMR_MIN_CANDIDATE_POOL = 40
PROFILE_PREDICT_SCALE = 1.2


@dataclass(frozen=True)
class _UserState:
    user_seen: dict[int, set[int]]
    user_ratings: dict[int, dict[int, float]]
    user_profiles: dict[int, dict[str, float]]


@dataclass
class Recommendation:
    recipe_id: int
    score: float
    predicted_rating: float
    matched_ingredients: list[str]
    reasons: list[str]
    recipe: dict[str, Any]


def _dot(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(weight * vec_b[term] for term, weight in vec_a.items() if term in vec_b)


def _normalize(vec: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm <= 0.0:
        return {}
    return {k: v / norm for k, v in vec.items()}


class ContentBasedRecommender:
    """TF-IDF ingredient recommender with personalization, context filters, and MMR diversity.

    Implements the course Lab-Framework contract (`fit`, `predict`, `recommend`)
    alongside `recommend_with_context` for the Flask web UI.
    """

    def __init__(
        self,
        recipes_meta: dict[int, dict[str, Any]],
        recipe_vectors: dict[int, dict[str, float]],
        ingredient_idf: dict[str, float],
    ) -> None:
        self.recipes_meta = recipes_meta
        self.recipe_vectors = recipe_vectors
        self.ingredient_idf = ingredient_idf

        ratings = [
            float(m["avg_rating"])
            for m in recipes_meta.values()
            if m.get("avg_rating") is not None
        ]
        self.global_mean = (sum(ratings) / len(ratings)) if ratings else DEFAULT_GLOBAL_RATING

        self._bayesian_rating: dict[int, float] = {}
        self._quality_prior: dict[int, float] = {}
        for rid, meta in recipes_meta.items():
            avg = meta.get("avg_rating")
            cnt = int(meta.get("review_count") or 0)
            avg_val = float(avg) if avg is not None else self.global_mean
            bayes = (BAYESIAN_PRIOR_WEIGHT * self.global_mean + cnt * avg_val) / (
                BAYESIAN_PRIOR_WEIGHT + cnt
            )
            self._bayesian_rating[rid] = bayes
            self._quality_prior[rid] = max(0.0, min(1.0, (bayes - 1.0) / 4.0))

        self._state = _UserState(user_seen={}, user_ratings={}, user_profiles={})

    def fit(self, interactions: Iterable[Any], items: Any = None) -> ContentBasedRecommender:
        """Fit user taste profiles from (user_id, item_id, rating) interactions atomically."""
        user_seen: dict[int, set[int]] = {}
        user_ratings: dict[int, dict[int, float]] = {}

        for row in interactions:
            if isinstance(row, dict):
                uid = int(row["user_id"])
                iid = int(row["item_id"])
                rating = float(row["rating"])
            else:
                uid = int(row[0])
                iid = int(row[1])
                rating = float(row[2])
            user_seen.setdefault(uid, set()).add(iid)
            user_ratings.setdefault(uid, {})[iid] = rating

        user_profiles = {
            uid: self._build_user_profile(rated, favorites=None)
            for uid, rated in user_ratings.items()
        }
        self._state = _UserState(
            user_seen=user_seen,
            user_ratings=user_ratings,
            user_profiles=user_profiles,
        )
        return self

    def _build_user_profile(
        self,
        rated: dict[int, float],
        favorites: set[int] | None,
    ) -> dict[str, float]:
        accum: dict[str, float] = {}
        for rid, rating in rated.items():
            vec = self.recipe_vectors.get(rid)
            if not vec:
                continue
            if rating >= 4.0:
                weight = rating - 3.0  # 4 -> +1.0, 5 -> +2.0
            elif rating <= 2.0:
                weight = -0.5 * (3.0 - rating)  # 2 -> -0.5, 1 -> -1.0
            else:
                continue
            for ing, val in vec.items():
                accum[ing] = accum.get(ing, 0.0) + weight * val

        if favorites:
            for rid in favorites:
                vec = self.recipe_vectors.get(rid)
                if not vec:
                    continue
                for ing, val in vec.items():
                    accum[ing] = accum.get(ing, 0.0) + 1.5 * val

        return _normalize(accum)

    def _get_effective_profile(
        self,
        state: _UserState,
        user_id: int | None,
        favorites: set[int] | None = None,
    ) -> dict[str, float]:
        if user_id is None:
            return {}
        if not favorites:
            return state.user_profiles.get(user_id, {})
        rated = state.user_ratings.get(user_id, {})
        return self._build_user_profile(rated, favorites=favorites)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating on [1.0, 5.0] scale for Lab-Framework MAE/RMSE compatibility."""
        state = self._state
        prior = self._bayesian_rating.get(item_id, self.global_mean)
        profile = state.user_profiles.get(user_id)
        vec = self.recipe_vectors.get(item_id)
        if not profile or not vec:
            return max(1.0, min(5.0, float(prior)))
        sim = _dot(profile, vec)
        estimate = prior + PROFILE_PREDICT_SCALE * sim
        return max(1.0, min(5.0, float(estimate)))

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        """Return up to k unseen item IDs (strict Lab-Framework BaseRecommender contract)."""
        state = self._state
        seen = state.user_seen.get(user_id, set())
        profile = state.user_profiles.get(user_id, {})

        scored: list[tuple[float, int]] = []
        for rid in self.recipes_meta:
            if rid in seen:
                continue
            prior = self._quality_prior[rid]
            if profile:
                sim = max(0.0, _dot(profile, self.recipe_vectors.get(rid, {})))
                score = 0.70 * sim + 0.30 * prior
            else:
                score = prior
            scored.append((score, rid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [rid for _, rid in scored[: max(0, int(k))]]

    def _build_query_vector(self, ingredients: list[str] | None) -> tuple[dict[str, float], list[str]]:
        if not ingredients:
            return {}, []
        tokens = [
            " ".join(tok.strip().lower().split())
            for tok in ingredients
            if tok and tok.strip()
        ]
        if not tokens:
            return {}, []

        matched_terms: dict[str, float] = {}
        for tok in tokens:
            if tok in self.ingredient_idf:
                matched_terms[tok] = self.ingredient_idf[tok]
                continue
            # Substring fallback (e.g. "broccoli" matches "broccoli floret")
            sub_matches = [
                (ing, idf)
                for ing, idf in self.ingredient_idf.items()
                if tok in ing
            ]
            # Prefer shorter/more specific matches and cap expansion per token
            sub_matches.sort(key=lambda pair: (len(pair[0]), -pair[1]))
            for ing, idf in sub_matches[:15]:
                matched_terms[ing] = max(matched_terms.get(ing, 0.0), idf)

        return _normalize(matched_terms), tokens

    def _mmr_rerank(
        self,
        scored: list[tuple[float, int, float, float]],
        k: int,
    ) -> list[tuple[float, int, float, float]]:
        if len(scored) <= 1 or k <= 1:
            return scored[:k]

        pool_size = min(len(scored), max(k * MMR_CANDIDATE_POOL_MULTIPLIER, MMR_MIN_CANDIDATE_POOL))
        pool = list(scored[:pool_size])
        selected: list[tuple[float, int, float, float]] = [pool.pop(0)]

        while pool and len(selected) < k:
            best_idx = 0
            best_mmr = -1e9
            for idx, cand in enumerate(pool):
                cand_vec = self.recipe_vectors.get(cand[1], {})
                max_sim = max(
                    (_dot(cand_vec, self.recipe_vectors.get(sel[1], {})) for sel in selected),
                    default=0.0,
                )
                mmr_score = MMR_LAMBDA * cand[0] - (1.0 - MMR_LAMBDA) * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            selected.append(pool.pop(best_idx))

        return selected

    def recommend_with_context(
        self,
        user_id: int | None = None,
        ingredients: list[str] | None = None,
        max_duration: float | None = None,
        max_kcal: float | None = None,
        min_protein: float | None = None,
        favorites: set[int] | None = None,
        hide_disliked: bool = False,
        k: int = 12,
    ) -> list[Recommendation]:
        """Context-aware recommendations with hard filters, diversity, and German explanations."""
        state = self._state
        query_vec, query_tokens = self._build_query_vector(ingredients)
        profile = self._get_effective_profile(state, user_id, favorites=favorites)
        disliked = (
            {rid for rid, r in state.user_ratings.get(user_id, {}).items() if r <= 2.0}
            if (user_id is not None and hide_disliked)
            else set()
        )

        has_query = bool(query_vec)
        has_profile = bool(profile)

        scored: list[tuple[float, int, float, float]] = []
        for rid, meta in self.recipes_meta.items():
            if rid in disliked:
                continue
            if max_duration is not None:
                dur = meta.get("duration")
                if dur is None or float(dur) > max_duration:
                    continue
            if max_kcal is not None:
                kcal = meta.get("kcal")
                if kcal is None or float(kcal) > max_kcal:
                    continue
            if min_protein is not None:
                prot = meta.get("protein")
                if prot is None or float(prot) < min_protein:
                    continue

            vec = self.recipe_vectors.get(rid, {})
            q_sim = _dot(query_vec, vec) if has_query else 0.0
            p_sim = _dot(profile, vec) if has_profile else 0.0
            prior = self._quality_prior[rid]

            if has_query and has_profile:
                score = 0.55 * q_sim + 0.30 * max(0.0, p_sim) + 0.15 * prior
            elif has_query:
                score = 0.75 * q_sim + 0.25 * prior
            elif has_profile:
                score = 0.70 * max(0.0, p_sim) + 0.30 * prior
            else:
                score = prior

            if p_sim < 0:
                score = max(0.0, score + 0.15 * p_sim)

            scored.append((score, rid, q_sim, p_sim))

        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = self._mmr_rerank(scored, k=max(1, int(k)))

        recommendations: list[Recommendation] = []
        for score, rid, q_sim, p_sim in selected:
            meta = self.recipes_meta[rid]
            matched = [
                ing
                for ing in meta.get("ingredients", [])
                if any(tok in ing for tok in query_tokens)
            ] if query_tokens else []

            reasons: list[str] = []
            if matched:
                preview = ", ".join(matched[:3])
                if len(matched) == 1:
                    reasons.append(f"Passt zu deiner Zutat: {preview}")
                else:
                    reasons.append(f"Passt zu {len(matched)} deiner Zutaten: {preview}")
            if has_profile and p_sim >= 0.12:
                reasons.append("Passt zu deinem Geschmacksprofil")
            if meta.get("duration") is not None and float(meta["duration"]) <= 30.0:
                reasons.append(f"Schnell fertig ({int(round(float(meta['duration'])))} Min.)")
            if meta.get("protein") is not None and float(meta["protein"]) >= 25.0:
                reasons.append(f"Proteinreich ({int(round(float(meta['protein'])))} g)")
            if not reasons:
                cnt = int(meta.get("review_count") or 0)
                if cnt > 0 and meta.get("avg_rating") is not None:
                    reasons.append(f"Beliebt ({float(meta['avg_rating']):.1f} ★ aus {cnt} Reviews)")
                else:
                    reasons.append("Gut bewertete Empfehlung")

            pred_rating = self.predict(user_id, rid) if user_id is not None else self._bayesian_rating[rid]
            recommendations.append(
                Recommendation(
                    recipe_id=rid,
                    score=round(float(score), 4),
                    predicted_rating=round(float(pred_rating), 2),
                    matched_ingredients=matched,
                    reasons=reasons[:3],
                    recipe=meta,
                )
            )

        return recommendations

    def similar_recipes(self, recipe_id: int, k: int = 6) -> list[Recommendation]:
        """Find top-k recipes with highest TF-IDF cosine similarity to recipe_id."""
        target_vec = self.recipe_vectors.get(recipe_id)
        if not target_vec:
            return []

        scored: list[tuple[float, int]] = []
        for rid, vec in self.recipe_vectors.items():
            if rid == recipe_id:
                continue
            sim = _dot(target_vec, vec)
            if sim > 0.0:
                scored.append((sim, rid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[Recommendation] = []
        target_ings = set(self.recipes_meta.get(recipe_id, {}).get("ingredients", []))
        for sim, rid in scored[: max(1, int(k))]:
            meta = self.recipes_meta[rid]
            overlap = [ing for ing in meta.get("ingredients", []) if ing in target_ings]
            reasons = (
                [f"{len(overlap)} gemeinsame Zutaten: {', '.join(overlap[:3])}"]
                if overlap
                else ["Ähnliches Zutatenprofil"]
            )
            results.append(
                Recommendation(
                    recipe_id=rid,
                    score=round(float(sim), 4),
                    predicted_rating=round(float(self._bayesian_rating[rid]), 2),
                    matched_ingredients=overlap,
                    reasons=reasons,
                    recipe=meta,
                )
            )
        return results

    def user_top_ingredients(
        self,
        user_id: int,
        favorites: set[int] | None = None,
        limit: int = 8,
    ) -> list[str]:
        """Return top positively weighted ingredients from the user's learned taste profile."""
        state = self._state
        profile = self._get_effective_profile(state, user_id, favorites=favorites)
        positive = [(w, ing) for ing, w in profile.items() if w > 0.0]
        positive.sort(key=lambda pair: (-pair[0], pair[1]))
        return [ing for _, ing in positive[: max(1, int(limit))]]
