import math
import unittest

from recsys_core.recommender import ContentBasedRecommender, Recommendation


def _make_sample_recommender() -> ContentBasedRecommender:
    recipes_meta = {
        101: {
            "id": 101,
            "name": "Cheddar Broccoli Bowl",
            "category": "Dinner",
            "kcal": 420.0,
            "protein": 26.0,
            "carbs": 20.0,
            "fat": 18.0,
            "duration": 25.0,
            "avg_rating": 4.7,
            "review_count": 40,
            "ingredients": ["broccoli floret", "cheddar cheese", "chicken breast", "garlic"],
        },
        102: {
            "id": 102,
            "name": "Chocolate Lava Cake",
            "category": "Dessert",
            "kcal": 680.0,
            "protein": 6.0,
            "carbs": 85.0,
            "fat": 34.0,
            "duration": 45.0,
            "avg_rating": 4.8,
            "review_count": 120,
            "ingredients": ["dark chocolate", "sugar", "butter", "flour"],
        },
        103: {
            "id": 103,
            "name": "Garlic Chicken Stir-Fry",
            "category": "Dinner",
            "kcal": 380.0,
            "protein": 34.0,
            "carbs": 18.0,
            "fat": 12.0,
            "duration": 20.0,
            "avg_rating": 4.5,
            "review_count": 25,
            "ingredients": ["chicken breast", "garlic", "soy sauce", "bell pepper"],
        },
        104: {
            "id": 104,
            "name": "Mystery Soup (Missing Nutrition)",
            "category": "Soup",
            "kcal": None,
            "protein": None,
            "carbs": None,
            "fat": None,
            "duration": None,
            "avg_rating": 4.2,
            "review_count": 10,
            "ingredients": ["carrot", "onion", "vegetable broth"],
        },
        105: {
            "id": 105,
            "name": "Broccoli Cheddar Bake A",
            "category": "Dinner",
            "kcal": 450.0,
            "protein": 24.0,
            "carbs": 22.0,
            "fat": 20.0,
            "duration": 30.0,
            "avg_rating": 4.65,
            "review_count": 35,
            "ingredients": ["broccoli floret", "cheddar cheese", "chicken breast", "garlic"],
        },
        106: {
            "id": 106,
            "name": "Broccoli Cheddar Bake B",
            "category": "Dinner",
            "kcal": 460.0,
            "protein": 23.0,
            "carbs": 24.0,
            "fat": 21.0,
            "duration": 30.0,
            "avg_rating": 4.6,
            "review_count": 30,
            "ingredients": ["broccoli floret", "cheddar cheese", "chicken breast", "garlic"],
        },
    }

    ingredient_idf = {
        "broccoli floret": 1.8,
        "cheddar cheese": 1.8,
        "chicken breast": 1.5,
        "garlic": 1.4,
        "dark chocolate": 2.3,
        "sugar": 2.3,
        "butter": 2.3,
        "flour": 2.3,
        "soy sauce": 2.3,
        "bell pepper": 2.3,
        "carrot": 2.3,
        "onion": 2.3,
        "vegetable broth": 2.3,
    }

    recipe_vectors: dict[int, dict[str, float]] = {}
    for rid, meta in recipes_meta.items():
        raw = {ing: ingredient_idf[ing] for ing in meta["ingredients"]}
        norm = math.sqrt(sum(v * v for v in raw.values()))
        recipe_vectors[rid] = {ing: w / norm for ing, w in raw.items()}

    return ContentBasedRecommender(recipes_meta, recipe_vectors, ingredient_idf)


class TestContentBasedRecommender(unittest.TestCase):
    def test_ingredient_query_ranks_matching_recipe_first(self):
        rec = _make_sample_recommender()
        results = rec.recommend_with_context(ingredients=["broccoli", "cheddar"], k=3)
        self.assertGreater(len(results), 0)
        self.assertIsInstance(results[0], Recommendation)
        self.assertIn(results[0].recipe_id, {101, 105, 106})
        self.assertTrue(len(results[0].matched_ingredients) >= 2)
        self.assertTrue(len(results[0].reasons) >= 1)

    def test_unknown_ingredients_fallback(self):
        rec = _make_sample_recommender()
        results = rec.recommend_with_context(ingredients=["einhornstaub", "", "   "], k=3)
        self.assertEqual(len(results), 3)
        # Cold-start prior should rank 102 (4.8 with 120 reviews) first
        self.assertEqual(results[0].recipe_id, 102)

    def test_filters_exclude_null_values_and_no_filter_handles_nulls(self):
        rec = _make_sample_recommender()
        all_results = rec.recommend_with_context(k=10)
        self.assertIn(104, {r.recipe_id for r in all_results})

        filtered_time = rec.recommend_with_context(max_duration=30, k=10)
        self.assertNotIn(104, {r.recipe_id for r in filtered_time})
        self.assertNotIn(102, {r.recipe_id for r in filtered_time})

        filtered_kcal = rec.recommend_with_context(max_kcal=500, min_protein=25, k=10)
        self.assertEqual({r.recipe_id for r in filtered_kcal}, {101, 103})

    def test_base_recommender_contract(self):
        rec = _make_sample_recommender()
        rec.fit([(1, 101, 5.0), (1, 102, 1.0)])
        top_ids = rec.recommend(1, k=3)
        self.assertIsInstance(top_ids, list)
        self.assertLessEqual(len(top_ids), 3)
        self.assertEqual(len(top_ids), len(set(top_ids)))
        self.assertNotIn(101, top_ids)
        self.assertNotIn(102, top_ids)

        pred = rec.predict(1, 103)
        self.assertIsInstance(pred, float)
        self.assertGreaterEqual(pred, 1.0)
        self.assertLessEqual(pred, 5.0)

    def test_personalization_boosts_similar_to_liked_and_damps_disliked(self):
        rec = _make_sample_recommender()
        rec.fit([(1, 101, 5.0), (1, 102, 1.0)])
        # Among unseen recipes, chicken/broccoli/garlic items should beat soup 104
        pred_chicken = rec.predict(1, 103)
        pred_soup = rec.predict(1, 104)
        self.assertGreater(pred_chicken, pred_soup)

    def test_diversity_reranking_spreads_near_duplicates(self):
        rec = _make_sample_recommender()
        # 101, 105, 106 have identical ingredient vectors; 102 has a high prior and distinct ingredients
        results = rec.recommend_with_context(ingredients=["broccoli", "cheddar", "chocolate"], k=3)
        top_ids = [r.recipe_id for r in results]
        # 102 should not be pushed out by all three identical broccoli dishes
        self.assertIn(102, top_ids)

    def test_similar_recipes_excludes_self(self):
        rec = _make_sample_recommender()
        sims = rec.similar_recipes(101, k=3)
        self.assertEqual(len(sims), 3)
        self.assertNotIn(101, [r.recipe_id for r in sims])
        self.assertIn(sims[0].recipe_id, {105, 106})

    def test_fit_swaps_state_atomically_for_thread_safety(self):
        rec = _make_sample_recommender()
        rec.fit([(1, 101, 5.0), (1, 102, 1.0)])
        mid_fit_results: list[list[int]] = []

        def slow_interactions():
            # While fit() is consuming new interactions, concurrent readers must still
            # observe the complete previous state (101 and 102 excluded for user 1).
            mid_fit_results.append(rec.recommend(1, k=5))
            yield (1, 101, 5.0)
            yield (1, 102, 1.0)
            yield (2, 103, 5.0)

        rec.fit(slow_interactions())
        self.assertEqual(len(mid_fit_results), 1)
        self.assertNotIn(101, mid_fit_results[0])
        self.assertNotIn(102, mid_fit_results[0])
