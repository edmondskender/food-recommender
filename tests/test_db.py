import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recsys_core.db import CatalogStore, UserStore, resolve_data_dir

ROOT = Path(__file__).resolve().parent.parent
CATALOG_DB = ROOT / "catalog" / "recipes.db"


class TestDatabaseLayer(unittest.TestCase):
    def test_resolve_data_dir_prefers_env_var(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom_data"
            with mock.patch.dict(os.environ, {"RECSYS_DATA_DIR": str(target)}):
                resolved = resolve_data_dir(ROOT)
            self.assertEqual(resolved, target)
            self.assertTrue(resolved.is_dir())

    def test_resolve_data_dir_falls_back_to_base_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            env = dict(os.environ)
            env.pop("RECSYS_DATA_DIR", None)
            with mock.patch.dict(os.environ, env, clear=True):
                resolved = resolve_data_dir(base)
            self.assertEqual(resolved, base / "data")
            self.assertTrue(resolved.is_dir())

    def test_user_store_lifecycle_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "app.db"
            store = UserStore(db_path)

            user = store.get_or_create_user("Edmond")
            same = store.get_or_create_user("Edmond")
            self.assertEqual(user["id"], same["id"])
            self.assertEqual(user["username"], "Edmond")

            store.upsert_rating(user["id"], 101, 4.0)
            store.upsert_rating(user["id"], 101, 5.0)
            self.assertEqual(store.get_user_ratings(user["id"]), {101: 5.0})

            fav_on = store.toggle_favorite(user["id"], 101)
            self.assertTrue(fav_on)
            self.assertEqual(store.get_user_favorites(user["id"]), {101})
            fav_off = store.toggle_favorite(user["id"], 101)
            self.assertFalse(fav_off)
            self.assertEqual(store.get_user_favorites(user["id"]), set())

            store.log_interaction(user["id"], 101, "view", {"source": "index"})
            events = store.get_recent_interactions(user["id"], limit=5)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_type"], "view")
            self.assertEqual(events[0]["context"], {"source": "index"})

            # Re-open from disk to verify persistence
            reopened = UserStore(db_path)
            self.assertEqual(reopened.get_user_ratings(user["id"]), {101: 5.0})

    def test_invalid_rating_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = UserStore(Path(tmp) / "app.db")
            user = store.get_or_create_user("Gast")
            for bad in (0, -1, 5.5, 6, float("nan"), "not-a-number", 10**400):
                with self.assertRaises(ValueError):
                    store.upsert_rating(user["id"], 42, bad)
            self.assertEqual(store.get_user_ratings(user["id"]), {})

    def test_concurrent_toggle_favorite_does_not_raise_integrity_error(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            store = UserStore(Path(tmp) / "app.db")
            user = store.get_or_create_user("Gast")
            errors: list[Exception] = []

            def worker():
                try:
                    for _ in range(15):
                        store.toggle_favorite(user["id"], 101)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])

    def test_catalog_store_reads_prebuilt_db(self):
        catalog = CatalogStore(CATALOG_DB)
        self.assertEqual(catalog.recipe_count(), 5000)

        meta = catalog.get_all_recipes_meta()
        self.assertEqual(len(meta), 5000)
        first_id = next(iter(meta))

        recipe = catalog.get_recipe(first_id)
        self.assertIsNotNone(recipe)
        self.assertTrue(len(recipe["ingredients"]) > 0)
        self.assertTrue(len(recipe["directions_steps"]) > 0)

        matches = catalog.search_ingredients("chick", limit=5)
        self.assertTrue(len(matches) > 0)
        self.assertTrue(all("chick" in m for m in matches))

        vectors = catalog.get_all_recipe_vectors()
        self.assertIn(first_id, vectors)
        self.assertTrue(len(vectors[first_id]) > 0)
