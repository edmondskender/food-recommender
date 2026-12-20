import os
import re
import tempfile
import unittest
from pathlib import Path

from app import app as wsgi_app
from app import create_app


class TestFlaskApp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.flask_app = create_app(data_dir=self.data_dir)
        self.flask_app.config["TESTING"] = True
        self.client = self.flask_app.test_client()
        self.valid_recipe_id = next(iter(self.flask_app.extensions["recommender"].recipes_meta))

    def tearDown(self):
        self._tmp.cleanup()

    def test_wsgi_import_and_debug_disabled(self):
        self.assertIsNotNone(wsgi_app)
        self.assertFalse(wsgi_app.debug)

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["framework"], "Flask")
        self.assertGreater(payload["recipes"], 0)

    def test_index_and_recipe_detail_and_404(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

        detail = self.client.get(f"/recipe/{self.valid_recipe_id}")
        self.assertEqual(detail.status_code, 200)

        missing = self.client.get("/recipe/999999999")
        self.assertEqual(missing.status_code, 404)

    def test_invalid_query_params_do_not_500(self):
        resp = self.client.get(
            "/?ingredients=einhornstaub,,,&max_kcal=abc&max_duration=-10&min_protein=xyz"
        )
        self.assertEqual(resp.status_code, 200)

    def test_api_rate_validation(self):
        for bad_payload in (
            {"recipe_id": self.valid_recipe_id, "rating": 0},
            {"recipe_id": self.valid_recipe_id, "rating": 6},
            {"recipe_id": self.valid_recipe_id, "rating": "abc"},
            {"rating": 4},
        ):
            resp = self.client.post("/api/rate", json=bad_payload)
            self.assertEqual(resp.status_code, 400, f"Expected 400 for {bad_payload}")

        not_found = self.client.post("/api/rate", json={"recipe_id": 999999999, "rating": 5})
        self.assertEqual(not_found.status_code, 404)

        ok = self.client.post("/api/rate", json={"recipe_id": self.valid_recipe_id, "rating": 5})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.get_json()["rating"], 5.0)

    def test_api_favorite_and_user_switch_and_profile(self):
        sw = self.client.post("/user/switch", data={"username": "Edmond"}, follow_redirects=False)
        self.assertEqual(sw.status_code, 302)

        fav = self.client.post("/api/favorite", json={"recipe_id": self.valid_recipe_id})
        self.assertEqual(fav.status_code, 200)
        self.assertTrue(fav.get_json()["favorited"])

        rate = self.client.post("/api/rate", json={"recipe_id": self.valid_recipe_id, "rating": 5})
        self.assertEqual(rate.status_code, 200)

        prof = self.client.get("/profile")
        self.assertEqual(prof.status_code, 200)
        html = prof.get_data(as_text=True)
        self.assertIn("Edmond", html)

        ing = self.client.get("/api/ingredients?q=chick")
        self.assertEqual(ing.status_code, 200)
        self.assertTrue(len(ing.get_json()["ingredients"]) > 0)

    def test_subpath_prefix_routing(self):
        resp = self.client.get("/", base_url="http://localhost/group42")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("/group42/", html)
        bad_root_attrs = re.findall(r'(?:href|src|action|data-[a-z-]+)="(/(?!group42/)[^"]*)"', html)
        self.assertEqual(bad_root_attrs, [], f"Found unprefixed root URLs: {bad_root_attrs}")

    def test_app_works_from_different_cwd(self):
        old_cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            with tempfile.TemporaryDirectory() as tmp:
                local_app = create_app(data_dir=Path(tmp))
                client = local_app.test_client()
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/").status_code, 200)
        finally:
            os.chdir(old_cwd)
