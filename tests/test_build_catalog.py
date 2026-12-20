import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.build_catalog import build_catalog, normalize_ingredients


class TestBuildCatalog(unittest.TestCase):
    def test_normalize_ingredients_deduplicates_and_lowercases(self):
        result = normalize_ingredients("['Water', ' water ', 'Broccoli Floret', '']")
        self.assertEqual(result, ["water", "broccoli floret"])

    def test_build_catalog_reads_csv_and_tsv_reviews_and_computes_tfidf(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            recipes_csv = tmp_path / "recipes.csv"
            reviews_csv = tmp_path / "reviews.csv"
            out_db = tmp_path / "recipes.db"

            recipes_csv.write_text(
                ",recipe_id,recipe_description,cook_id,kcal,protein,carbohydrates,fat,duration,preperation_steps,servings,ingredients,avg_rating,recipe_name,recipe_directions,recipe_category_name,ingredients_list\n"
                "10,http://allrecipes.com/r/1/,Desc 1,,320,25.0,10.0,12.0,20.0,3,2,3,4.5,Broccoli Bowl,Step 1.<br>Step 2.,Main,\"['broccoli', 'chicken', 'salt']\"\n"
                "11,http://allrecipes.com/r/2/,Desc 2,,,,,,30.0,2,4,2,,Simple Pasta,Boil pasta.,Main,\"['pasta', 'salt', 'salt']\"\n"
                "12,http://allrecipes.com/r/3/,Invalid,,100,5,5,5,10,1,1,0,5.0,No Ingredients,None.,Main,\"[]\"\n",
                encoding="utf-8",
            )
            reviews_csv.write_text(
                "cook_id\trecipe_id\ttitle\trating\tdate_added\treview_text\thelpful_text\tid\tdays_diff_to_upload_date\tattitude\n"
                "u1\thttp://allrecipes.com/r/1/\tT\t5\t2020-01-01\tGreat\t\t1\t0\t4\n"
                "u2\thttp://allrecipes.com/r/1/\tT\t4\t2020-01-02\tGood\t\t2\t0\t4\n",
                encoding="utf-8",
            )

            stats = build_catalog(recipes_csv, reviews_csv, out_db, limit=10)
            self.assertEqual(stats["recipes"], 2)

            with sqlite3.connect(out_db) as conn:
                row = conn.execute(
                    "SELECT id, name, review_count, avg_rating, prep_steps FROM recipes WHERE id = 10"
                ).fetchone()
                self.assertEqual(row[0], 10)
                self.assertEqual(row[1], "Broccoli Bowl")
                self.assertEqual(row[2], 2)
                self.assertAlmostEqual(row[3], 4.5, places=2)
                self.assertEqual(row[4], 3)

                idf_salt = conn.execute(
                    "SELECT idf FROM ingredients WHERE name = 'salt'"
                ).fetchone()[0]
                idf_broc = conn.execute(
                    "SELECT idf FROM ingredients WHERE name = 'broccoli'"
                ).fetchone()[0]
                self.assertGreater(idf_broc, idf_salt)

                # Verify L2 normalization of recipe TF-IDF vector
                weights = [
                    r[0]
                    for r in conn.execute(
                        "SELECT tfidf FROM recipe_ingredients WHERE recipe_id = 10"
                    ).fetchall()
                ]
                norm_sq = sum(w * w for w in weights)
                self.assertAlmostEqual(norm_sq, 1.0, places=5)
