import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestStructure(unittest.TestCase):
    def test_required_files_exist(self):
        for rel in ("requirements.txt", ".gitignore", "README.md", "docs/anforderungen.md"):
            self.assertTrue((ROOT / rel).is_file(), f"Missing {rel}")

    def test_requirements_only_flask(self):
        lines = [
            line.strip()
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        self.assertEqual(lines, ["Flask>=3.1,<4"])

    def test_gitignore_protects_raw_data_and_runtime_db(self):
        content = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in (".venv/", "data/", "*.csv", "*.zip", ".superpowers/"):
            self.assertIn(pattern, content)
