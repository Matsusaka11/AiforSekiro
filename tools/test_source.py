"""Exercise the repository checks even on the no-dependency Python 3.11 job."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import check_source as source


class SourceTests(unittest.TestCase):
    def test_forbidden_sources_and_private_paths(self):
        with TemporaryDirectory() as root_name:
            root = Path(root_name).resolve()
            for name in ("outputs/teacher-live/frames.csv", "db.sqlite3", "movie.mp4", "run.jsonl",
                         "clips/one.DCX", "docs/media/windows-core.png", "backup.bundle", ".env.local",
                         "sources/local.txt", "archive.index"):
                with self.subTest(name=name):
                    p = root / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"placeholder")
                    self.assertTrue(source.review(name, root))
            page = root / "note.md"
            for prefix in ("C:" + "/Users", "/Users", "/home"):
                page.write_text(prefix + "/player/files/input", encoding="utf-8")
                self.assertTrue(source.review(page.name, root))
            page.write_text("See the installation directory.", encoding="utf-8")
            self.assertIsNone(source.review(page.name, root))

    def test_links_include_case_and_cross_language_headings(self):
        pages = {"README.md": "[help](docs/README.md#个人记录) [learn](#test-page)\n# Test page",
                 "docs/README.md": "## 个人记录？\n[home](../README.md)"}
        self.assertEqual(list(source.references(pages, set(pages))), [])
        pages["README.md"] += "\n[bad](docs/readme.md) [broken](docs/README.md#missing)"
        self.assertEqual(len(list(source.references(pages, set(pages)))), 2)

    def test_capture_and_portable_share_the_exact_cv2_build(self):
        self.assertEqual(list(source.dependency_issues(source.ROOT)), [])
        with TemporaryDirectory() as root_name:
            root = Path(root_name)
            for name in ("requirements.txt", "examples/requirements.txt", "portable/windows-x64.sha256",
                         "training_mod/capture-requirements.txt"):
                dst = root / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                raw = (source.ROOT / name).read_bytes()
                if name.startswith("examples/"):
                    raw = raw.replace(b"opencv-python==", b"opencv-python-headless==")
                if name.startswith("training_mod/"):
                    raw = raw.replace(b"sha256:", b"sha256:0")
                dst.write_bytes(raw)
            errors = "\n".join(source.dependency_issues(root))
            self.assertIn("opencv-python-headless", errors)
            self.assertIn("hash differs for windows-capture", errors)
