"""Unit tests for tools/check_recipe.py and tools/kit_import.py helpers."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import check_recipe, kit_import  # noqa: E402


class CheckRecipeNoticesTest(unittest.TestCase):
    def test_accepts_notice_md_or_notice_and_requires_license_and_credits(self):
        folder = "packaging/kits/example-kit"
        self.assertTrue(check_recipe.has_notices([f"{folder}/LICENSE", f"{folder}/NOTICE.md", f"{folder}/CREDITS.md"], folder))
        self.assertTrue(check_recipe.has_notices([f"{folder}/LICENSE", f"{folder}/NOTICE", f"{folder}/CREDITS.md"], folder))
        self.assertFalse(check_recipe.has_notices([f"{folder}/LICENSE", f"{folder}/CREDITS.md"], folder))
        self.assertFalse(check_recipe.has_notices([f"{folder}/NOTICE", f"{folder}/CREDITS.md"], folder))
        self.assertFalse(check_recipe.has_notices([f"{folder}/LICENSE", f"{folder}/NOTICE"], folder))


class KitImportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _git(self, cwd: Path, *args: str) -> str:
        env = {
            "HOME": str(self.tmp),
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "GIT_AUTHOR_NAME": "Test User",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test User",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        return subprocess.run(
            ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
        ).stdout.strip()

    def test_normalize_patches_dir_rejects_absolute_and_traversal(self):
        self.assertEqual(kit_import.normalize_patches_dir("zig/patches-upstream/"), "zig/patches-upstream")
        self.assertEqual(kit_import.normalize_patches_dir("./zig/patches-upstream"), "zig/patches-upstream")
        self.assertEqual(kit_import.normalize_patches_dir("zig//patches-upstream/"), "zig/patches-upstream")
        for bad in ("", ".", "./", "/abs/path", "../escape", "a/../b"):
            with self.assertRaises(SystemExit, msg=bad):
                kit_import.normalize_patches_dir(bad)

    def test_import_series_custom_patches_dir_and_notice_without_md(self):
        repo = self.tmp / "engine"
        kit = self.tmp / "kit"
        repo.mkdir()
        (kit / "zig" / "patches-upstream").mkdir(parents=True)

        self._git(repo, "init", "-q")
        (repo / "hello.txt").write_text("base\n")
        self._git(repo, "add", "hello.txt")
        self._git(repo, "commit", "-q", "-m", "initial")
        base = self._git(repo, "rev-parse", "HEAD")

        # Create a plain unified diff patch inside zig/patches-upstream/.
        patch_text = (
            "diff --git a/hello.txt b/hello.txt\n"
            "index df967b9..56b1783 100644\n"
            "--- a/hello.txt\n"
            "+++ b/hello.txt\n"
            "@@ -1 +1 @@\n"
            "-base\n"
            "+patched\n"
        )
        (kit / "zig" / "patches-upstream" / "0001-change.patch").write_text(patch_text)
        (kit / "LICENSE").write_text("Apache-2.0\n")
        (kit / "NOTICE").write_text("Example notice\n")
        (kit / "CREDITS.md").write_text("Credits\n")

        self.assertEqual(kit_import.notice_files(kit), ["LICENSE", "NOTICE", "CREDITS.md"])

        old_date = kit_import.KIT_DATE
        kit_import.KIT_DATE = "2026-12-21T00:00:00+00:00"
        try:
            args = argparse.Namespace(
                branch="import/test",
                base=base,
                kit_repo="MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark",
                patches_dir="zig/patches-upstream",
                notices="packaging/kits/muse-glimmer-1.5-dgx-spark",
            )
            patches = sorted((kit / "zig/patches-upstream").glob("*.patch"))
            env_backup = dict(kit_import.os.environ)
            kit_import.os.environ.update(
                GIT_AUTHOR_NAME="Test User",
                GIT_AUTHOR_EMAIL="test@example.com",
                GIT_COMMITTER_NAME="Test User",
                GIT_COMMITTER_EMAIL="test@example.com",
            )
            try:
                kit_import.import_series(repo, args, kit, "85b03b3de0be1b654b8d3e230f13cfd498602576", patches, ("Mia", "mia@example.com"))
            finally:
                kit_import.os.environ.clear()
                kit_import.os.environ.update(env_backup)
        finally:
            kit_import.KIT_DATE = old_date

        notices_msg = self._git(repo, "log", "-1", "--format=%B")
        self.assertIn("(zig/patches-upstream, 1 patches)", notices_msg)
        patch_msg = self._git(repo, "log", "-1", "--skip=1", "--format=%B")
        self.assertIn("Origin: MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark@85b03b3de0be1b654b8d3e230f13cfd498602576 zig/patches-upstream 0001-change.patch", patch_msg)
        for name in ("LICENSE", "NOTICE", "CREDITS.md"):
            self.assertTrue((repo / "packaging/kits/muse-glimmer-1.5-dgx-spark" / name).is_file())


if __name__ == "__main__":
    unittest.main()
