import tempfile
import unittest
from pathlib import Path

from file_resolver import resolve_input_files
from rag_processor import _parse_arguments as parse_gemini_args
from rag_processor_local import _parse_arguments as parse_local_args


class TestFileResolver(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        # Root files
        (self.root / "aula1.vtt").write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nOi", encoding="utf-8")
        (self.root / "aula2.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nOi", encoding="utf-8")
        (self.root / "aula3.txt").write_text("Texto", encoding="utf-8")
        (self.root / "aula1_rag.txt").write_text("Já processado", encoding="utf-8")
        (self.root / "rules.txt").write_text("a -> b", encoding="utf-8")
        (self.root / ".hidden.vtt").write_text("hidden", encoding="utf-8")
        (self.root / "Aula [abc123_-XYZ].vtt").write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nID", encoding="utf-8")

        # Subfolders
        (self.root / "pasta_a").mkdir()
        (self.root / "pasta_a" / "ep1.vtt").write_text("WEBVTT", encoding="utf-8")
        (self.root / "pasta_a" / "ep2.srt").write_text("1", encoding="utf-8")
        (self.root / "pasta_a" / "sub").mkdir()
        (self.root / "pasta_a" / "sub" / "ep_deep.vtt").write_text("WEBVTT", encoding="utf-8")

        (self.root / "pasta_b").mkdir()
        (self.root / "pasta_b" / "ep3.vtt").write_text("WEBVTT", encoding="utf-8")

        # Excluded dirs
        (self.root / ".venv").mkdir()
        (self.root / ".venv" / "lib.txt").write_text("skip", encoding="utf-8")
        (self.root / ".venv" / "lib.vtt").write_text("skip", encoding="utf-8")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "ignored.txt").write_text("skip", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_default_directory_discovery(self) -> None:
        files = resolve_input_files(base_dir=self.root)
        names = {p.name for p in files}
        self.assertEqual(names, {"aula1.vtt", "aula2.srt", "aula3.txt", "Aula [abc123_-XYZ].vtt"})

    def test_file_wildcard_mask(self) -> None:
        files = resolve_input_files(targets=[str(self.root / "*.vtt")])
        names = {p.name for p in files}
        self.assertEqual(names, {"aula1.vtt", "Aula [abc123_-XYZ].vtt"})

    def test_folder_and_file_wildcard_mask(self) -> None:
        files = resolve_input_files(targets=[str(self.root / "pasta*" / "*.vtt")])
        names = {p.name for p in files}
        self.assertEqual(names, {"ep1.vtt", "ep3.vtt"})

    def test_folder_wildcard_mask_collects_directory_contents(self) -> None:
        files = resolve_input_files(targets=[str(self.root / "pasta*")])
        names = {p.name for p in files}
        self.assertEqual(names, {"ep1.vtt", "ep2.srt", "ep3.vtt"})

    def test_recursive_glob_skips_excluded_dirs(self) -> None:
        files = resolve_input_files(targets=[str(self.root / "**" / "*.vtt")])
        names = {p.name for p in files}
        self.assertIn("ep_deep.vtt", names)
        self.assertNotIn("lib.vtt", names)
        self.assertNotIn(".hidden.vtt", names)

    def test_recursive_flag_on_directory_skips_excluded_dirs(self) -> None:
        files = resolve_input_files(targets=[str(self.root)], recursive=True)
        names = {p.name for p in files}
        self.assertIn("ep_deep.vtt", names)
        self.assertNotIn("lib.txt", names)
        self.assertNotIn("lib.vtt", names)
        self.assertNotIn("ignored.txt", names)

    def test_literal_filename_with_brackets(self) -> None:
        target = str(self.root / "Aula [abc123_-XYZ].vtt")
        files = resolve_input_files(targets=[target])
        self.assertEqual([p.name for p in files], ["Aula [abc123_-XYZ].vtt"])

    def test_multiple_inputs_deduplicated(self) -> None:
        files = resolve_input_files(
            targets=[
                str(self.root / "pasta_a" / "ep1.vtt"),
                str(self.root / "pasta_a"),
                str(self.root / "pasta_b" / "*.vtt"),
            ]
        )
        names = [p.name for p in files]
        self.assertEqual(names, ["ep1.vtt", "ep2.srt", "ep3.vtt"])

    def test_legacy_dir_and_files_compatibility(self) -> None:
        files = resolve_input_files(base_dir=self.root, legacy_files=["*.srt", "aula3"])
        names = {p.name for p in files}
        self.assertEqual(names, {"aula2.srt", "aula3.txt"})

    def test_cli_argument_parsing_local_and_gemini(self) -> None:
        local_args = parse_local_args(["pasta*/*.vtt", "*.srt", "-o", "out", "-r"])
        self.assertEqual(local_args.inputs, ["pasta*/*.vtt", "*.srt"])
        self.assertEqual(local_args.output, "out")
        self.assertTrue(local_args.recursive)

        local_legacy = parse_local_args(["--dir", "d", "--files", "a.srt"])
        self.assertEqual(local_legacy.dir, "d")
        self.assertEqual(local_legacy.files, ["a.srt"])

        gemini_args = parse_gemini_args(["*.vtt", "-o", "out", "-w", "5", "-r"])
        self.assertEqual(gemini_args.inputs, ["*.vtt"])
        self.assertEqual(gemini_args.output, "out")
        self.assertEqual(gemini_args.workers, 5)
        self.assertTrue(gemini_args.recursive)


if __name__ == "__main__":
    unittest.main()
