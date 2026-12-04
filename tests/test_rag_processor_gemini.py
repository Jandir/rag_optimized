import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rag_processor import (
    DEFAULT_GEMINI_MODEL,
    GeminiProcessor,
    _extract_interaction_text,
    _parse_srt_blocks,
    _split_into_windows,
    clean_srt_content,
    enforce_terminology,
    extract_metadata_from_filename,
    process_single_file,
)
from rag_schema import RagDocument, RagSection, RagWindowSections
from rules_engine import Rule


class TestRagProcessor(unittest.TestCase):
    def test_clean_srt_content_simple(self):
        srt_content = """1
00:00:01,000 --> 00:00:02,000
Hello world

2
00:00:02,000 --> 00:00:03,000
Hello world
How are you
"""
        cleaned = clean_srt_content(srt_content)
        self.assertIn("Hello world How are you", cleaned)

    def test_extract_metadata(self):
        filename = "MasterMind Abr 2024 Transcrição.txt"
        meta = extract_metadata_from_filename(filename)
        self.assertEqual(meta["title"], "MasterMind Abril 2024")
        self.assertEqual(meta["event_date"], "Abril de 2024")
        self.assertEqual(meta["video_id"], "N/A")

    def test_extract_metadata_with_id(self):
        filename = "Aula_Ekklezia [abc123_-XYZ].srt"
        meta = extract_metadata_from_filename(filename)
        self.assertEqual(meta["video_id"], "abc123_-XYZ")

    def test_enforce_terminology(self):
        rules = [
            {"original": "Sete Montes", "replacement": "7 Montes", "is_regex": False},
            {
                "original": r"vixe\s+maria",
                "replacement": "caramba",
                "is_regex": True,
                "compiled_pattern": re.compile(r"vixe\s+maria"),
            },
        ]
        text = "Falamos sobre Sete Montes e vixe  maria que aula."
        result = enforce_terminology(text, rules)
        self.assertIn("7 Montes", result)
        self.assertIn("caramba", result)

    def test_parse_srt_blocks(self):
        srt = "1\n00:00:00,000 --> 00:00:01,000\n<b>Bold</b> text\n\n"
        blocks = _parse_srt_blocks(srt)
        self.assertEqual(blocks, ["Bold text"])

    def test_extract_interaction_text_output_text_and_steps_fallback(self):
        inter_direct = SimpleNamespace(status="completed", output_text='{"ok": true}', steps=None)
        self.assertEqual(_extract_interaction_text(inter_direct), '{"ok": true}')

        inter_steps = SimpleNamespace(
            status="completed",
            output_text=None,
            steps=[
                SimpleNamespace(type="thought", content=[]),
                SimpleNamespace(
                    type="model_output",
                    content=[SimpleNamespace(text='{"ok": "from_steps"}')],
                ),
            ],
        )
        self.assertEqual(_extract_interaction_text(inter_steps), '{"ok": "from_steps"}')

    def test_split_into_windows(self):
        words = " ".join(f"palavra{i}" for i in range(100))
        windows = _split_into_windows(words, max_words=40, overlap_words=10)
        self.assertGreater(len(windows), 2)
        self.assertTrue(windows[0].endswith("palavra39"))
        self.assertTrue(windows[1].startswith("palavra30"))

    @patch("rag_processor.genai.Client")
    def test_gemini_processor_interactions_api_and_multi_window(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        doc_json = RagDocument(
            main_topics=["Sete Montes", "Ekklezia"],
            key_terminology=["Sete Montes", "Ekklezia"],
            executive_summary="Resumo da primeira janela.",
            biblical_references=["Mateus 6:33"],
            sections=[
                RagSection(
                    title="Fundamentos da Ekklezia",
                    start_timestamp="00:00",
                    context_prefix="Trecho inicial sobre Ekklezia e Sete Montes.",
                    tags=["Ekklezia", "SeteMontes"],
                    biblical_references=["Mateus 6:33"],
                    content="Texto da seção um com Mateus 6:33.",
                )
            ],
        ).model_dump_json()

        win2_json = RagWindowSections(
            sections=[
                RagSection(
                    title="Aplicação Prática",
                    start_timestamp="05:00",
                    context_prefix="Continuação sobre governo nos Sete Montes.",
                    tags=["Governo"],
                    biblical_references=[],
                    content="Texto da seção dois.",
                )
            ]
        ).model_dump_json()

        mock_client.interactions.create.side_effect = [
            Exception("429 quota exceeded"),
            SimpleNamespace(status="completed", output_text=doc_json, steps=[]),
            SimpleNamespace(status="completed", output_text=win2_json, steps=[]),
        ]

        processor = GeminiProcessor(api_key_str="fake-key", max_window_words=20)
        self.assertEqual(processor.model_name_str, DEFAULT_GEMINI_MODEL)

        long_text = " ".join(f"termo{i}" for i in range(30))
        meta = {"title": "Aula Teste", "event_date": "Abril de 2026", "video_id": "abc123_-XYZ"}
        result_doc = processor.process_to_document(long_text, "Aula Teste [abc123_-XYZ].srt", meta, max_retries_int=3)

        self.assertIsNotNone(result_doc)
        self.assertEqual(len(result_doc.sections), 2)
        self.assertEqual(mock_client.interactions.create.call_count, 3)

        first_call_kwargs = mock_client.interactions.create.call_args_list[0].kwargs
        self.assertEqual(first_call_kwargs["model"], "gemini-4-hydrogen")
        self.assertFalse(first_call_kwargs["store"])
        self.assertEqual(first_call_kwargs["response_mime_type"], "application/json")
        self.assertEqual(first_call_kwargs["response_format"]["mime_type"], "application/json")
        self.assertIn("thinking_level", first_call_kwargs["generation_config"])
        self.assertNotIn("temperature", first_call_kwargs["generation_config"])
        self.assertIn("<transcript>", first_call_kwargs["input"])
        self.assertIn("<task>", first_call_kwargs["input"])

    @patch("rag_processor.genai.Client")
    def test_process_single_file_writes_md_and_jsonl_with_rules_applied_first(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        doc_json = RagDocument(
            main_topics=["Sete Montes"],
            key_terminology=["Sete Montes", "Ekklezia"],
            executive_summary="Resumo sobre Ekklezia.",
            sections=[
                RagSection(
                    title="Ekklezia na Sociedade",
                    start_timestamp="00:01",
                    context_prefix="Contexto sobre Sete Montes.",
                    tags=["SeteMontes"],
                    content="A Ekklezia atua conforme Mateus 6:33.",
                )
            ],
        ).model_dump_json()

        mock_client.interactions.create.return_value = SimpleNamespace(
            status="completed", output_text=doc_json, steps=[]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            srt_file = root / "Culto [abc123_-XYZ].srt"
            srt_file.write_text(
                "1\n00:00:01,000 --> 00:00:04,000\nEcclesia nos Sete Montanhas em Mateus capítulo 6 versículo 33, né?\n",
                encoding="utf-8",
            )
            out_dir = root / "out"
            rules = [
                Rule(original="Ecclesia", replacement="Ekklezia"),
                Rule(original="Sete Montanhas", replacement="Sete Montes"),
            ]
            processor = GeminiProcessor(api_key_str="fake-key")
            process_single_file(
                str(srt_file),
                str(out_dir),
                rules,
                processor,
                export_jsonl_flag=True,
                append_original=True,
            )

            sent_input = mock_client.interactions.create.call_args.kwargs["input"]
            self.assertIn("Ekklezia", sent_input)
            self.assertIn("Sete Montes", sent_input)
            self.assertIn("Mateus 6:33", sent_input)
            self.assertNotIn("Ecclesia", sent_input)

            md_path = out_dir / "Culto [abc123_-XYZ]_rag.md"
            jsonl_path = out_dir / "Culto [abc123_-XYZ]_rag.jsonl"
            self.assertTrue(md_path.exists())
            self.assertTrue(jsonl_path.exists())

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("## Transcrição Completa Original", md_text)
            self.assertIn("> **Contexto:**", md_text)
            self.assertIn("https://youtu.be/abc123_-XYZ?t=1", md_text)

            jsonl_lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(jsonl_lines), 1)
            self.assertNotIn("Transcrição Completa Original", jsonl_lines[0])


if __name__ == "__main__":
    unittest.main()
