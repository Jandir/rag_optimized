import unittest
import re
from pathlib import Path

from rag_processor_local import (
    Rule,
    VideoMetadata,
    clean_srt_content,
    clean_vtt_content,
    extract_metadata_from_filename,
    enforce_terminology,
    _parse_srt_blocks,
    _parse_vtt_blocks,
    _handle_simple_repetition,
    _handle_partial_overlap,
    _deduplicate_srt_lines,
    _parse_rule_line,
    format_duration,
)


class TestRagProcessorLocal(unittest.TestCase):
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

    def test_extract_metadata_mastermind(self):
        filename = "MasterMind Abr 2024 Transcrição.txt"
        meta = extract_metadata_from_filename(filename)
        self.assertIsInstance(meta, VideoMetadata)
        self.assertEqual(meta.title, "MasterMind Abril 2024")
        self.assertEqual(meta.event_date, "Abril de 2024")
        self.assertEqual(meta.video_id, "N/A")
        # Dict compatibility
        self.assertEqual(meta["title"], "MasterMind Abril 2024")
        self.assertEqual(meta["event_date"], "Abril de 2024")

    def test_extract_metadata_with_id(self):
        filename = "Aula_Ekklezia [abc123_-XYZ].srt"
        meta = extract_metadata_from_filename(filename)
        self.assertEqual(meta.video_id, "abc123_-XYZ")
        self.assertEqual(meta["video_id"], "abc123_-XYZ")

    def test_enforce_terminology_dataclass(self):
        rules = [
            Rule(original="Sete Montes", replacement="7 Montes", is_regex=False),
            Rule(
                original=r"vixe\s+maria",
                replacement="caramba",
                is_regex=True,
                compiled_pattern=re.compile(r"vixe\s+maria"),
            ),
        ]
        text = "Falamos sobre Sete Montes e vixe  maria que aula."
        result = enforce_terminology(text, rules)
        self.assertIn("7 Montes", result)
        self.assertIn("caramba", result)

    def test_enforce_terminology_dict(self):
        rules = [
            {"original": "Sete Montes", "replacement": "7 Montes", "is_regex": False},
        ]
        text = "Falamos sobre Sete Montes aqui."
        result = enforce_terminology(text, rules)
        self.assertIn("7 Montes", result)

    def test_parse_srt_blocks(self):
        srt = "1\n00:00:00,000 --> 00:00:01,000\n<b>Bold</b> text\n\n"
        blocks = _parse_srt_blocks(srt)
        self.assertEqual(blocks, ["Bold text"])

    def test_handle_simple_repetition(self):
        prev = "O reino de Deus"
        curr = "O reino de Deus está próximo"
        result = _handle_simple_repetition(prev, curr)
        self.assertEqual(result, "está próximo")

    def test_handle_partial_overlap(self):
        prev = "Linha 1\nLinha 2"
        curr = "Linha 2\nLinha 3"
        result = _handle_partial_overlap(prev, curr)
        self.assertEqual(result, ["Linha 3"])

    def test_parse_rule_line(self):
        line = "REGEX: vixe\\s+maria -> caramba"
        rule = _parse_rule_line(line)
        self.assertIsNotNone(rule)
        self.assertTrue(rule.is_regex)
        self.assertEqual(rule.original, "vixe\\s+maria")
        self.assertEqual(rule.replacement, "caramba")

    def test_format_duration(self):
        self.assertEqual(format_duration(45.5), "45.50s")
        self.assertEqual(format_duration(125.0), "2m 5s")
        self.assertEqual(format_duration(3665.0), "1h 1m 5s")

    def test_clean_vtt_content(self):
        vtt_content = (
            "\ufeffWEBVTT\n"
            "Kind: captions\n"
            "Language: pt\n\n"
            "NOTE Comentário interno\n\n"
            "STYLE\n::cue { color: white; }\n\n"
            "00:00:01.000 --> 00:00:02.500 align:start position:0%\n"
            "<c>Olá</c> &amp; bem-vindos&nbsp;todos\n\n"
            "00:00:02.500 --> 00:00:04.000\n"
            "Olá &amp; bem-vindos&nbsp;todos\n"
            "ao <00:00:03.100><c>nosso estudo</c>\n"
        )
        cleaned = clean_vtt_content(vtt_content)
        self.assertNotIn("WEBVTT", cleaned)
        self.assertNotIn("Comentário interno", cleaned)
        self.assertNotIn("color: white", cleaned)
        self.assertEqual(cleaned, "Olá & bem-vindos todos ao nosso estudo")

    def test_extract_metadata_vtt_with_lang_and_id(self):
        meta = extract_metadata_from_filename("Aula Sete Montes [abc123_-XYZ].pt-BR.vtt")
        self.assertEqual(meta.title, "Aula Sete Montes [abc123_-XYZ]")
        self.assertEqual(meta.video_id, "abc123_-XYZ")

        meta_tr = extract_metadata_from_filename("MasterMind Abr 2024 Transcrição.pt.vtt")
        self.assertEqual(meta_tr.title, "MasterMind Abril 2024")
        self.assertEqual(meta_tr.event_date, "Abril de 2024")


if __name__ == "__main__":
    unittest.main()
