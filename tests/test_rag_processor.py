import unittest
import re
from rag_processor import (
    clean_srt_content,
    clean_vtt_content,
    extract_metadata_from_filename,
    enforce_terminology,
    _parse_srt_blocks,
    _handle_simple_repetition,
    _handle_partial_overlap,
    _deduplicate_srt_lines,
)
from text_cleaner import (
    clean_fillers,
    format_biblical_references,
    apply_theological_cleaning,
    sanitize_transcript_text,
    extract_biblical_references,
)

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

    def test_extract_metadata_mastermind(self):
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
            {"original": r"vixe\s+maria", "replacement": "caramba", "is_regex": True, "compiled_pattern": re.compile(r"vixe\s+maria")}
        ]
        text = "Falamos sobre Sete Montes e vixe  maria que aula."
        result = enforce_terminology(text, rules)
        self.assertIn("7 Montes", result)
        self.assertIn("caramba", result)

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

    def test_deduplicate_partial_overlap(self):
        blocks = ["Linha 1\nLinha 2", "Linha 2\nLinha 3"]
        result = _deduplicate_srt_lines(blocks)
        self.assertEqual(result, ["Linha 1\nLinha 2", "Linha 3"])

    def test_clean_fillers(self):
        raw_text = "Né? Tipo assim, nós temos que agir pra vencer, entende? Olha só, amém? amém? Isso é importante para a gente."
        cleaned = clean_fillers(raw_text)
        self.assertNotIn("Tipo assim", cleaned)
        self.assertNotIn("Olha só", cleaned)
        self.assertNotIn("amém? amém?", cleaned)
        self.assertNotIn("não é mesmo", cleaned)
        self.assertNotIn("Né?", cleaned)
        self.assertIn("pra vencer", cleaned)
        self.assertIn("para a gente", cleaned)

    def test_format_biblical_references_spoken(self):
        raw_text = "Conforme vemos em Mateus capítulo 6 versículo 33 e também Gênesis 1 26."
        formatted = format_biblical_references(raw_text)
        self.assertIn("Mateus 6:33", formatted)
        self.assertIn("Gênesis 1:26", formatted)

    def test_apply_theological_cleaning(self):
        raw_text = "O pastor piter uagner e cris valoton falaram sobre a rema de Deus e a deboraguillen concordou."
        cleaned = apply_theological_cleaning(raw_text)
        self.assertIn("Peter Wagner", cleaned)
        self.assertIn("Kris Vallotton", cleaned)
        self.assertIn("Rhema", cleaned)
        self.assertIn("Débora Guillen", cleaned)

    def test_sanitize_transcript_text_full_pipeline(self):
        raw_transcript = "Tipo assim, como diz Mateus capítulo 6 versículo 33, piter uagner ensinou sobre a Ecclesia, né?"
        rules = [{"original": "Ecclesia", "replacement": "Ekklezia", "is_regex": False}]
        sanitized = sanitize_transcript_text(raw_transcript, custom_rules=rules)
        self.assertNotIn("Tipo assim", sanitized)
        self.assertIn("Mateus 6:33", sanitized)
        self.assertIn("Peter Wagner", sanitized)
        self.assertIn("Ekklezia", sanitized)
        self.assertNotIn("Ecclesia", sanitized)
        self.assertNotIn("não é mesmo", sanitized)
        self.assertEqual(extract_biblical_references(sanitized), ["Mateus 6:33"])

    def test_clean_vtt_content_and_metadata(self):
        vtt_content = (
            "WEBVTT\nKind: captions\n\n"
            "00:00:00.000 --> 00:00:02.000 align:start\n"
            "Palavra <i>inicial</i>\n\n"
            "00:00:02.000 --> 00:00:04.000\n"
            "Palavra inicial\ne continuação\n"
        )
        self.assertEqual(clean_vtt_content(vtt_content), "Palavra inicial e continuação")
        meta = extract_metadata_from_filename("Culto [abc123_-XYZ].pt.vtt")
        self.assertEqual(meta["video_id"], "abc123_-XYZ")
        self.assertEqual(meta["title"], "Culto [abc123_-XYZ]")

if __name__ == '__main__':
    unittest.main()
