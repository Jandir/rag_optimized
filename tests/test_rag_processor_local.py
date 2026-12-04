import json
import re
import tempfile
import unittest
from pathlib import Path

from rag_processor_local import (
    HeuristicProcessor,
    Rule,
    VideoMetadata,
    _deduplicate_srt_lines,
    _handle_partial_overlap,
    _handle_simple_repetition,
    _parse_rule_line,
    _parse_srt_blocks,
    _parse_vtt_blocks,
    clean_srt_content,
    clean_vtt_content,
    enforce_terminology,
    extract_metadata_from_filename,
    format_duration,
    load_rules,
    process_single_file,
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

    def test_local_pipeline_rules_before_nlp_and_md_output_and_idempotency(self):
        processor = HeuristicProcessor()
        rules = load_rules("rules.txt")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            srt_file = root / "MasterMind Abr 2024 [abc123_-XYZ].srt"
            srt_file.write_text(
                "1\n00:00:01,000 --> 00:00:05,000\n"
                "Olá a todos, bem-vindos a mais um encontro do MasterMind. "
                "Hoje vamos falar sobre a Ecclesia e os Sete Montanhas em Mateus capítulo 6 versículo 33. "
                "O Jandi vai explicar melhor os detalhes para a gente.\n",
                encoding="utf-8",
            )
            out_dir = root / "out"
            out_dir.mkdir()

            out_path = process_single_file(
                srt_file, out_dir, rules, processor, export_jsonl_flag=True
            )
            self.assertIsNotNone(out_path)
            self.assertEqual(out_path.name, "MasterMind Abr 2024 [abc123_-XYZ]_rag.md")

            md_text = out_path.read_text(encoding="utf-8")
            self.assertIn("# Fonte RAG: MasterMind Abril 2024", md_text)
            self.assertIn("Mateus 6:33", md_text)
            self.assertIn("Sete Montes", md_text)
            self.assertIn("Ekklezia", md_text)
            self.assertNotIn("Ekklezia, Ekklezia", md_text)
            self.assertNotIn("Assunto Principal:** Olá", md_text)
            self.assertIn("### [00:01]", md_text)
            self.assertIn("> **Contexto:**", md_text)
            self.assertIn("## Transcrição Completa Original", md_text)
            self.assertIn("para a gente", md_text)

            jsonl_path = out_path.with_suffix(".jsonl")
            self.assertTrue(jsonl_path.exists())
            jsonl_lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(jsonl_lines), 1)
            first_chunk = json.loads(jsonl_lines[0])
            self.assertNotIn("Transcrição Completa Original", first_chunk["text"])

            # Idempotency check: modifying output manually should not be overwritten without force=True
            out_path.write_text("SENTINEL", encoding="utf-8")
            process_single_file(srt_file, out_dir, rules, processor, force=False)
            self.assertEqual(out_path.read_text(encoding="utf-8"), "SENTINEL")

            process_single_file(srt_file, out_dir, rules, processor, force=True, append_original=False)
            reprocessed = out_path.read_text(encoding="utf-8")
            self.assertNotEqual(reprocessed, "SENTINEL")
            self.assertNotIn("## Transcrição Completa Original", reprocessed)

    def test_unpunctuated_long_transcript_segments_cleanly(self):
        processor = HeuristicProcessor()
        # Generate ~800 unpunctuated words shifting between two clear lexical topics
        topic_a = " ".join(["governo", "ekklesia", "reino", "sociedade", "liderança"] * 80)
        topic_b = " ".join(["finanças", "prosperidade", "mordomia", "semeadura", "colheita"] * 80)
        unpunctuated_text = f"{topic_a} {topic_b}"
        meta = VideoMetadata(title="Estudo Longo", event_date="Maio de 2026", video_id="N/A")

        doc = processor.process_to_document(unpunctuated_text, meta)
        self.assertGreaterEqual(len(doc.sections), 2)


if __name__ == "__main__":
    unittest.main()
