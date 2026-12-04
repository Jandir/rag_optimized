import json
import tempfile
import unittest
from pathlib import Path

from rag_schema import RagDocument, RagSection, export_jsonl, render_markdown
from rules_engine import VideoMetadata


class TestRagSchema(unittest.TestCase):
    def _sample_doc(self) -> RagDocument:
        return RagDocument(
            main_topics=["Ekklezia", "Sete Montes"],
            key_terminology=["Ekklezia", "Sete Montes", "Mateus 6:33"],
            executive_summary="Ensino sobre o posicionamento da Ekklezia nos Sete Montes.",
            biblical_references=["Mateus 6:33"],
            sections=[
                RagSection(
                    title="Posicionamento da Ekklezia",
                    start_timestamp="02:15",
                    context_prefix="Trecho do MasterMind Abril 2024 sobre governo na sociedade.",
                    tags=["SeteMontes", "#Ekklezia", "Governo Espiritual"],
                    biblical_references=["Mateus 6:33"],
                    content="A Ekklezia atua com princípios do Reino em cada esfera.",
                )
            ],
        )

    def test_render_markdown_with_and_without_original(self) -> None:
        doc = self._sample_doc()
        meta = VideoMetadata(title="MasterMind Abril 2024", event_date="Abril de 2024", video_id="abc123_-XYZ")

        md_with_raw = render_markdown(
            doc,
            meta,
            original_content="Texto original completo aqui.",
            append_original=True,
            current_date="3 de Dezembro de 2026",
        )
        self.assertIn("# Fonte RAG: MasterMind Abril 2024", md_with_raw)
        self.assertIn("- **URL do Vídeo:** https://youtu.be/abc123_-XYZ", md_with_raw)
        self.assertIn("## Resumo Executivo", md_with_raw)
        self.assertIn("### [02:15] Posicionamento da Ekklezia", md_with_raw)
        self.assertIn("> **Contexto:** Trecho do MasterMind Abril 2024", md_with_raw)
        self.assertIn("https://youtu.be/abc123_-XYZ?t=135", md_with_raw)
        self.assertIn("- **Tags:** #SeteMontes #Ekklezia #GovernoEspiritual", md_with_raw)
        self.assertIn("## Transcrição Completa Original", md_with_raw)
        self.assertIn("Texto original completo aqui.", md_with_raw)

        md_without_raw = render_markdown(
            doc,
            meta,
            original_content="Texto original completo aqui.",
            append_original=False,
        )
        self.assertNotIn("## Transcrição Completa Original", md_without_raw)

    def test_export_jsonl_excludes_raw_appendix(self) -> None:
        doc = self._sample_doc()
        meta = VideoMetadata(title="MasterMind Abril 2024", event_date="Abril de 2024", video_id="abc123_-XYZ")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "sample_rag.jsonl"
            export_jsonl(doc, meta, out_path)
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertEqual(payload["id"], "abc123_-XYZ_sec_01")
            self.assertIn("Trecho do MasterMind Abril 2024", payload["text"])
            self.assertIn("A Ekklezia atua com princípios", payload["text"])
            self.assertNotIn("Transcrição Completa Original", payload["text"])
            self.assertEqual(payload["metadata"]["start_seconds"], 135)
            self.assertEqual(payload["metadata"]["url"], "https://youtu.be/abc123_-XYZ?t=135")
            self.assertEqual(payload["metadata"]["biblical_references"], ["Mateus 6:33"])


if __name__ == "__main__":
    unittest.main()
