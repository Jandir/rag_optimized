"""Pydantic schemas and deterministic Markdown / JSONL renderers for RAG Processor."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from rules_engine import MONTHS_PT, VideoMetadata
from subtitle_parser import build_youtube_deep_link, parse_timestamp_to_seconds

_TIMESTAMP_VALID_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
_SLUG_CLEAN_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class RagSection(BaseModel):
    """Represents a single self-contained thematic chunk optimized for RAG retrieval."""

    title: str = Field(
        description="Título claro, específico e descritivo da seção temática (sem saudações genéricas)."
    )
    start_timestamp: Optional[str] = Field(
        default=None,
        description="Timestamp inicial aproximado da seção no formato MM:SS ou HH:MM:SS, se disponível.",
    )
    context_prefix: str = Field(
        description=(
            "Contextual Retrieval (50-100 tokens): 1 a 2 frases curtas situando este trecho "
            "dentro do vídeo, evento, tema central e conceitos discutidos."
        )
    )
    tags: list[str] = Field(
        default_factory=list,
        description="3 a 5 tags temáticas curtas em português sem '#'.",
    )
    biblical_references: list[str] = Field(
        default_factory=list,
        description="Referências bíblicas citadas nesta seção no formato canônico 'Livro Cap:Vers'.",
    )
    content: str = Field(
        description=(
            "Conteúdo estruturado, profundo e limpo (alvo de 300 a 600 palavras), "
            "sem vícios de fala, preservando argumentos, princípios, estratégias e exemplos."
        )
    )


class RagDocument(BaseModel):
    """Full structured RAG representation of a processed transcript."""

    main_topics: list[str] = Field(
        default_factory=list,
        description="2 a 4 temas centrais abordados no vídeo.",
    )
    key_terminology: list[str] = Field(
        default_factory=list,
        description="5 a 10 termos-chave canônicos do documento.",
    )
    target_audience: str = Field(
        default="Líderes, Ekklezia, Mesa do Conselho.",
        description="Público-alvo principal do conteúdo.",
    )
    executive_summary: str = Field(
        default="",
        description="Resumo executivo objetivo em 2 a 3 frases sobre todo o conteúdo.",
    )
    biblical_references: list[str] = Field(
        default_factory=list,
        description="Lista consolidada e única das referências bíblicas citadas.",
    )
    sections: list[RagSection] = Field(
        default_factory=list,
        description="Seções temáticas sequenciais cobrindo integralmente o conteúdo.",
    )


class RagWindowSections(BaseModel):
    """Structured output schema used for subsequent windows of long transcripts."""

    sections: list[RagSection] = Field(
        default_factory=list,
        description="Seções temáticas extraídas desta janela da transcrição.",
    )


def _format_current_date_pt(now_obj: Optional[datetime] = None) -> str:
    """Format current date in Portuguese (e.g. '3 de Dezembro de 2026')."""
    dt = now_obj or datetime.now()
    month_name = MONTHS_PT.get(str(dt.month), str(dt.month))
    return f"{dt.day} de {month_name} de {dt.year}"


def _normalize_timestamp_label(ts: Optional[str]) -> Optional[str]:
    """Strip brackets/whitespace from a timestamp label and validate MM:SS or HH:MM:SS."""
    if not ts:
        return None
    cleaned = ts.strip().strip("[]").strip()
    if _TIMESTAMP_VALID_RE.match(cleaned):
        return cleaned
    return None


def _format_tag(raw_tag: str) -> str:
    """Format a tag token into a clean '#Hashtag' without spaces or duplicate '#'."""
    cleaned = raw_tag.strip().lstrip("#")
    cleaned = re.sub(r"\s+", "", cleaned)
    return f"#{cleaned}" if cleaned else ""


def _meta_value(meta: VideoMetadata | dict[str, Any], key: str, default: str = "N/A") -> str:
    """Read a metadata field safely from VideoMetadata or dict."""
    if isinstance(meta, VideoMetadata):
        return getattr(meta, key, default)
    return str(meta.get(key, default))


def _deduplicate_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate non-empty strings case-insensitively while preserving appearance order."""
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        stripped = item.strip()
        if not stripped:
            continue
        key = stripped.lower()
        if key not in seen:
            seen.add(key)
            unique.append(stripped)
    return unique


def render_markdown(
    doc: RagDocument,
    meta: VideoMetadata | dict[str, Any],
    original_content: Optional[str] = None,
    append_original: bool = True,
    current_date: Optional[str] = None,
) -> str:
    """
    Render a RagDocument into structured Markdown optimized for RAG / NotebookLM,
    optionally preserving the full original transcript in a clearly separated footer section.
    """
    title = _meta_value(meta, "title", "Documento Sem Título")
    video_id = _meta_value(meta, "video_id", "N/A")
    event_date = _meta_value(meta, "event_date", "N/A")
    transcription_date = current_date or _format_current_date_pt()

    main_topics = _deduplicate_preserve_order(doc.main_topics)
    key_terms = _deduplicate_preserve_order(doc.key_terminology)

    all_refs = list(doc.biblical_references)
    for sec in doc.sections:
        all_refs.extend(sec.biblical_references)
    unique_refs = _deduplicate_preserve_order(all_refs)

    lines: list[str] = [
        f"# Fonte RAG: {title}",
        "",
        "## Metadados do Documento",
        f"- **ID:** {video_id}",
    ]

    if video_id != "N/A":
        lines.append(f"- **URL do Vídeo:** https://youtu.be/{video_id}")

    lines.extend(
        [
            f"- **Data da Transcrição:** {transcription_date}",
            f"- **Data do Evento:** {event_date}",
            f"- **Assunto Principal:** {', '.join(main_topics) if main_topics else 'Conteúdo Geral'}",
            f"- **Público-Alvo:** {doc.target_audience or 'Líderes, Ekklezia, Mesa do Conselho.'}",
            f"- **Terminologia Chave:** {', '.join(key_terms) if key_terms else 'N/A'}",
            f"- **Referências Bíblicas:** {', '.join(unique_refs) if unique_refs else 'Nenhuma citada'}",
            "",
        ]
    )

    if doc.executive_summary.strip():
        lines.extend(
            [
                "## Resumo Executivo",
                doc.executive_summary.strip(),
                "",
            ]
        )

    lines.append("## Seções Temáticas")
    lines.append("")

    for sec in doc.sections:
        ts_label = _normalize_timestamp_label(sec.start_timestamp)
        heading_prefix = f"[{ts_label}] " if ts_label else ""
        lines.append(f"### {heading_prefix}{sec.title.strip()}")

        context_text = sec.context_prefix.strip()
        if ts_label and video_id != "N/A":
            sec_seconds = parse_timestamp_to_seconds(ts_label)
            deep_link = build_youtube_deep_link(video_id, sec_seconds)
            if deep_link and deep_link not in context_text:
                context_text = f"{context_text} (Trecho em {ts_label}: {deep_link})"

        if context_text:
            lines.append(f"> **Contexto:** {context_text}")

        formatted_tags = [t for raw in sec.tags if (t := _format_tag(raw))]
        if formatted_tags:
            lines.append(f"- **Tags:** {' '.join(formatted_tags)}")

        sec_refs = _deduplicate_preserve_order(sec.biblical_references)
        if sec_refs:
            lines.append(f"- **Referências Bíblicas:** {', '.join(sec_refs)}")

        lines.append("")
        lines.append(sec.content.strip())
        lines.append("")

    if append_original and original_content and original_content.strip():
        lines.extend(
            [
                "---",
                "",
                "## Transcrição Completa Original",
                "",
                original_content.strip(),
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def export_jsonl(
    doc: RagDocument,
    meta: VideoMetadata | dict[str, Any],
    output_path: str | Path,
) -> None:
    """
    Export clean, self-contained section chunks to JSONL for vector database ingestion.
    Never includes the raw transcript appendix to avoid embedding pollution.
    """
    path = Path(output_path)
    title = _meta_value(meta, "title", "documento")
    video_id = _meta_value(meta, "video_id", "N/A")
    event_date = _meta_value(meta, "event_date", "N/A")

    doc_slug = video_id if video_id != "N/A" else (_SLUG_CLEAN_RE.sub("_", title).strip("_") or "doc")

    records: list[str] = []
    for idx, sec in enumerate(doc.sections, 1):
        ts_label = _normalize_timestamp_label(sec.start_timestamp)
        start_seconds: Optional[float] = (
            parse_timestamp_to_seconds(ts_label) if ts_label else None
        )
        deep_link = (
            build_youtube_deep_link(video_id, start_seconds)
            if (start_seconds is not None and video_id != "N/A")
            else None
        )

        context_prefix = sec.context_prefix.strip()
        body = sec.content.strip()
        chunk_text = f"{context_prefix}\n\n{body}" if context_prefix else body

        record = {
            "id": f"{doc_slug}_sec_{idx:02d}",
            "text": chunk_text,
            "metadata": {
                "title": title,
                "video_id": video_id,
                "event_date": event_date,
                "section_index": idx,
                "section_title": sec.title.strip(),
                "start_timestamp": ts_label,
                "start_seconds": int(start_seconds) if start_seconds is not None else None,
                "url": deep_link,
                "tags": [t.lstrip("#") for t in sec.tags if t.strip()],
                "biblical_references": _deduplicate_preserve_order(sec.biblical_references),
            },
        }
        records.append(json.dumps(record, ensure_ascii=False))

    path.write_text("\n".join(records) + ("\n" if records else ""), encoding="utf-8")
