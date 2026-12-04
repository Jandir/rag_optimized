#!/usr/bin/env python3
"""
RAG Processor Local - NLP Heuristic Video Transcript Transformer
================================================================
Automates the adaptation of video transcripts for RAG using local NLP heuristics.
Uses spaCy for NER/sentencizer, YAKE for keyword extraction, TF-IDF semantic chunking
(with PT-BR TextTiling fallback), and produces structured Markdown (.md) + optional JSONL.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import nltk
import numpy as np
import spacy
import yake
from dotenv import load_dotenv
from nltk.tokenize.texttiling import TextTilingTokenizer

from file_resolver import EXCLUDED_FILES, SUPPORTED_EXTENSIONS, resolve_input_files
from rag_schema import RagDocument, RagSection, export_jsonl, render_markdown
from rules_engine import (
    MONTHS_PT,
    Rule,
    VideoMetadata,
    _extract_event_date,
    _extract_video_id,
    _parse_rule_line,
    enforce_terminology,
    extract_metadata_from_filename,
    load_rules,
)
from subtitle_parser import (
    TimedSegment,
    _deduplicate_srt_lines,
    _handle_partial_overlap,
    _handle_simple_repetition,
    _parse_srt_blocks,
    _parse_vtt_blocks,
    clean_srt_content,
    clean_vtt_content,
    format_timestamp,
    read_transcript_file,
)
from text_cleaner import extract_biblical_references, sanitize_transcript_text

# --- Constants & Configuration ---

TARGET_MIN_SECTION_WORDS: int = 350
TARGET_MAX_SECTION_WORDS: int = 600
UNPUNCTUATED_WORDS_PER_SENTENCE: int = 25

BUILTIN_PT_STOPWORDS: frozenset[str] = frozenset({
    "a", "à", "ao", "aos", "aquela", "aquelas", "aquele", "aqueles", "aquilo", "as", "às",
    "até", "com", "como", "da", "das", "de", "dela", "delas", "dele", "deles", "depois",
    "do", "dos", "e", "ela", "elas", "ele", "eles", "em", "entre", "era", "eram", "essa",
    "essas", "esse", "esses", "esta", "está", "estamos", "estão", "estas", "estava",
    "este", "estes", "estou", "eu", "foi", "fomos", "foram", "há", "isso", "isto", "já",
    "lhe", "lhes", "mais", "mas", "me", "mesmo", "meu", "meus", "minha", "minhas", "muito",
    "na", "não", "nas", "nem", "no", "nos", "nós", "nossa", "nossas", "nosso", "nossos",
    "num", "numa", "o", "os", "ou", "para", "pela", "pelas", "pelo", "pelos", "por", "pra",
    "qual", "quando", "que", "quem", "se", "seja", "sem", "ser", "seu", "seus", "só",
    "somos", "sou", "sua", "suas", "também", "te", "tem", "têm", "temos", "tenho", "teu",
    "teus", "tu", "tua", "tuas", "um", "uma", "umas", "uns", "você", "vocês", "vos",
})

STOP_ENTITIES: frozenset[str] = frozenset({
    "olá", "oi", "bom dia", "boa tarde", "boa noite", "bem-vindos", "bem-vindo",
    "bem vindos", "bem vindo", "gente", "pessoal", "todos", "amém", "hoje",
    "então", "aqui", "agora", "olha", "né", "tá", "ok", "certo", "vamos",
})

_PUNCT_COUNT_RE: re.Pattern[str] = re.compile(r"[.!?]")
_WORD_TOKEN_RE: re.Pattern[str] = re.compile(r"[a-zA-ZÀ-ÿ0-9_-]{2,}")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger: logging.Logger = logging.getLogger(__name__)

SCRIPT_DIR: Path = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")


def _load_pt_stopwords() -> set[str]:
    """Load Portuguese stopwords from NLTK if available, merged with built-in defaults."""
    stopwords_set = set(BUILTIN_PT_STOPWORDS)
    try:
        stopwords_set.update(w.lower() for w in nltk.corpus.stopwords.words("portuguese"))
    except LookupError:
        pass
    return stopwords_set


# --- Heuristic Engine ---


class HeuristicProcessor:
    """Local NLP heuristic processor for generating structured RAG documents."""

    def __init__(self, model_name: str = "pt_core_news_sm") -> None:
        """Initializes spaCy model, YAKE extractors, PT-BR stopwords, and TextTiling fallback."""
        logger.info(f"Loading spaCy model: {model_name}...")
        self.nlp = spacy.load(
            model_name,
            disable=["tagger", "morphologizer", "lemmatizer", "attribute_ruler", "parser"],
        )
        self.nlp.add_pipe("sentencizer")
        self.pt_stopwords: set[str] = _load_pt_stopwords()
        self.kw_extractor = yake.KeywordExtractor(
            lan="pt", n=3, dedupLim=0.9, top=12, stopwords=self.pt_stopwords
        )
        self.sec_kw_extractor = yake.KeywordExtractor(
            lan="pt", n=2, dedupLim=0.85, top=6, stopwords=self.pt_stopwords
        )
        self.tt_tokenizer = TextTilingTokenizer(stopwords=list(self.pt_stopwords))

    def _is_meaningful_phrase(self, phrase: str) -> bool:
        """Return True if phrase is not solely greetings/stopwords and has useful length."""
        cleaned = phrase.strip(" .,;:!?\"'()[]{}")
        if len(cleaned) < 2:
            return False
        lower = cleaned.lower()
        if lower in STOP_ENTITIES or lower in self.pt_stopwords:
            return False
        words = [w.lower() for w in _WORD_TOKEN_RE.findall(lower)]
        return any(w not in self.pt_stopwords and w not in STOP_ENTITIES for w in words)

    def _extract_keywords(self, text: str, limit: int = 8) -> list[str]:
        """Extract top non-noise keywords using YAKE."""
        raw = [kw[0] for kw in self.kw_extractor.extract_keywords(text)]
        filtered: list[str] = []
        seen: set[str] = set()
        for kw in raw:
            if not self._is_meaningful_phrase(kw):
                continue
            key = kw.lower()
            if key not in seen:
                seen.add(key)
                filtered.append(kw)
            if len(filtered) >= limit:
                break
        return filtered

    def _extract_entities(self, doc: spacy.tokens.Doc) -> list[str]:
        """Extract unique meaningful entities (ORG, PER, LOC) preserving order."""
        unique_entities: list[str] = []
        seen: set[str] = set()

        for ent in doc.ents:
            if ent.label_ not in {"ORG", "PER", "LOC"}:
                continue
            candidate = ent.text.strip(" .,;:!?\"'()[]{}")
            if not self._is_meaningful_phrase(candidate):
                continue
            key = candidate.lower()
            if key not in seen:
                seen.add(key)
                unique_entities.append(candidate)
            if len(unique_entities) >= 5:
                break

        return unique_entities

    def _build_sentences(
        self,
        text: str,
        doc: spacy.tokens.Doc,
        segments: Optional[Sequence[TimedSegment]] = None,
    ) -> list[str]:
        """
        Split text into sentences, falling back to segment pauses or fixed word windows
        when auto-generated captions lack punctuation.
        """
        words = text.split()
        if not words:
            return []

        punct_count = len(_PUNCT_COUNT_RE.findall(text))
        is_unpunctuated = len(words) >= 30 and (punct_count == 0 or (len(words) / punct_count) > 40)

        if not is_unpunctuated:
            sents = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            if len(sents) > 1 or len(words) < 40:
                return sents

        # Fallback for unpunctuated captions: group by segment pause >= 1.5s or ~25 words
        if segments and len(segments) > 1:
            grouped: list[str] = []
            buf: list[str] = []
            buf_words = 0
            prev_end: Optional[float] = None
            for seg in segments:
                seg_text = seg.text.strip()
                if not seg_text:
                    continue
                gap = (seg.start_seconds - prev_end) if prev_end is not None else 0.0
                if buf and (gap >= 1.5 or buf_words >= UNPUNCTUATED_WORDS_PER_SENTENCE):
                    grouped.append(" ".join(buf))
                    buf = []
                    buf_words = 0
                buf.append(seg_text)
                buf_words += len(seg_text.split())
                prev_end = seg.end_seconds
            if buf:
                grouped.append(" ".join(buf))
            if grouped:
                return grouped

        return [
            " ".join(words[i : i + UNPUNCTUATED_WORDS_PER_SENTENCE])
            for i in range(0, len(words), UNPUNCTUATED_WORDS_PER_SENTENCE)
        ]

    def _compute_adjacent_similarities(self, blocks: list[str]) -> list[float]:
        """Compute TF-IDF cosine similarity between consecutive sentence blocks using numpy."""
        if len(blocks) < 2:
            return []

        tokenized_blocks: list[list[str]] = []
        df: Counter[str] = Counter()
        for blk in blocks:
            tokens = [
                t.lower()
                for t in _WORD_TOKEN_RE.findall(blk)
                if t.lower() not in self.pt_stopwords
            ]
            tokenized_blocks.append(tokens)
            for unique_tok in set(tokens):
                df[unique_tok] += 1

        vocab = {tok: idx for idx, tok in enumerate(df.keys())}
        if not vocab:
            return [1.0] * (len(blocks) - 1)

        n_blocks = len(blocks)
        matrix = np.zeros((n_blocks, len(vocab)), dtype=np.float32)
        for row_idx, tokens in enumerate(tokenized_blocks):
            if not tokens:
                continue
            tf = Counter(tokens)
            total = len(tokens)
            for tok, count in tf.items():
                col_idx = vocab[tok]
                idf = math.log((1 + n_blocks) / (1 + df[tok])) + 1.0
                matrix[row_idx, col_idx] = (count / total) * idf

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = matrix / norms

        sims: list[float] = []
        for idx in range(n_blocks - 1):
            sims.append(float(np.dot(normalized[idx], normalized[idx + 1])))
        return sims

    def _segment_content(
        self,
        text: str,
        doc: spacy.tokens.Doc,
        segments: Optional[Sequence[TimedSegment]] = None,
    ) -> list[str]:
        """
        Segment text into cohesive 350-600 word sections using TF-IDF cosine similarity valleys,
        with PT-BR TextTiling fallback when applicable.
        """
        sentences = self._build_sentences(text, doc, segments=segments)
        if not sentences:
            return []

        total_words = sum(len(s.split()) for s in sentences)
        if total_words <= TARGET_MAX_SECTION_WORDS:
            return [" ".join(sentences)]

        # Group sentences into small ~80-word blocks for semantic boundary detection
        blocks: list[str] = []
        buf: list[str] = []
        buf_words = 0
        for sent in sentences:
            buf.append(sent)
            buf_words += len(sent.split())
            if buf_words >= 80:
                blocks.append(" ".join(buf))
                buf = []
                buf_words = 0
        if buf:
            blocks.append(" ".join(buf))

        if len(blocks) <= 2:
            return [" ".join(blocks)]

        sims = self._compute_adjacent_similarities(blocks)
        mean_sim = float(np.mean(sims)) if sims else 1.0
        std_sim = float(np.std(sims)) if sims else 0.0
        drop_threshold = mean_sim - 0.5 * std_sim

        sections: list[str] = []
        current_blocks: list[str] = []
        current_words = 0

        for idx, blk in enumerate(blocks):
            blk_words = len(blk.split())
            current_blocks.append(blk)
            current_words += blk_words

            if idx >= len(blocks) - 1:
                break

            is_valley = sims[idx] <= drop_threshold
            if (current_words >= TARGET_MIN_SECTION_WORDS and is_valley) or (
                current_words >= TARGET_MAX_SECTION_WORDS
            ):
                sections.append(" ".join(current_blocks))
                current_blocks = []
                current_words = 0

        if current_blocks:
            tail = " ".join(current_blocks)
            if sections and len(tail.split()) < 120:
                sections[-1] = f"{sections[-1]} {tail}"
            else:
                sections.append(tail)

        if len(sections) <= 1 and len(blocks) >= 6:
            try:
                tt_sections = self.tt_tokenizer.tokenize("\n\n".join(blocks))
                if len(tt_sections) > 1:
                    return [re.sub(r"\s+", " ", sec).strip() for sec in tt_sections if sec.strip()]
            except Exception:
                pass

        return sections

    def _estimate_section_timestamps(
        self,
        sections: list[str],
        segments: Optional[Sequence[TimedSegment]],
    ) -> list[Optional[str]]:
        """Map each section to its starting timestamp using timed segments when available."""
        if not segments:
            return [None] * len(sections)

        total_seg_words = sum(max(1, len(seg.text.split())) for seg in segments)
        cumulative_words: list[tuple[int, float]] = []
        running = 0
        for seg in segments:
            cumulative_words.append((running, seg.start_seconds))
            running += max(1, len(seg.text.split()))

        total_sec_words = max(1, sum(len(sec.split()) for sec in sections))
        timestamps: list[Optional[str]] = []
        word_cursor = 0

        for idx, sec in enumerate(sections):
            if idx == 0:
                timestamps.append(format_timestamp(segments[0].start_seconds))
            else:
                target_seg_word = int((word_cursor / total_sec_words) * total_seg_words)
                matched_sec = segments[0].start_seconds
                for seg_word_start, seg_start_sec in cumulative_words:
                    if seg_word_start <= target_seg_word:
                        matched_sec = seg_start_sec
                    else:
                        break
                timestamps.append(format_timestamp(matched_sec))
            word_cursor += len(sec.split())

        return timestamps

    def _build_executive_summary(self, sentences: list[str], title: str, main_topics: list[str]) -> str:
        """Build a concise 1-2 sentence executive summary without greeting noise."""
        informative: list[str] = []
        for sent in sentences:
            lower = sent.lower()
            if len(informative) == 0 and any(g in lower for g in ("olá a todos", "bem-vindos", "bom dia", "boa noite")):
                if len(sentences) > 1:
                    continue
            informative.append(sent.strip())
            if len(" ".join(informative).split()) >= 45 or len(informative) >= 2:
                break

        if informative:
            return " ".join(informative)
        topics_text = ", ".join(main_topics) if main_topics else "temas estratégicos e bíblicos"
        return f"Transcrição estruturada de {title} abordando {topics_text}."

    def process_to_document(
        self,
        text: str,
        meta: VideoMetadata | dict[str, Any],
        segments: Optional[Sequence[TimedSegment]] = None,
    ) -> RagDocument:
        """Execute full local NLP pipeline and return a structured RagDocument."""
        doc = self.nlp(text)
        keywords = self._extract_keywords(text, limit=8)
        entities = self._extract_entities(doc)

        main_topics = list(dict.fromkeys([*entities, *keywords[:3]]))[:4]
        if not main_topics:
            main_topics = ["Conteúdo Geral"]

        sentences = self._build_sentences(text, doc, segments=segments)
        sections_text = self._segment_content(text, doc, segments=segments)
        section_timestamps = self._estimate_section_timestamps(sections_text, segments)

        title = meta.title if isinstance(meta, VideoMetadata) else str(meta.get("title", "Documento"))
        event_date = (
            meta.event_date if isinstance(meta, VideoMetadata) else str(meta.get("event_date", "N/A"))
        )

        rag_sections: list[RagSection] = []
        all_refs = extract_biblical_references(text)

        for idx, sec_text in enumerate(sections_text):
            sec_keywords = [
                kw[0]
                for kw in self.sec_kw_extractor.extract_keywords(sec_text)
                if self._is_meaningful_phrase(kw[0])
            ]
            sec_title = sec_keywords[0].capitalize() if sec_keywords else f"Seção Temática {idx + 1}"
            tags = sec_keywords[:4] if sec_keywords else [t.replace(" ", "") for t in main_topics[:2]]
            sec_refs = extract_biblical_references(sec_text)

            topic_hint = ", ".join(sec_keywords[:3]) if sec_keywords else ", ".join(main_topics[:2])
            date_clause = f" ({event_date})" if event_date != "N/A" else ""
            context_prefix = (
                f"Trecho de '{title}'{date_clause}, tratando sobre {topic_hint}."
            )

            rag_sections.append(
                RagSection(
                    title=sec_title,
                    start_timestamp=section_timestamps[idx] if idx < len(section_timestamps) else None,
                    context_prefix=context_prefix,
                    tags=tags,
                    biblical_references=sec_refs,
                    content=sec_text.strip(),
                )
            )

        return RagDocument(
            main_topics=main_topics,
            key_terminology=keywords,
            target_audience="Líderes, Ekklezia, Mesa do Conselho.",
            executive_summary=self._build_executive_summary(sentences, title, main_topics),
            biblical_references=all_refs,
            sections=rag_sections,
        )

    def process(
        self,
        text: str,
        meta: VideoMetadata | dict[str, Any],
        segments: Optional[Sequence[TimedSegment]] = None,
        original_content: Optional[str] = None,
        append_original: bool = True,
    ) -> str:
        """Executes full NLP pipeline and renders the final Markdown document."""
        rag_doc = self.process_to_document(text, meta, segments=segments)
        return render_markdown(
            doc=rag_doc,
            meta=meta,
            original_content=original_content if original_content is not None else text,
            append_original=append_original,
        )


# --- File Operations & Orchestration ---


def format_duration(seconds: float) -> str:
    """Formats seconds into a human-readable duration string."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    if minutes < 60:
        return f"{minutes}m {remaining_seconds}s"
    hours = int(minutes // 60)
    remaining_minutes = int(minutes % 60)
    return f"{hours}h {remaining_minutes}m {remaining_seconds}s"


def get_files_to_process(
    input_dir: str | Path,
    specific_files: Optional[Sequence[str]] = None,
    recursive: bool = False,
) -> list[Path]:
    """Filters files in directory based on extension and exclusion set."""
    return resolve_input_files(
        base_dir=input_dir,
        legacy_files=specific_files,
        recursive=recursive,
    )


def _read_file_content(file_path: Path) -> str:
    """Reads file content and applies initial cleaning for SRT or VTT files."""
    clean_text, _ = read_transcript_file(file_path)
    return clean_text


def _save_rag_result(output_path: Path, markdown_text: str) -> None:
    """Saves final RAG markdown document to disk."""
    output_path.write_text(markdown_text, encoding="utf-8")


def process_single_file(
    file_path: Path,
    output_dir: Path,
    rules: Sequence[Rule],
    processor: HeuristicProcessor,
    *,
    force: bool = False,
    export_jsonl_flag: bool = False,
    append_original: bool = True,
) -> Path | None:
    """Processes a single transcript file and saves its RAG Markdown (and optional JSONL)."""
    output_path = output_dir / f"{file_path.stem}_rag.md"
    if not force and output_path.exists():
        logger.info(f"Skipping (already processed): {file_path.name}")
        return output_path

    try:
        logger.info(f"Processing: {file_path.name}")
        original_clean_content, segments = read_transcript_file(file_path)
        if not original_clean_content.strip():
            logger.warning(f"Empty transcript file: {file_path.name}")
            return None

        # Sanitize and enforce rules.txt BEFORE NLP extraction and segmentation
        clean_content = sanitize_transcript_text(
            original_clean_content,
            custom_rules=rules,
        )
        metadata = extract_metadata_from_filename(file_path.name)

        rag_doc = processor.process_to_document(clean_content, metadata, segments=segments)
        markdown_output = render_markdown(
            doc=rag_doc,
            meta=metadata,
            original_content=original_clean_content,
            append_original=append_original,
        )
        _save_rag_result(output_path, markdown_output)
        logger.info(f"Saved: {output_path}")

        if export_jsonl_flag:
            jsonl_path = output_path.with_suffix(".jsonl")
            export_jsonl(doc=rag_doc, meta=metadata, output_path=jsonl_path)
            logger.info(f"Exported JSONL: {jsonl_path}")

        return output_path
    except Exception as exc:
        logger.error(f"Error processing {file_path.name}: {exc}", exc_info=True)
        return None


def _parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Configures and parses CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Processador local heurístico de transcrições para RAG (spaCy + YAKE + Chunking Semântico).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemplos de uso:\n"
            "  rag-processor                                   # Pasta atual (motor local)\n"
            "  rag-processor *.vtt                             # Máscara de arquivos\n"
            "  rag-processor pasta*/*.vtt                      # Máscara de pastas e arquivos\n"
            "  rag-processor ./transcricoes -r                 # Pasta inteira (recursivo)\n"
            "  rag-processor **/*.vtt -o ./saida --export-jsonl\n"
            "  rag-processor --ai ./transcricoes -r            # Aciona o motor Gemini (ou use `rag-gemini`)"
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        metavar="ENTRADA",
        help="Arquivos, pastas ou máscaras (ex: *.vtt, pasta*/*.srt, **/*.vtt). Padrão: pasta atual.",
    )
    parser.add_argument("-o", "--output", help="Diretório de saída (padrão: mesma pasta de cada arquivo)")
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Busca subpastas recursivamente ao informar diretórios",
    )
    parser.add_argument("--rules", default="rules.txt", help="Caminho para o arquivo de regras")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocessa arquivos mesmo que o _rag.md de saída já exista",
    )
    parser.add_argument(
        "--export-jsonl",
        action="store_true",
        help="Exporta também chunks limpos em formato .jsonl para bancos vetoriais",
    )
    parser.add_argument(
        "--no-append-raw",
        action="store_true",
        help="Omite a seção final com a transcrição completa original no arquivo .md",
    )
    parser.add_argument("--dir", default=None, help="(Opcional) Diretório base de entrada")
    parser.add_argument("--files", nargs="+", help="(Legado) Filtros de arquivos específicos")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main entry point coordinating local heuristic RAG processing."""
    args = _parse_arguments(argv)

    if args.dir is not None and not Path(args.dir).exists():
        logger.error(f"Input directory does not exist: {args.dir}")
        return 1

    files_to_process = resolve_input_files(
        targets=args.inputs,
        base_dir=args.dir,
        legacy_files=args.files,
        recursive=args.recursive,
    )
    if not files_to_process:
        logger.info("No files found to process.")
        return 0

    explicit_output_dir: Optional[Path] = Path(args.output) if args.output else None
    if explicit_output_dir is not None:
        explicit_output_dir.mkdir(parents=True, exist_ok=True)

    rules = load_rules(args.rules, base_dir=SCRIPT_DIR)
    processor = HeuristicProcessor()

    logger.info(f"Processing {len(files_to_process)} files heuristically...")
    start_time = time.perf_counter()

    for file_path in files_to_process:
        target_output_dir = explicit_output_dir if explicit_output_dir is not None else file_path.parent
        target_output_dir.mkdir(parents=True, exist_ok=True)
        process_single_file(
            file_path,
            target_output_dir,
            rules,
            processor,
            force=args.force,
            export_jsonl_flag=args.export_jsonl,
            append_original=not args.no_append_raw,
        )

    elapsed = time.perf_counter() - start_time
    logger.info(f"Batch completed in {format_duration(elapsed)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
