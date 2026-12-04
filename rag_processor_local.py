#!/usr/bin/env python3
"""
RAG Processor Local - NLP Heuristic Video Transcript Transformer
================================================================
Automates the adaptation of video transcripts for RAG using local NLP heuristics.
Uses spaCy for NER/sentencizer, YAKE for keyword extraction, and TextTiling for segmentation.
Maintains terminology rules (Sete Montes, Ekklezia, etc.) without external paid APIs.
"""

from __future__ import annotations

import argparse
import html
import logging
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import nltk
from nltk.tokenize.texttiling import TextTilingTokenizer
import spacy
import yake
from file_resolver import EXCLUDED_FILES, SUPPORTED_EXTENSIONS, resolve_input_files
from text_cleaner import sanitize_transcript_text

# --- Constants & Configuration ---

MONTHS_PT: dict[str, str] = {
    "Jan": "Janeiro", "Fev": "Fevereiro", "Mar": "Março", "Abr": "Abril",
    "Mai": "Maio", "Jun": "Junho", "Jul": "Julho", "Ago": "Agosto",
    "Set": "Setembro", "Out": "Outubro", "Nov": "Novembro", "Dez": "Dezembro",
    "1": "Janeiro", "2": "Fevereiro", "3": "Março", "4": "Abril",
    "5": "Maio", "6": "Junho", "7": "Julho", "8": "Agosto",
    "9": "Setembro", "10": "Outubro", "11": "Novembro", "12": "Dezembro",
}

HTML_TAG_PATTERN: re.Pattern[str] = re.compile(r"<[^>]*>")
VTT_HEADER_BLOCK_PATTERN: re.Pattern[str] = re.compile(
    r"^(?:WEBVTT|NOTE|STYLE|REGION)(?:\s|$)",
    re.IGNORECASE,
)
FILENAME_CLEAN_SUFFIX_PATTERN: re.Pattern[str] = re.compile(
    r"(?:\s+Transcrição)?(?:\.[a-z]{2}(?:-[A-Za-z]{2,4})?)?\.(?:txt|srt|vtt)$",
    re.IGNORECASE,
)
MONTH_YEAR_PATTERN: re.Pattern[str] = re.compile(
    r"(Jan|Fev|Mar|Abr|Mai|Jun|Jul|Ago|Set|Out|Nov|Dez)\s+(\d{4})",
    re.IGNORECASE,
)
YOUTUBE_ID_PATTERN: re.Pattern[str] = re.compile(r"(?:\[|[-_])([a-zA-Z0-9_-]{11})(?:\])?$")
FILLER_WORDS_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:ne|então|tipo|sabe|pra|tá|gente)\b",
    re.IGNORECASE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger: logging.Logger = logging.getLogger(__name__)

SCRIPT_DIR: Path = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")


# --- Data Structures ---

@dataclass(slots=True)
class Rule:
    """Terminology replacement rule."""

    original: str
    replacement: str
    is_regex: bool = False
    compiled_pattern: Optional[re.Pattern[str]] = None

    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-like subscripting for backward compatibility."""
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        """Check if attribute exists and is not None."""
        return hasattr(self, key) and getattr(self, key) is not None


@dataclass(slots=True)
class VideoMetadata:
    """Metadata extracted from video transcript filenames."""

    title: str
    event_date: str = "N/A"
    video_id: str = "N/A"

    def __getitem__(self, key: str) -> str:
        """Allow dictionary-like subscripting for backward compatibility."""
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def to_dict(self) -> dict[str, str]:
        """Convert metadata instance to a dictionary."""
        return {
            "title": self.title,
            "event_date": self.event_date,
            "video_id": self.video_id,
        }


# --- SRT Parsing & Text Normalization ---

def _parse_srt_blocks(content: str) -> list[str]:
    """Extracts clean text blocks from SRT subtitle content, removing HTML tags."""
    blocks: list[str] = []
    for block in content.split("\n\n"):
        arrow_idx = block.find("-->")
        if arrow_idx != -1:
            eol_idx = block.find("\n", arrow_idx)
            if eol_idx != -1:
                text_block = block[eol_idx + 1:].strip()
                text_block = HTML_TAG_PATTERN.sub("", text_block)
                if text_block:
                    blocks.append(text_block)
    return blocks


def _handle_simple_repetition(prev_text: str, curr_text: str) -> str | None:
    """Returns the new part of the text if it is a simple repetition; otherwise None."""
    if curr_text.startswith(prev_text):
        return curr_text[len(prev_text):].strip()
    return None


def _handle_partial_overlap(prev_text: str, curr_text: str) -> list[str]:
    """Identifies partial line-by-line overlaps and returns unique lines."""
    prev_lines = [line.strip() for line in prev_text.split("\n") if line.strip()]
    curr_lines = [line.strip() for line in curr_text.split("\n") if line.strip()]
    start_idx = 0

    if prev_lines and curr_lines:
        if curr_lines[0] == prev_lines[-1]:
            start_idx = 1
        elif len(prev_lines) < len(curr_lines) and curr_lines[:len(prev_lines)] == prev_lines:
            start_idx = len(prev_lines)

    return curr_lines[start_idx:]


def _deduplicate_srt_lines(blocks: list[str]) -> list[str]:
    """Removes duplicate lines and repetitions in rollup-style subtitles."""
    if not blocks:
        return []

    cleaned_lines: list[str] = [blocks[0]]
    for i in range(1, len(blocks)):
        prev_text = blocks[i - 1]
        curr_text = blocks[i]

        new_part = _handle_simple_repetition(prev_text, curr_text)
        if new_part is not None:
            if new_part:
                cleaned_lines.append(new_part)
            continue

        unique_lines = _handle_partial_overlap(prev_text, curr_text)
        cleaned_lines.extend(unique_lines)

    return cleaned_lines


def clean_srt_content(content: str) -> str:
    """Cleans SRT content by removing timestamps and deduplicating rollup text."""
    normalized_content = content.replace("\r\n", "\n")
    blocks = _parse_srt_blocks(normalized_content)
    cleaned_lines = _deduplicate_srt_lines(blocks)
    return " ".join(cleaned_lines)


def _parse_vtt_blocks(content: str) -> list[str]:
    """Extracts clean text blocks from WebVTT (.vtt) content."""
    blocks: list[str] = []
    for block in re.split(r"\n{2,}", content):
        lines = [line for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if VTT_HEADER_BLOCK_PATTERN.match(lines[0].strip()):
            continue

        arrow_idx = block.find("-->")
        if arrow_idx == -1:
            continue
        eol_idx = block.find("\n", arrow_idx)
        if eol_idx == -1:
            continue

        raw_text = block[eol_idx + 1:].strip()
        raw_text = HTML_TAG_PATTERN.sub("", raw_text)
        raw_text = html.unescape(raw_text).replace("\xa0", " ")
        cleaned_block_lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in raw_text.split("\n")
            if line.strip()
        ]
        if cleaned_block_lines:
            blocks.append("\n".join(cleaned_block_lines))
    return blocks


def clean_vtt_content(content: str) -> str:
    """Cleans WebVTT (.vtt) content by removing headers, timestamps, tags, and rollup duplicates."""
    normalized_content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = _parse_vtt_blocks(normalized_content)
    cleaned_lines = _deduplicate_srt_lines(blocks)
    return re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()


# --- Terminology & Rules ---

def _parse_rule_line(line: str) -> Rule | None:
    """Parses a single line from the rules file into a Rule instance."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None

    is_regex = stripped.startswith("REGEX:")
    if is_regex:
        stripped = stripped[6:].strip()

    if "->" not in stripped:
        return None

    parts = stripped.split("->", 1)
    original = parts[0].strip()
    replacement = parts[1].strip()

    compiled_pattern: Optional[re.Pattern[str]] = None
    if is_regex:
        try:
            compiled_pattern = re.compile(original)
        except re.error as e:
            logger.error(f"Failed to compile regex rule '{original}': {e}")
            return None

    return Rule(
        original=original,
        replacement=replacement,
        is_regex=is_regex,
        compiled_pattern=compiled_pattern,
    )


def load_rules(rules_path: str | Path = "rules.txt") -> list[Rule]:
    """Loads terminology replacement rules from a configuration file."""
    path = Path(rules_path)
    if not path.is_absolute():
        path = SCRIPT_DIR / path

    if not path.exists():
        logger.warning(f"Rules file not found: {path}")
        return []

    rules: list[Rule] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                rule = _parse_rule_line(line)
                if rule is not None:
                    rules.append(rule)
        return rules
    except OSError as e:
        logger.error(f"Error loading rules from {path}: {e}")
        return []


def enforce_terminology(text: str, rules: Sequence[Rule | dict[str, Any]]) -> str:
    """Applies terminology replacements to the input text based on defined rules."""
    result = text
    for rule in rules:
        is_regex = rule.is_regex if isinstance(rule, Rule) else rule.get("is_regex", False)
        if is_regex:
            pattern = rule.compiled_pattern if isinstance(rule, Rule) else rule.get("compiled_pattern")
            if pattern is not None:
                try:
                    replacement = rule.replacement if isinstance(rule, Rule) else rule["replacement"]
                    result = pattern.sub(replacement, result)
                except re.error as e:
                    orig = rule.original if isinstance(rule, Rule) else rule.get("original", "")
                    logger.error(f"Error applying regex rule '{orig}': {e}")
        else:
            orig = rule.original if isinstance(rule, Rule) else rule["original"]
            replacement = rule.replacement if isinstance(rule, Rule) else rule["replacement"]
            result = result.replace(orig, replacement)
    return result


# --- Metadata Extraction ---

def _extract_event_date(clean_name: str) -> str:
    """Extracts and formats event date from a cleaned filename."""
    match = MONTH_YEAR_PATTERN.search(clean_name)
    if not match:
        return "N/A"

    month_abbr = match.group(1).capitalize()[:3]
    year = match.group(2)
    full_month = MONTHS_PT.get(month_abbr, month_abbr)
    return f"{full_month} de {year}"


def _extract_video_id(clean_name: str) -> str:
    """Extracts 11-character YouTube video ID from a cleaned filename."""
    match = YOUTUBE_ID_PATTERN.search(clean_name)
    return match.group(1) if match else "N/A"


def extract_metadata_from_filename(filename: str) -> VideoMetadata:
    """Extracts title, event date, and video ID from a filename."""
    clean_name = FILENAME_CLEAN_SUFFIX_PATTERN.sub("", filename).strip()
    event_date = _extract_event_date(clean_name)
    video_id = _extract_video_id(clean_name)
    title = clean_name

    if "MasterMind" in clean_name and event_date != "N/A":
        title = f"MasterMind {event_date.replace(' de ', ' ')}"

    return VideoMetadata(title=title, event_date=event_date, video_id=video_id)


# --- Heuristic Engine ---

class HeuristicProcessor:
    """Local NLP heuristic processor for generating structured RAG documents."""

    def __init__(self, model_name: str = "pt_core_news_sm") -> None:
        """Initializes spaCy model, YAKE keyword extractors, and TextTiling tokenizer."""
        logger.info(f"Loading spaCy model: {model_name}...")
        self.nlp = spacy.load(
            model_name,
            disable=["tagger", "morphologizer", "lemmatizer", "attribute_ruler", "parser"],
        )
        self.nlp.add_pipe("sentencizer")
        self.kw_extractor = yake.KeywordExtractor(lan="pt", n=3, dedupLim=0.9, top=10)
        self.sec_kw_extractor = yake.KeywordExtractor(lan="pt", n=2, top=3)
        self.tt_tokenizer = TextTilingTokenizer()

    def clean_filler_words(self, text: str) -> str:
        """Removes common Portuguese spoken filler words via regex."""
        cleaned = FILLER_WORDS_PATTERN.sub("", text)
        return re.sub(r" {2,}", " ", cleaned).strip()

    def _extract_keywords(self, text: str) -> list[str]:
        """Extracts top keywords using YAKE."""
        return [kw[0] for kw in self.kw_extractor.extract_keywords(text)]

    def _extract_entities(self, doc: spacy.tokens.Doc) -> list[str]:
        """Extracts top unique entities (ORG, PER, LOC) preserving appearance order."""
        entities = [
            ent.text for ent in doc.ents if ent.label_ in {"ORG", "PER", "LOC"}
        ]
        return list(dict.fromkeys(entities))[:5]

    def _segment_content(self, doc: spacy.tokens.Doc) -> list[str]:
        """Segments text into sections using TextTiling with paragraph fallback."""
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        if not sentences:
            return []

        paragraphs = [
            " ".join(sentences[i:i + 5]) for i in range(0, len(sentences), 5)
        ]
        segmented_text = "\n\n".join(paragraphs)

        try:
            return self.tt_tokenizer.tokenize(segmented_text)
        except Exception:
            return [segmented_text]

    def _generate_markdown_header(
        self,
        meta: VideoMetadata | dict[str, str],
        entities: list[str],
        keywords: list[str],
    ) -> str:
        """Generates document header and metadata section."""
        now = datetime.now()
        current_date = f"{now.day} de {MONTHS_PT.get(str(now.month), str(now.month))} de {now.year}"
        main_topic = ", ".join(entities) if entities else "Conteúdo Geral"
        key_terms = ", ".join(keywords) if keywords else "N/A"

        return (
            f"# Fonte RAG: {meta['title']}\n\n"
            "## Metadados do Documento\n"
            f"- **ID:** {meta['video_id']}\n"
            f"- **Data da Transcrição:** {current_date}\n"
            f"- **Data do Evento:** {meta['event_date']}\n"
            f"- **Assunto Principal:** {main_topic}\n"
            "- **Público-Alvo:** Líderes, Ekklezia, Mesa do Conselho.\n"
            f"- **Terminologia Chave:** {key_terms}\n\n"
        )

    def _format_section(self, section_idx: int, section_text: str) -> str:
        """Formats a single thematic section with tags and title."""
        sec_keywords = [
            kw[0] for kw in self.sec_kw_extractor.extract_keywords(section_text)
        ]
        title_topic = sec_keywords[0].capitalize() if sec_keywords else "Desenvolvimento"
        tags = " ".join(f"#{kw.replace(' ', '')}" for kw in sec_keywords)

        return (
            f"### Seção {section_idx}: {title_topic}\n"
            f"**Tags:** {tags}\n\n"
            f"{section_text.strip()}\n\n"
        )

    def _generate_markdown_output(
        self,
        meta: VideoMetadata | dict[str, str],
        entities: list[str],
        keywords: list[str],
        sections: list[str],
    ) -> str:
        """Combines header and thematic sections into final markdown."""
        output = [self._generate_markdown_header(meta, entities, keywords), "## Seções Temáticas\n"]
        for idx, section in enumerate(sections, 1):
            output.append(self._format_section(idx, section))
        return "".join(output)

    def process(self, text: str, meta: VideoMetadata | dict[str, str]) -> str:
        """Executes full NLP pipeline: cleaning, extraction, segmentation, and formatting."""
        cleaned_text = self.clean_filler_words(text)
        doc = self.nlp(cleaned_text)

        keywords = self._extract_keywords(cleaned_text)
        entities = self._extract_entities(doc)
        sections = self._segment_content(doc)

        return self._generate_markdown_output(meta, entities, keywords, sections)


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
    content = file_path.read_text(encoding="utf-8-sig")
    suffix = file_path.suffix.lower()
    if suffix == ".srt":
        content = clean_srt_content(content)
    elif suffix == ".vtt":
        content = clean_vtt_content(content)
    return content


def _save_rag_result(output_path: Path, final_text: str, original_content: str) -> None:
    """Saves final RAG markdown and appends original transcription."""
    output_content = f"{final_text}\n\n---\n\n## Transcrição Completa Original\n\n{original_content}"
    output_path.write_text(output_content, encoding="utf-8")


def process_single_file(
    file_path: Path,
    output_dir: Path,
    rules: Sequence[Rule],
    processor: HeuristicProcessor,
) -> Path | None:
    """Processes a single transcript file and saves its RAG version."""
    try:
        output_path = output_dir / f"{file_path.stem}_rag.txt"
        logger.info(f"Processing: {file_path.name}")

        content = _read_file_content(file_path)
        clean_content = sanitize_transcript_text(content)
        metadata = extract_metadata_from_filename(file_path.name)

        processed_text = processor.process(clean_content, metadata)
        final_text = enforce_terminology(processed_text, rules)

        _save_rag_result(output_path, final_text, content)
        logger.info(f"Saved: {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Error processing {file_path.name}: {e}", exc_info=True)
        return None


def _parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Configures and parses CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Processador local heurístico de transcrições para RAG (spaCy + YAKE).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemplos de uso:\n"
            "  python rag_processor_local.py                         # Pasta atual\n"
            "  python rag_processor_local.py *.vtt                   # Máscara de arquivos\n"
            "  python rag_processor_local.py pasta*/*.vtt            # Máscara de pastas e arquivos\n"
            "  python rag_processor_local.py ./transcricoes -r       # Pasta inteira (recursivo)\n"
            "  python rag_processor_local.py **/*.vtt -o ./saida     # Subpastas + diretório de saída"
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

    rules = load_rules(args.rules)
    processor = HeuristicProcessor()

    logger.info(f"Processing {len(files_to_process)} files heuristically...")
    start_time = time.perf_counter()

    for file_path in files_to_process:
        target_output_dir = explicit_output_dir if explicit_output_dir is not None else file_path.parent
        target_output_dir.mkdir(parents=True, exist_ok=True)
        process_single_file(file_path, target_output_dir, rules, processor)

    elapsed = time.perf_counter() - start_time
    logger.info(f"Batch completed in {format_duration(elapsed)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
