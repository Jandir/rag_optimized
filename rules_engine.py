"""Shared terminology rules engine and filename metadata extraction for RAG Processor."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

MONTHS_PT: dict[str, str] = {
    "Jan": "Janeiro", "Fev": "Fevereiro", "Mar": "Março", "Abr": "Abril",
    "Mai": "Maio", "Jun": "Junho", "Jul": "Julho", "Ago": "Agosto",
    "Set": "Setembro", "Out": "Outubro", "Nov": "Novembro", "Dez": "Dezembro",
    "1": "Janeiro", "2": "Fevereiro", "3": "Março", "4": "Abril",
    "5": "Maio", "6": "Junho", "7": "Julho", "8": "Agosto",
    "9": "Setembro", "10": "Outubro", "11": "Novembro", "12": "Dezembro",
}

FILENAME_CLEAN_SUFFIX_PATTERN: re.Pattern[str] = re.compile(
    r"(?:\s+Transcrição)?(?:\.[a-z]{2}(?:-[A-Za-z]{2,4})?)?\.(?:txt|srt|vtt)$",
    re.IGNORECASE,
)
EVENT_DATE_PATTERN: re.Pattern[str] = re.compile(
    r"(Jan|Fev|Mar|Abr|Mai|Jun|Jul|Ago|Set|Out|Nov|Dez)\s+(\d{4})",
    re.IGNORECASE,
)
VIDEO_ID_PATTERN: re.Pattern[str] = re.compile(r"(?:\[|[-_])([a-zA-Z0-9_-]{11})(?:\])?$")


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
        """Convert metadata instance to a plain dictionary."""
        return {
            "title": self.title,
            "event_date": self.event_date,
            "video_id": self.video_id,
        }


def _parse_rule_line(line: str) -> Optional[Rule]:
    """Parse a single line from a terminology rules file into a Rule instance."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None

    is_regex = stripped.startswith("REGEX:")
    if is_regex:
        stripped = stripped[6:].strip()

    if "->" not in stripped:
        return None

    original, replacement = (part.strip() for part in stripped.split("->", 1))
    compiled_pattern: Optional[re.Pattern[str]] = None
    if is_regex:
        try:
            compiled_pattern = re.compile(original)
        except re.error as exc:
            logger.error(f"Erro ao compilar regex '{original}': {exc}")
            return None

    return Rule(
        original=original,
        replacement=replacement,
        is_regex=is_regex,
        compiled_pattern=compiled_pattern,
    )


def load_rules(
    rules_path: str | Path = "rules.txt",
    base_dir: Optional[Path] = None,
) -> list[Rule]:
    """Load terminology replacement rules from a configuration file."""
    path = Path(rules_path)
    if not path.is_absolute():
        root = base_dir if base_dir is not None else Path(__file__).resolve().parent
        path = root / path

    if not path.exists():
        logger.warning(f"Arquivo de regras não encontrado: {path}")
        return []

    rules: list[Rule] = []
    try:
        with path.open("r", encoding="utf-8") as file_obj:
            for line in file_obj:
                rule = _parse_rule_line(line)
                if rule is not None:
                    rules.append(rule)
        return rules
    except OSError as exc:
        logger.error(f"Erro ao carregar regras em {path}: {exc}")
        return []


def enforce_terminology(text: str, rules: Sequence[Rule | dict[str, Any]]) -> str:
    """Apply literal and regex terminology replacements to the input text."""
    if not text or not rules:
        return text

    result = text
    for rule in rules:
        is_regex = rule.is_regex if isinstance(rule, Rule) else rule.get("is_regex", False)
        if is_regex:
            pattern = rule.compiled_pattern if isinstance(rule, Rule) else rule.get("compiled_pattern")
            if pattern is not None:
                try:
                    replacement = rule.replacement if isinstance(rule, Rule) else rule["replacement"]
                    result = pattern.sub(replacement, result)
                except re.error as exc:
                    orig = rule.original if isinstance(rule, Rule) else rule.get("original", "")
                    logger.error(f"Erro em Regex '{orig}': {exc}")
        else:
            orig = rule.original if isinstance(rule, Rule) else rule["original"]
            replacement = rule.replacement if isinstance(rule, Rule) else rule["replacement"]
            if orig in result:
                result = result.replace(orig, replacement)
    return result


def _extract_event_date(clean_name: str) -> str:
    """Extract and format the event date from a cleaned transcript filename."""
    match = EVENT_DATE_PATTERN.search(clean_name)
    if not match:
        return "N/A"

    month_abbr = match.group(1).capitalize()[:3]
    year = match.group(2)
    full_month = MONTHS_PT.get(month_abbr, month_abbr)
    return f"{full_month} de {year}"


def _extract_video_id(clean_name: str) -> str:
    """Extract an 11-character YouTube video ID from a cleaned transcript filename."""
    match = VIDEO_ID_PATTERN.search(clean_name)
    return match.group(1) if match else "N/A"


def extract_metadata_from_filename(filename: str) -> VideoMetadata:
    """Extract title, formatted event date, and YouTube video ID from a filename."""
    clean_name = FILENAME_CLEAN_SUFFIX_PATTERN.sub("", filename).strip()
    event_date = _extract_event_date(clean_name)
    video_id = _extract_video_id(clean_name)
    title = clean_name

    if "MasterMind" in clean_name and event_date != "N/A":
        title = f"MasterMind {event_date.replace(' de ', ' ')}"

    return VideoMetadata(title=title, event_date=event_date, video_id=video_id)
