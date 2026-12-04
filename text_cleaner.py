"""
Text Cleaner Module for RAG Processor
=====================================
Modular utilities to clean and sanitize raw audio/video transcripts.
Reduces spoken noise, removes verbal fillers cleanly, standardizes biblical references,
and enforces canonical terminology before text is fed to LLM or local RAG pipelines.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from rules_engine import enforce_terminology

# Dicionário padrão de correções teológicas e nomes comumente mal transcritos
DEFAULT_THEOLOGICAL_MAPPING: dict[str, str] = {
    r"\brema\b": "Rhema",
    r"\bsete montes\b": "Sete Montes",
    r"\bimparti[çc][ãa]o\b": "Impartição",
    r"\bpater\s*nidade\b": "Paternidade",
    r"\bpiter\s+uagner\b": "Peter Wagner",
    r"\bcris\s+valoton\b": "Kris Vallotton",
    r"\bguilen\b": "Guillen",
    r"\bdeboraguillen\b": "Débora Guillen",
    r"\bdeus\b": "Deus",
    r"\bjesus\b": "Jesus",
    r"\besp[íi]rito\s+santo\b": "Espírito Santo",
    r"\bsenhor\b": "Senhor",
    r"\bmuitas?\s+das\s+vezes\b": "muitas vezes",
    r"\bshamar\b": "Shamar",
    r"\bshabat\b": "Shabbat",
    r"\bxalom\b": "Shalom",
}

# Vícios de linguagem e ruídos frequentes da fala (sem remover palavras gramaticais reais como "pra", "gente", "então")
DEFAULT_FILLER_PATTERNS: list[str] = [
    r"\btipo\s+assim\b,?",
    r"\bolha\s+s[óo]\b,?",
    r"\bam[ée]m\?\s*am[ée]m\?",
    r",?\s*\bentende(?:\?|\b)",
    r"\bolha\s+aqu[ii]\b,?",
    r"\bda[íi]\s+que\b",
    r",?\s*\bsabe(?:\?|\b)",
]

# Lista canônica de livros da Bíblia (PT-BR) para padronização de referências faladas
BIBLE_BOOKS: list[str] = [
    "Gênesis", "Êxodo", "Levítico", "Números", "Deuteronômio", "Josué", "Juízes", "Rute",
    "1 Samuel", "2 Samuel", "Samuel", "1 Reis", "2 Reis", "Reis", "1 Crônicas", "2 Crônicas", "Crônicas",
    "Esdras", "Neemias", "Ester", "Jó", "Salmos", "Salmo", "Provérbios", "Eclesiastes", "Cantares",
    "Isaías", "Jeremias", "Lamentações", "Ezequiel", "Daniel", "Oséias", "Joel", "Amós", "Obadias",
    "Jonas", "Miqueias", "Naum", "Habacuque", "Sofonias", "Ageu", "Zacarias", "Malaquias",
    "Mateus", "Marcos", "Lucas", "João", "Atos", "Romanos", "1 Coríntios", "2 Coríntios", "Coríntios",
    "Gálatas", "Efésios", "Filipenses", "Colossenses", "1 Tessalonicenses", "2 Tessalonicenses",
    "Tessalonicenses", "1 Timóteo", "2 Timóteo", "Timóteo", "Tito", "Filemom", "Hebreus", "Tiago",
    "1 Pedro", "2 Pedro", "Pedro", "1 João", "2 João", "3 João", "Judas", "Apocalipse",
]

# Expressões compiladas para performance
_COMPILED_THEOLOGICAL: list[tuple[re.Pattern[str], str]] = [
    (re.compile(pat, re.IGNORECASE), repl) for pat, repl in DEFAULT_THEOLOGICAL_MAPPING.items()
]

_COMPILED_FILLERS: list[re.Pattern[str]] = [
    re.compile(pat, re.IGNORECASE) for pat in DEFAULT_FILLER_PATTERNS
]

_NE_QUESTION_RE: re.Pattern[str] = re.compile(r",?\s*\bn[eé]\?(?=\s|$|[.!,;:])", re.IGNORECASE)
_NE_WORD_RE: re.Pattern[str] = re.compile(r",?\s*\bn[eé]\b", re.IGNORECASE)
_MULTIPLE_SPACES_RE: re.Pattern[str] = re.compile(r"[ \t]+")
_SPACE_BEFORE_PUNCT_RE: re.Pattern[str] = re.compile(r"\s+([,.;:?!])")
_LEADING_PUNCT_RE: re.Pattern[str] = re.compile(r"^[,;:]+\s*")

_BIBLICAL_CHAPTER_VERSE_RE: re.Pattern[str] = re.compile(
    r"\b((?:[1-3]\s+)?[A-Za-zÀ-ÿ]+)\s+cap[íi]tulo\s+(\d+)\s+(?:vers[íi]culo\s+)?(\d+)\b",
    re.IGNORECASE,
)

_BOOK_NUMS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(" + re.escape(book) + r")\s+(\d+)\s+(\d+)\b", re.IGNORECASE), r"\1 \2:\3")
    for book in BIBLE_BOOKS
]

_CANONICAL_BIBLE_REF_RE: re.Pattern[str] = re.compile(
    r"\b(" + "|".join(re.escape(book) for book in sorted(BIBLE_BOOKS, key=len, reverse=True)) + r")\s+(\d+:\d+(?:-\d+)?)\b",
    re.IGNORECASE,
)


def clean_fillers(text: str, custom_fillers: Optional[list[str]] = None) -> str:
    """
    Remove cacoetes e vícios de linguagem do texto falado sem inflar o texto com substituições artificiais.
    """
    if not text:
        return ""

    text = _NE_QUESTION_RE.sub("", text)
    text = _NE_WORD_RE.sub("", text)

    for pattern in _COMPILED_FILLERS:
        text = pattern.sub("", text)

    if custom_fillers:
        for pat_str in custom_fillers:
            text = re.sub(pat_str, "", text, flags=re.IGNORECASE)

    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", raw_line)
        line = _MULTIPLE_SPACES_RE.sub(" ", line).strip()
        line = _LEADING_PUNCT_RE.sub("", line).strip()
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def format_biblical_references(text: str) -> str:
    """
    Formata referências bíblicas faladas para o formato canônico RAG (ex: Mateus 6:33).
    Lida com formas extensas ('Mateus capítulo 6 versículo 33') e abreviadas ('Mateus 6 33').
    """
    if not text:
        return ""

    text = _BIBLICAL_CHAPTER_VERSE_RE.sub(r"\1 \2:\3", text)

    for pattern, replacement in _BOOK_NUMS_PATTERNS:
        text = pattern.sub(replacement, text)

    return text


def extract_biblical_references(text: str) -> list[str]:
    """Extrai referências bíblicas canônicas únicas preservando a ordem de aparição."""
    if not text:
        return []

    canonical_book_lookup = {book.lower(): book for book in BIBLE_BOOKS}
    found: list[str] = []
    seen: set[str] = set()

    for match in _CANONICAL_BIBLE_REF_RE.finditer(text):
        raw_book, ref_num = match.group(1), match.group(2)
        canonical_book = canonical_book_lookup.get(raw_book.lower(), raw_book)
        if canonical_book == "Salmo":
            canonical_book = "Salmos"
        ref = f"{canonical_book} {ref_num}"
        if ref not in seen:
            seen.add(ref)
            found.append(ref)

    return found


def apply_theological_cleaning(text: str, mapping: Optional[dict[str, str]] = None) -> str:
    """Aplica correções a termos teológicos e nomes próprios comumente mal transcritos pelo áudio."""
    if not text:
        return ""

    if mapping:
        for pat_str, repl_str in mapping.items():
            text = re.sub(pat_str, repl_str, text, flags=re.IGNORECASE)
    else:
        for pattern, repl_str in _COMPILED_THEOLOGICAL:
            text = pattern.sub(repl_str, text)

    return text


def sanitize_transcript_text(
    text: str,
    custom_rules: Optional[Sequence[Any]] = None,
    clean_fillers_flag: bool = True,
    format_bible_flag: bool = True,
) -> str:
    """
    Pipeline completo de sanitização pré-RAG de transcrição de áudio:
    1. Limpeza de vícios de linguagem (fillers).
    2. Padronização de citações bíblicas.
    3. Normalização de terminologia teológica e nomes fonéticos.
    4. Aplicação antecipada das regras customizadas (rules.txt).
    """
    if not text:
        return ""

    sanitized = text

    if clean_fillers_flag:
        sanitized = clean_fillers(sanitized)

    if format_bible_flag:
        sanitized = format_biblical_references(sanitized)

    sanitized = apply_theological_cleaning(sanitized)

    if custom_rules:
        sanitized = enforce_terminology(sanitized, custom_rules)

    return sanitized
