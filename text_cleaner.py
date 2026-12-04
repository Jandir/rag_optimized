"""
Text Cleaner Module for RAG Processor
=====================================
Modular utilities to clean and sanitize raw audio/video transcripts.
Reduces hallucinations, cleans verbal fillers, standardizes biblical references,
and enforces canonical terminology before text is fed to LLM or local RAG pipelines.
"""

import re
from typing import Dict, List, Optional, Any, Sequence

# Dicionário padrão de correções teológicas e nomes comumente mal transcritos
DEFAULT_THEOLOGICAL_MAPPING: Dict[str, str] = {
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

# Vícios de linguagem e ruídos frequentes da fala
DEFAULT_FILLER_PATTERNS: List[str] = [
    r"\btipo\s+assim\b",
    r"\bolha\s+s[óo]\b",
    r"\bam[ée]m\?\s*am[ée]m\?",
    r"\bentende(?:\?|\b)",
    r"\bolha\s+aqu[ii]\b",
    r"\bda[íi]\s+que\b",
    r"\bsabe(?:\?|\b)",
]

# Lista canônica de livros da Bíblia (PT-BR) para padronização de referências faladas
BIBLE_BOOKS: List[str] = [
    "Gênesis", "Êxodo", "Levítico", "Números", "Deuteronômio", "Josué", "Juízes", "Rute",
    "1 Samuel", "2 Samuel", "Samuel", "1 Reis", "2 Reis", "Reis", "1 Crônicas", "2 Crônicas", "Crônicas",
    "Esdras", "Neemias", "Ester", "Jó", "Salmos", "Salmo", "Provérbios", "Eclesiastes", "Cantares",
    "Isaías", "Jeremias", "Lamentações", "Ezequiel", "Daniel", "Oséias", "Joel", "Amós", "Obadias",
    "Jonas", "Miqueias", "Naum", "Habacuque", "Sofonias", "Ageu", "Zacarias", "Malaquias",
    "Mateus", "Marcos", "Lucas", "João", "Atos", "Romanos", "1 Coríntios", "2 Coríntios", "Coríntios",
    "Gálatas", "Efésios", "Filipenses", "Colossenses", "1 Tessalonicenses", "2 Tessalonicenses",
    "Tessalonicenses", "1 Timóteo", "2 Timóteo", "Timóteo", "Tito", "Filemom", "Hebreus", "Tiago",
    "1 Pedro", "2 Pedro", "Pedro", "1 João", "2 João", "3 João", "Judas", "Apocalipse"
]

# Expressões compiladas para performance
_COMPILED_THEOLOGICAL: List[tuple[re.Pattern, str]] = [
    (re.compile(pat, re.IGNORECASE), repl) for pat, repl in DEFAULT_THEOLOGICAL_MAPPING.items()
]

_COMPILED_FILLERS: List[re.Pattern] = [
    re.compile(pat, re.IGNORECASE) for pat in DEFAULT_FILLER_PATTERNS
]

_NE_QUESTION_RE: re.Pattern = re.compile(r"\bn[eé]\?", re.IGNORECASE)
_NE_WORD_RE: re.Pattern = re.compile(r"\bn[eé]\b", re.IGNORECASE)
_MULTIPLE_SPACES_RE: re.Pattern = re.compile(r"[ \t]+")
_BIBLICAL_CHAPTER_VERSE_RE: re.Pattern = re.compile(
    r"\b([A-Za-zÀ-ÿ0-9]+)\s+cap[íi]tulo\s+(\d+)\s+(?:vers[íi]culo\s+)?(\d+)\b",
    re.IGNORECASE
)

_BOOK_NUMS_PATTERNS: List[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(" + re.escape(book) + r")\s+(\d+)\s+(\d+)\b", re.IGNORECASE), r"\1 \2:\3")
    for book in BIBLE_BOOKS
]


def clean_fillers(text: str, custom_fillers: Optional[List[str]] = None) -> str:
    """
    Remove cacoetes e vícios de linguagem do texto falado.
    Suaviza 'né?' para 'não é mesmo?' e remove marcadores de pausa oral vazia.
    """
    if not text:
        return ""

    text = _NE_QUESTION_RE.sub("não é mesmo?", text)
    text = _NE_WORD_RE.sub("não é mesmo", text)

    for pattern in _COMPILED_FILLERS:
        text = pattern.sub("", text)

    if custom_fillers:
        for pat_str in custom_fillers:
            text = re.sub(pat_str, "", text, flags=re.IGNORECASE)

    lines = [ _MULTIPLE_SPACES_RE.sub(" ", line).strip() for line in text.split("\n") ]
    return "\n".join(lines).strip()


def format_biblical_references(text: str) -> str:
    """
    Formata referências bíblicas faladas para o formato canônico RAG (ex: Mateus 6:33).
    Lida com formas extensas ('Mateus capítulo 6 versículo 33') e abreviadas ('Mateus 6 33').
    """
    if not text:
        return ""

    # 1. Padrão com "capítulo ... versículo ..."
    text = _BIBLICAL_CHAPTER_VERSE_RE.sub(r"\1 \2:\3", text)

    # 2. Padrão "Livro X Y" -> "Livro X:Y"
    for pattern, replacement in _BOOK_NUMS_PATTERNS:
        text = pattern.sub(replacement, text)

    return text


def apply_theological_cleaning(text: str, mapping: Optional[Dict[str, str]] = None) -> str:
    """
    Aplica correções a termos teológicos e nomes próprios comumente mal transcritos pelo áudio.
    """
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
    format_bible_flag: bool = True
) -> str:
    """
    Pipeline completo de sanitização de transcrição de áudio:
    1. Limpeza de vícios de linguagem (fillers).
    2. Padronização de citações bíblicas.
    3. Normalização de terminologia teológica e nomes fonéticos.
    """
    if not text:
        return ""

    sanitized = text

    if clean_fillers_flag:
        sanitized = clean_fillers(sanitized)

    if format_bible_flag:
        sanitized = format_biblical_references(sanitized)

    sanitized = apply_theological_cleaning(sanitized)

    return sanitized
