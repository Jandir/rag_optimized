#!/usr/bin/env python3
"""
RAG Processor - Video Transcript Transformer (Gemini Interactions API)
======================================================================
Transforms raw video transcripts (.txt, .srt, .vtt) into structured Markdown (.md)
and optional vector-ready JSONL (.jsonl) files optimized for RAG retrieval.

Key Features:
- Modern Gemini Interactions API (`client.interactions.create`) with Structured Outputs.
- Contextual Retrieval: prepends concise situational context & deep-linked timestamps per section.
- Terminology Compliance: applies `rules.txt` and biblical normalization BEFORE and AFTER AI.
- Long-Transcript Windowing: prevents output truncation or over-summarization on long lives.
- Safe Archival: keeps the full original transcript in a clearly separated footer section by default.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from file_resolver import EXCLUDED_FILES as EXCLUDED_FILES_SET, resolve_input_files
from rag_schema import RagDocument, RagSection, RagWindowSections, export_jsonl, render_markdown
from rules_engine import (
    MONTHS_PT as MONTHS_PT_DICT,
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
    build_timestamped_transcript,
    clean_srt_content,
    clean_vtt_content,
    read_transcript_file,
)
from text_cleaner import extract_biblical_references, sanitize_transcript_text

# --- Constantes e Configuração ---

DEFAULT_GEMINI_MODEL: str = "gemini-4-hydrogen"
DEFAULT_THINKING_LEVEL: str = "medium"
DEFAULT_MAX_OUTPUT_TOKENS: int = 65536
DEFAULT_MAX_WINDOW_WORDS: int = 3500
WINDOW_OVERLAP_WORDS: int = 200
MIN_RETENTION_WARNING_RATIO: float = 0.45

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger: logging.Logger = logging.getLogger(__name__)
logging.getLogger("google.genai").setLevel(logging.WARNING)

SCRIPT_DIR_PATH: str = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR_PATH, ".env"))
load_dotenv(os.path.join(SCRIPT_DIR_PATH, "to-notion", ".env"))

GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")

SYSTEM_INSTRUCTION: str = """Você é um arquiteto especialista em preparação de documentos para sistemas RAG (Retrieval-Augmented Generation) e bases de conhecimento teológicas e de liderança.

REGRAS CRÍTICAS DE QUALIDADE:
1. FIDELIDADE E PROFUNDIDADE: Preserve integralmente os princípios, argumentos, explicações, estratégias e exemplos da fala original. NÃO resuma demais nem invente informações ausentes da transcrição.
2. CHUNKING TEMÁTICO (300 a 600 palavras por seção): Divida o conteúdo em seções lógicas que tratam de um tema coeso (~450 a 800 tokens por seção).
3. CONTEXTUAL RETRIEVAL (`context_prefix`): Para cada seção, escreva 1 a 2 frases curtas (50 a 100 tokens) situando o trecho dentro do título do vídeo, data do evento e tema global, para que o bloco faça sentido isoladamente.
4. TIMESTAMPS: Quando houver marcadores temporais [MM:SS] ou [HH:MM:SS] na transcrição, preencha `start_timestamp` com o marcador mais próximo do início daquela seção (sem colchetes, ex: "14:20"). Caso não haja marcadores, use null.
5. LIMPEZA DE FALA: Remova vícios de linguagem, hesitações e repetições puramente orais, mantendo o tom autoral e o rigor conceitual.
6. TERMINOLOGIA CANÔNICA: Preserve e padronize rigorosamente termos como "Sete Montes" e "Ekklezia", além de citações bíblicas no formato canônico "Livro Cap:Vers" (ex: "Mateus 6:33")."""


def _ensure_gemini_api_key(api_key: Optional[str] = None) -> str:
    """Garante que a chave da API do Gemini esteja disponível para chamadas com LLM."""
    key = api_key or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY")
    if not key:
        logger.error("API KEY não encontrada! Verifique o arquivo .env ou configure GEMINI_API_KEY.")
        sys.exit(1)
    return key


def format_duration(seconds_float: float) -> str:
    """Formata segundos em uma string legível (ex: 1h 2m 3s)."""
    if seconds_float < 60:
        return f"{seconds_float:.2f} segundos"

    minutes_int = int(seconds_float // 60)
    remaining_seconds_int = int(seconds_float % 60)

    if minutes_int < 60:
        return f"{minutes_int}m {remaining_seconds_int}s"

    hours_int = int(minutes_int // 60)
    remaining_minutes_int = int(minutes_int % 60)
    return f"{hours_int}h {remaining_minutes_int}m {remaining_seconds_int}s"


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """Identifica erros transitórios (cota/429, 5xx, rede/timeout) elegíveis para retentativa."""
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "quota",
        "rate",
        "resource_exhausted",
        "temporarily",
        "unavailable",
        "timeout",
        "timed out",
        "connection",
        "incomplete",
    )
    return any(marker in msg for marker in transient_markers)


def _split_into_windows(
    text_str: str,
    max_words: int = DEFAULT_MAX_WINDOW_WORDS,
    overlap_words: int = WINDOW_OVERLAP_WORDS,
) -> list[str]:
    """Divide textos longos em janelas com sobreposição para evitar truncamento ou resumo excessivo."""
    words = text_str.split()
    if len(words) <= max_words or max_words <= 0:
        return [text_str]

    effective_overlap = min(overlap_words, max(0, max_words // 4))
    step = max(1, max_words - effective_overlap)
    windows: list[str] = []

    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step

    return windows


def _extract_interaction_text(interaction: Any) -> str:
    """Extrai o texto gerado de uma resposta da Interactions API (compatível com SDK 2.x e 3.x)."""
    status = getattr(interaction, "status", None)
    if status == "failed":
        errors = getattr(interaction, "errors", None)
        raise RuntimeError(f"Interação Gemini falhou (status=failed): {errors}")
    if status == "incomplete":
        logger.warning("Resposta do Gemini retornou status 'incomplete' — possível truncamento de saída.")

    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    chunks: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        step_type = step.get("type") if isinstance(step, dict) else getattr(step, "type", None)
        if step_type != "model_output":
            continue
        content_items = step.get("content") if isinstance(step, dict) else getattr(step, "content", None)
        for item in content_items or []:
            item_text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            if isinstance(item_text, str) and item_text:
                chunks.append(item_text)

    return "".join(chunks).strip()


# --- Lógica de IA (Gemini Interactions Integration) ---


class GeminiProcessor:
    """
    Gerencia as interações com a API do Google Gemini via Interactions API e Structured Outputs.
    """

    def __init__(
        self,
        api_key_str: Optional[str] = None,
        model_name_str: Optional[str] = None,
        thinking_level_str: str = DEFAULT_THINKING_LEVEL,
        max_window_words: int = DEFAULT_MAX_WINDOW_WORDS,
    ) -> None:
        valid_key = _ensure_gemini_api_key(api_key_str)
        self.client_obj = genai.Client(api_key=valid_key)
        self.model_name_str: str = (
            model_name_str
            or os.getenv("GEMINI_MODEL")
            or DEFAULT_GEMINI_MODEL
        )
        self.thinking_level_str: str = thinking_level_str
        self.max_window_words: int = max_window_words

    def _prepare_processing_context(
        self,
        filename_str: str,
        meta_dict: VideoMetadata | dict[str, str],
    ) -> dict[str, str]:
        """Prepara metadados textuais e data de processamento."""
        now_obj = datetime.now()
        current_date_str = f"{now_obj.day} de {MONTHS_PT_DICT[str(now_obj.month)]} de {now_obj.year}"
        return {
            "filename": filename_str,
            "current_date": current_date_str,
            "event_date": meta_dict["event_date"],
            "title": meta_dict["title"],
            "video_id": meta_dict["video_id"],
        }

    def _build_user_prompt(
        self,
        transcript_text: str,
        ctx_dict: dict[str, str],
        continuation_context: Optional[str] = None,
    ) -> str:
        """Constrói o prompt seguindo a ordem oficial Long-Context: dados em XML primeiro, tarefa ao final."""
        continuation_block = ""
        task_instruction = (
            "Analise a transcrição acima e gere o JSON estruturado completo seguindo exatamente o schema solicitado. "
            "Crie seções temáticas profundas (300 a 600 palavras cada quando o texto comportar), com `context_prefix` "
            "situacional (50 a 100 tokens) e `start_timestamp` ancorado nos marcadores [MM:SS] presentes."
        )

        if continuation_context:
            continuation_block = f"\n<continuation_context>\n{continuation_context}\n</continuation_context>"
            task_instruction = (
                "Esta é uma janela de continuação do mesmo vídeo. Evite repetir pontos já consolidados na sobreposição inicial "
                "e gere apenas as novas seções temáticas sequenciais no JSON solicitado, mantendo `context_prefix` completo."
            )

        return (
            "<metadata>\n"
            f"arquivo: {ctx_dict['filename']}\n"
            f"titulo: {ctx_dict['title']}\n"
            f"video_id: {ctx_dict['video_id']}\n"
            f"data_evento: {ctx_dict['event_date']}\n"
            f"data_processamento: {ctx_dict['current_date']}\n"
            "</metadata>\n"
            f"{continuation_block}\n"
            "<transcript>\n"
            f"{transcript_text}\n"
            "</transcript>\n\n"
            "<task>\n"
            f"{task_instruction}\n"
            "</task>"
        ).strip()

    def _call_gemini_structured(
        self,
        prompt_str: str,
        schema_cls: type[BaseModel],
        filename_str: str,
        max_retries_int: int = 3,
    ) -> str:
        """Executa chamada à Interactions API com schema JSON estrito e backoff exponencial com jitter."""
        attempts = max(1, max_retries_int)
        retrying = Retrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=2, max=30, jitter=2),
            retry=retry_if_exception(_is_retryable_gemini_error),
            reraise=True,
        )

        try:
            for attempt in retrying:
                with attempt:
                    if attempt.retry_state.attempt_number > 1:
                        logger.warning(
                            f"Retentando chamada Gemini ({attempt.retry_state.attempt_number}/{attempts}) "
                            f"para {filename_str}..."
                        )
                    interaction = self.client_obj.interactions.create(
                        model=self.model_name_str,
                        system_instruction=SYSTEM_INSTRUCTION,
                        input=prompt_str,
                        store=False,
                        response_mime_type="application/json",
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": schema_cls.model_json_schema(),
                        },
                        generation_config={
                            "thinking_level": self.thinking_level_str,
                            "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
                        },
                    )
                    raw_text = _extract_interaction_text(interaction)
                    if not raw_text:
                        raise RuntimeError("Resposta vazia retornada pelo modelo Gemini.")
                    return raw_text
        except Exception as error_obj:
            logger.error(f"Erro na API Gemini para {filename_str}: {error_obj}")
            return ""
        return ""

    def process_to_document(
        self,
        text_str: str,
        filename_str: str,
        meta_dict: VideoMetadata | dict[str, str],
        max_retries_int: int = 3,
    ) -> Optional[RagDocument]:
        """Processa a transcrição (com janelamento automático se longa) retornando um RagDocument validado."""
        ctx_dict = self._prepare_processing_context(filename_str, meta_dict)
        windows = _split_into_windows(text_str, max_words=self.max_window_words)

        first_prompt = self._build_user_prompt(windows[0], ctx_dict)
        raw_first = self._call_gemini_structured(
            first_prompt, RagDocument, filename_str, max_retries_int=max_retries_int
        )
        if not raw_first:
            return None

        try:
            doc = RagDocument.model_validate_json(raw_first)
        except Exception as exc:
            logger.error(f"JSON inválido retornado pelo Gemini para {filename_str}: {exc}")
            return None

        for idx, window_text in enumerate(windows[1:], 2):
            last_section_title = doc.sections[-1].title if doc.sections else "N/A"
            continuation_ctx = (
                f"Janela {idx}/{len(windows)} do vídeo '{ctx_dict['title']}'. "
                f"Temas centrais já identificados: {', '.join(doc.main_topics)}. "
                f"Última seção anterior: {last_section_title}."
            )
            win_prompt = self._build_user_prompt(
                window_text, ctx_dict, continuation_context=continuation_ctx
            )
            raw_win = self._call_gemini_structured(
                win_prompt, RagWindowSections, filename_str, max_retries_int=max_retries_int
            )
            if not raw_win:
                logger.warning(f"Janela {idx}/{len(windows)} falhou em {filename_str}; prosseguindo com seções parciais.")
                continue
            try:
                win_data = RagWindowSections.model_validate_json(raw_win)
                doc.sections.extend(win_data.sections)
            except Exception as exc:
                logger.warning(f"JSON inválido na janela {idx} de {filename_str}: {exc}")

        input_word_count = len(text_str.split())
        output_word_count = sum(len(sec.content.split()) for sec in doc.sections)
        if input_word_count >= 150:
            retention_ratio = output_word_count / max(1, input_word_count)
            if retention_ratio < MIN_RETENTION_WARNING_RATIO:
                logger.warning(
                    f"Baixa retenção de conteúdo em {filename_str}: "
                    f"{output_word_count}/{input_word_count} palavras ({retention_ratio:.0%})."
                )

        return doc

    def process(
        self,
        text_str: str,
        filename_str: str,
        meta_dict: VideoMetadata | dict[str, str],
        max_retries_int: int = 3,
        original_content: Optional[str] = None,
        append_original: bool = True,
    ) -> str:
        """Orquestra o processamento via Gemini e renderiza o documento Markdown final."""
        doc = self.process_to_document(
            text_str=text_str,
            filename_str=filename_str,
            meta_dict=meta_dict,
            max_retries_int=max_retries_int,
        )
        if doc is None:
            return ""
        return render_markdown(
            doc=doc,
            meta=meta_dict,
            original_content=original_content if original_content is not None else text_str,
            append_original=append_original,
        )


def _apply_rules_to_document(doc: RagDocument, rules_list: list[Rule]) -> RagDocument:
    """Aplica regras de terminologia e consolida referências bíblicas no RagDocument pós-LLM."""
    if rules_list:
        doc.main_topics = [enforce_terminology(t, rules_list) for t in doc.main_topics]
        doc.key_terminology = [enforce_terminology(t, rules_list) for t in doc.key_terminology]
        doc.target_audience = enforce_terminology(doc.target_audience, rules_list)
        doc.executive_summary = enforce_terminology(doc.executive_summary, rules_list)

    consolidated_refs = list(doc.biblical_references)
    for sec in doc.sections:
        if rules_list:
            sec.title = enforce_terminology(sec.title, rules_list)
            sec.context_prefix = enforce_terminology(sec.context_prefix, rules_list)
            sec.content = enforce_terminology(sec.content, rules_list)
            sec.tags = [enforce_terminology(tag, rules_list) for tag in sec.tags]

        detected_sec_refs = extract_biblical_references(sec.content)
        sec_refs_seen = {r.lower() for r in sec.biblical_references}
        for ref in detected_sec_refs:
            if ref.lower() not in sec_refs_seen:
                sec.biblical_references.append(ref)
                sec_refs_seen.add(ref.lower())
        consolidated_refs.extend(sec.biblical_references)

    seen_global: set[str] = set()
    unique_global: list[str] = []
    for ref in consolidated_refs:
        key = ref.lower()
        if key not in seen_global:
            seen_global.add(key)
            unique_global.append(ref)
    doc.biblical_references = unique_global
    return doc


def get_files_to_process(
    input_dir_path: str,
    specific_files_list: Optional[list[str]] = None,
    recursive: bool = False,
) -> list[str]:
    """Filtra os arquivos no diretório com base na extensão e na lista de exclusão."""
    resolved_paths = resolve_input_files(
        base_dir=input_dir_path,
        legacy_files=specific_files_list,
        recursive=recursive,
    )
    return [str(path) for path in resolved_paths]


def _read_file_content(file_path_str: str) -> str:
    """Lê e realiza limpeza inicial do conteúdo do arquivo."""
    clean_text, _ = read_transcript_file(file_path_str)
    return clean_text


def _get_output_path(file_path_str: str, output_dir_path: str) -> str:
    """Gera o caminho do arquivo de saída Markdown (.md)."""
    filename_str = os.path.basename(file_path_str)
    name_str, _ = os.path.splitext(filename_str)
    return os.path.join(output_dir_path, f"{name_str}_rag.md")


def _save_rag_result(output_path_str: str, markdown_text_str: str) -> None:
    """Salva o documento Markdown final em disco."""
    Path(output_path_str).write_text(markdown_text_str, encoding="utf-8")


def process_single_file(
    file_path_str: str,
    output_dir_path: str,
    rules_list: list[Rule],
    processor_obj: GeminiProcessor,
    *,
    force: bool = False,
    export_jsonl_flag: bool = False,
    append_original: bool = True,
) -> None:
    """Processa um único arquivo (.txt, .srt ou .vtt) de forma modular."""
    filename_str = os.path.basename(file_path_str)
    os.makedirs(output_dir_path, exist_ok=True)
    output_path_str = _get_output_path(file_path_str, output_dir_path)

    if not force and os.path.exists(output_path_str):
        logger.info(f"Pulando: {filename_str} (Já processado)")
        return

    try:
        original_clean_content, segments = read_transcript_file(file_path_str)
        if not original_clean_content.strip():
            logger.warning(f"Arquivo vazio: {filename_str}")
            return

        ai_input_source = (
            build_timestamped_transcript(segments) if segments else original_clean_content
        )
        # Sanitização e aplicação antecipada de rules.txt antes da chamada ao Gemini
        clean_input_text_str = sanitize_transcript_text(
            ai_input_source,
            custom_rules=rules_list,
        )

        meta_obj = extract_metadata_from_filename(filename_str)
        doc = processor_obj.process_to_document(clean_input_text_str, filename_str, meta_obj)
        if doc is None:
            logger.error(f"IA falhou em {filename_str}")
            return

        doc = _apply_rules_to_document(doc, rules_list)
        final_markdown = render_markdown(
            doc=doc,
            meta=meta_obj,
            original_content=original_clean_content,
            append_original=append_original,
        )
        _save_rag_result(output_path_str, final_markdown)
        logger.info(f"Salvo: {output_path_str}")

        if export_jsonl_flag:
            jsonl_path = Path(output_path_str).with_suffix(".jsonl")
            export_jsonl(doc=doc, meta=meta_obj, output_path=jsonl_path)
            logger.info(f"Exportado JSONL: {jsonl_path}")

    except Exception as error_obj:
        logger.error(f"Erro ao processar {filename_str}: {error_obj}")


# --- Ponto de Entrada (Main) ---


def _parse_arguments(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Configura e analisa os argumentos de linha de comando."""
    parser_obj = argparse.ArgumentParser(
        description="Processador de Transcrições para RAG (Gemini Interactions API).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemplos de uso:\n"
            "  python rag_processor.py                         # Pasta atual\n"
            "  python rag_processor.py *.vtt                   # Máscara de arquivos\n"
            "  python rag_processor.py pasta*/*.vtt            # Máscara de pastas e arquivos\n"
            "  python rag_processor.py ./transcricoes -r       # Pasta inteira (recursivo)\n"
            "  python rag_processor.py **/*.vtt -o ./saida --export-jsonl"
        ),
    )
    parser_obj.add_argument(
        "inputs",
        nargs="*",
        metavar="ENTRADA",
        help="Arquivos, pastas ou máscaras (ex: *.vtt, pasta*/*.srt, **/*.vtt). Padrão: pasta atual.",
    )
    parser_obj.add_argument("-o", "--output", help="Diretório de saída (padrão: mesma pasta de cada arquivo)")
    parser_obj.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Busca subpastas recursivamente ao informar diretórios",
    )
    parser_obj.add_argument("-w", "--workers", type=int, default=3, help="Número de threads simultâneas")
    parser_obj.add_argument("--rules", default="rules.txt", help="Arquivo de regras")
    parser_obj.add_argument(
        "--model",
        default=None,
        help=f"Modelo Gemini (padrão: GEMINI_MODEL no .env ou {DEFAULT_GEMINI_MODEL}; ex: gemini-3.5-flash-lite)",
    )
    parser_obj.add_argument(
        "--thinking-level",
        choices=["low", "medium", "high", "xhigh"],
        default=DEFAULT_THINKING_LEVEL,
        help="Nível de raciocínio do modelo Gemini (padrão: medium)",
    )
    parser_obj.add_argument(
        "--max-window-words",
        type=int,
        default=DEFAULT_MAX_WINDOW_WORDS,
        help="Máximo de palavras por janela antes de fatiar vídeos longos",
    )
    parser_obj.add_argument(
        "--force",
        action="store_true",
        help="Reprocessa arquivos mesmo que o _rag.md de saída já exista",
    )
    parser_obj.add_argument(
        "--export-jsonl",
        action="store_true",
        help="Exporta também chunks limpos em formato .jsonl para bancos vetoriais",
    )
    parser_obj.add_argument(
        "--no-append-raw",
        action="store_true",
        help="Omite a seção final com a transcrição completa original no arquivo .md",
    )
    parser_obj.add_argument("--dir", default=None, help="(Opcional) Diretório base de entrada")
    parser_obj.add_argument("--files", nargs="+", help="(Legado) Filtros de arquivos específicos")
    return parser_obj.parse_args(argv)


def _orchestrate_parallel_processing(
    files_list: list[Path],
    explicit_output_dir: Optional[str],
    workers_int: int,
    rules_list: list[Rule],
    processor_obj: GeminiProcessor,
    *,
    force: bool = False,
    export_jsonl_flag: bool = False,
    append_original: bool = True,
) -> None:
    """Gerencia o pool de threads para processamento paralelo."""
    total_files_int = len(files_list)
    with ThreadPoolExecutor(max_workers=workers_int) as executor:
        futures_dict: dict[Any, str] = {
            executor.submit(
                process_single_file,
                str(file_path),
                explicit_output_dir if explicit_output_dir else str(file_path.parent),
                rules_list,
                processor_obj,
                force=force,
                export_jsonl_flag=export_jsonl_flag,
                append_original=append_original,
            ): file_path.name
            for file_path in files_list
        }

        for i_int, future_obj in enumerate(as_completed(futures_dict), 1):
            filename_str = futures_dict[future_obj]
            try:
                future_obj.result()
                logger.info(f"[{i_int}/{total_files_int}] Concluído: {filename_str}")
            except Exception as error_obj:
                logger.error(f"[{i_int}/{total_files_int}] Falha crítica para {filename_str}: {error_obj}")


def main(argv: Optional[list[str]] = None) -> None:
    """Ponto de entrada coordenador do script."""
    args_obj = _parse_arguments(argv)

    if args_obj.dir is not None and not os.path.exists(args_obj.dir):
        logger.error(f"Diretório não encontrado: {args_obj.dir}")
        return

    files_to_process_list = resolve_input_files(
        targets=args_obj.inputs,
        base_dir=args_obj.dir,
        legacy_files=args_obj.files,
        recursive=args_obj.recursive,
    )
    if not files_to_process_list:
        logger.info("Nenhuma transcrição nova encontrada.")
        return

    explicit_output_dir = args_obj.output
    if explicit_output_dir:
        os.makedirs(explicit_output_dir, exist_ok=True)

    rules_list = load_rules(args_obj.rules, base_dir=Path(SCRIPT_DIR_PATH))
    processor_obj = GeminiProcessor(
        GEMINI_API_KEY,
        model_name_str=args_obj.model,
        thinking_level_str=args_obj.thinking_level,
        max_window_words=args_obj.max_window_words,
    )

    logger.info(
        f"Encontrados {len(files_to_process_list)} arquivos. "
        f"Processando com modelo '{processor_obj.model_name_str}' e {args_obj.workers} workers..."
    )

    start_time_float = time.time()
    _orchestrate_parallel_processing(
        files_to_process_list,
        explicit_output_dir,
        args_obj.workers,
        rules_list,
        processor_obj,
        force=args_obj.force,
        export_jsonl_flag=args_obj.export_jsonl,
        append_original=not args_obj.no_append_raw,
    )

    elapsed_float = time.time() - start_time_float
    logger.info(f"Lote concluído em {format_duration(elapsed_float)}.")


if __name__ == "__main__":
    main()
