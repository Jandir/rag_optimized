"""Unified subtitle and transcript parser with timestamp preservation for RAG Processor."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

HTML_TAG_PATTERN: re.Pattern[str] = re.compile(r"<[^>]*>")
VTT_HEADER_BLOCK_PATTERN: re.Pattern[str] = re.compile(
    r"^(?:WEBVTT|NOTE|STYLE|REGION)(?:\s|$)",
    re.IGNORECASE,
)
_MULTI_SPACE_TAB_PATTERN: re.Pattern[str] = re.compile(r"[ \t]+")
_WHITESPACE_RUN_PATTERN: re.Pattern[str] = re.compile(r"\s+")
_BLANK_BLOCK_SPLIT_PATTERN: re.Pattern[str] = re.compile(r"\n{2,}")


@dataclass(slots=True)
class TimedSegment:
    """Represents a deduplicated transcript segment anchored to video timestamps."""

    start_seconds: float
    end_seconds: float
    text: str


def parse_timestamp_to_seconds(timestamp_str: str) -> float:
    """Parse an SRT/VTT timestamp string (HH:MM:SS,mmm or MM:SS.mmm) into seconds."""
    cleaned = timestamp_str.strip().split()[0].replace(",", ".")
    parts = cleaned.split(":")
    try:
        if len(parts) == 3:
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
            return hours * 3600 + minutes * 60 + seconds
        if len(parts) == 2:
            minutes = int(parts[0])
            seconds = float(parts[1])
            return minutes * 60 + seconds
        return float(cleaned)
    except ValueError:
        return 0.0


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS for human-readable RAG citations."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_youtube_deep_link(video_id: str, seconds: float) -> Optional[str]:
    """Build a YouTube deep link anchored to a specific timestamp in seconds."""
    if not video_id or video_id == "N/A":
        return None
    return f"https://youtu.be/{video_id}?t={max(0, int(seconds))}"


def _clean_caption_text(raw_text: str) -> str:
    """Strip subtitle tags, decode HTML entities, and normalize per-line whitespace."""
    if "<" in raw_text:
        raw_text = HTML_TAG_PATTERN.sub("", raw_text)
    raw_text = html.unescape(raw_text).replace("\xa0", " ")
    cleaned_lines = [
        _MULTI_SPACE_TAB_PATTERN.sub(" ", line).strip()
        for line in raw_text.split("\n")
        if line.strip()
    ]
    return "\n".join(cleaned_lines)


def _normalize_newlines(content: str) -> str:
    """Strip UTF-8 BOM and normalize line endings to LF."""
    return content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _parse_timing_line(timing_line: str) -> tuple[float, float]:
    """Extract start and end timestamps in seconds from a cue timing line."""
    left, _, right = timing_line.partition("-->")
    start_sec = parse_timestamp_to_seconds(left)
    end_token = right.strip().split()[0] if right.strip() else "0"
    end_sec = parse_timestamp_to_seconds(end_token)
    return start_sec, end_sec


def _extract_raw_srt_segments(content: str) -> list[TimedSegment]:
    """Extract raw (pre-deduplication) timed segments from SRT subtitle text."""
    normalized = _normalize_newlines(content)
    segments: list[TimedSegment] = []

    for block in _BLANK_BLOCK_SPLIT_PATTERN.split(normalized):
        if "-->" not in block:
            continue
        lines = block.split("\n")
        timing_idx = next((idx for idx, line in enumerate(lines) if "-->" in line), -1)
        if timing_idx == -1 or timing_idx + 1 >= len(lines):
            continue

        start_sec, end_sec = _parse_timing_line(lines[timing_idx])
        raw_text = "\n".join(lines[timing_idx + 1 :]).strip()
        cleaned_text = _clean_caption_text(raw_text)
        if cleaned_text:
            segments.append(TimedSegment(start_seconds=start_sec, end_seconds=end_sec, text=cleaned_text))

    return segments


def _extract_raw_vtt_segments(content: str) -> list[TimedSegment]:
    """Extract raw (pre-deduplication) timed segments from WebVTT subtitle text."""
    normalized = _normalize_newlines(content)
    segments: list[TimedSegment] = []

    for block in _BLANK_BLOCK_SPLIT_PATTERN.split(normalized):
        non_empty_lines = [line for line in block.split("\n") if line.strip()]
        if not non_empty_lines:
            continue
        if VTT_HEADER_BLOCK_PATTERN.match(non_empty_lines[0].strip()):
            continue

        lines = block.split("\n")
        timing_idx = next((idx for idx, line in enumerate(lines) if "-->" in line), -1)
        if timing_idx == -1 or timing_idx + 1 >= len(lines):
            continue

        start_sec, end_sec = _parse_timing_line(lines[timing_idx])
        raw_text = "\n".join(lines[timing_idx + 1 :]).strip()
        cleaned_text = _clean_caption_text(raw_text)
        if cleaned_text:
            segments.append(TimedSegment(start_seconds=start_sec, end_seconds=end_sec, text=cleaned_text))

    return segments


def _parse_srt_blocks(content: str) -> list[str]:
    """Extract cleaned text blocks from SRT content before rollup deduplication."""
    return [seg.text for seg in _extract_raw_srt_segments(content)]


def _parse_vtt_blocks(content: str) -> list[str]:
    """Extract cleaned text blocks from WebVTT content before rollup deduplication."""
    return [seg.text for seg in _extract_raw_vtt_segments(content)]


def _handle_simple_repetition(prev_text: str, curr_text: str) -> Optional[str]:
    """Return the newly appended text if curr_text extends prev_text, else None."""
    if curr_text.startswith(prev_text):
        return curr_text[len(prev_text) :].strip()
    return None


def _handle_partial_overlap(prev_text: str, curr_text: str) -> list[str]:
    """Identify line-by-line overlaps between consecutive subtitle blocks and return unique lines."""
    prev_lines = [stripped for line in prev_text.split("\n") if (stripped := line.strip())]
    curr_lines = [stripped for line in curr_text.split("\n") if (stripped := line.strip())]
    start_idx = 0

    if prev_lines and curr_lines:
        if curr_lines[0] == prev_lines[-1]:
            start_idx = 1
        elif len(prev_lines) < len(curr_lines) and curr_lines[: len(prev_lines)] == prev_lines:
            start_idx = len(prev_lines)

    return curr_lines[start_idx:]


def _deduplicate_srt_lines(blocks: list[str]) -> list[str]:
    """Remove duplicate lines and repetitions in rollup-style subtitles."""
    if not blocks:
        return []

    blocks_iter = iter(blocks)
    prev_text = next(blocks_iter)
    cleaned_lines: list[str] = [prev_text]

    for curr_text in blocks_iter:
        new_part = _handle_simple_repetition(prev_text, curr_text)
        if new_part is not None:
            if new_part:
                cleaned_lines.append(new_part)
            prev_text = curr_text
            continue

        unique_lines = _handle_partial_overlap(prev_text, curr_text)
        if unique_lines:
            cleaned_lines.extend(unique_lines)
        prev_text = curr_text

    return cleaned_lines


def _deduplicate_timed_segments(raw_segments: list[TimedSegment]) -> list[TimedSegment]:
    """Deduplicate rollup subtitle segments while preserving the start timestamp of new text."""
    if not raw_segments:
        return []

    seg_iter = iter(raw_segments)
    first = next(seg_iter)
    first_text = _WHITESPACE_RUN_PATTERN.sub(" ", first.text).strip()
    deduped: list[TimedSegment] = [
        TimedSegment(start_seconds=first.start_seconds, end_seconds=first.end_seconds, text=first_text)
    ]
    prev_raw_text = first.text

    for curr in seg_iter:
        new_part = _handle_simple_repetition(prev_raw_text, curr.text)
        if new_part is not None:
            normalized_part = _WHITESPACE_RUN_PATTERN.sub(" ", new_part).strip()
            if normalized_part:
                deduped.append(
                    TimedSegment(
                        start_seconds=curr.start_seconds,
                        end_seconds=curr.end_seconds,
                        text=normalized_part,
                    )
                )
            prev_raw_text = curr.text
            continue

        unique_lines = _handle_partial_overlap(prev_raw_text, curr.text)
        joined = _WHITESPACE_RUN_PATTERN.sub(" ", " ".join(unique_lines)).strip()
        if joined:
            deduped.append(
                TimedSegment(
                    start_seconds=curr.start_seconds,
                    end_seconds=curr.end_seconds,
                    text=joined,
                )
            )
        prev_raw_text = curr.text

    return deduped


def parse_srt_segments(content: str) -> list[TimedSegment]:
    """Parse and deduplicate SRT subtitle content into timed segments."""
    return _deduplicate_timed_segments(_extract_raw_srt_segments(content))


def parse_vtt_segments(content: str) -> list[TimedSegment]:
    """Parse and deduplicate WebVTT subtitle content into timed segments."""
    return _deduplicate_timed_segments(_extract_raw_vtt_segments(content))


def clean_srt_content(content: str) -> str:
    """Clean SRT content by removing timings, tags, HTML entities, and rollup duplicates."""
    segments = parse_srt_segments(content)
    return _WHITESPACE_RUN_PATTERN.sub(" ", " ".join(seg.text for seg in segments)).strip()


def clean_vtt_content(content: str) -> str:
    """Clean WebVTT content by removing headers, timings, tags, and rollup duplicates."""
    segments = parse_vtt_segments(content)
    return _WHITESPACE_RUN_PATTERN.sub(" ", " ".join(seg.text for seg in segments)).strip()


def read_transcript_file(file_path: str | Path) -> tuple[str, list[TimedSegment]]:
    """Read a transcript file (.txt, .srt, .vtt) and return (clean_text, timed_segments)."""
    path = Path(file_path)
    raw_content = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()

    if suffix == ".srt":
        segments = parse_srt_segments(raw_content)
        clean_text = _WHITESPACE_RUN_PATTERN.sub(" ", " ".join(seg.text for seg in segments)).strip()
        return clean_text, segments

    if suffix == ".vtt":
        segments = parse_vtt_segments(raw_content)
        clean_text = _WHITESPACE_RUN_PATTERN.sub(" ", " ".join(seg.text for seg in segments)).strip()
        return clean_text, segments

    return raw_content, []


def build_timestamped_transcript(
    segments: Sequence[TimedSegment],
    marker_interval_sec: float = 60.0,
) -> str:
    """
    Join timed segments with sparse [MM:SS] markers so an LLM can anchor section timestamps
    without polluting the spoken prose with per-line timing noise.
    """
    if not segments:
        return ""

    parts: list[str] = []
    last_marker_sec: Optional[float] = None

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if last_marker_sec is None or (seg.start_seconds - last_marker_sec) >= marker_interval_sec:
            marker = f"[{format_timestamp(seg.start_seconds)}]"
            if parts:
                parts.append(f"\n{marker} {text}")
            else:
                parts.append(f"{marker} {text}")
            last_marker_sec = seg.start_seconds
        else:
            parts.append(text)

    return " ".join(parts).replace(" \n", "\n").strip()
