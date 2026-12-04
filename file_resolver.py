"""Shared input file and glob mask resolution for RAG Processor."""

from __future__ import annotations

import glob
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".srt", ".vtt"})
EXCLUDED_FILES: frozenset[str] = frozenset({
    "historico.txt",
    "cookies.txt",
    "requirements.txt",
    "rules.txt",
    "LICENSE",
    "README.md",
    "rag_processor.py",
    "rag_processor_local.py",
    "subtitle_parser.py",
    "rules_engine.py",
    "rag_schema.py",
    "text_cleaner.py",
    "file_resolver.py",
})
EXCLUDED_DIRS: frozenset[str] = frozenset({
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".jules",
})


def is_supported_file(
    path: Path,
    excluded_files: frozenset[str] = EXCLUDED_FILES,
) -> bool:
    """Return True if path is a supported, non-excluded transcript file."""
    return (
        path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and "_rag" not in path.name
        and not path.stem.endswith("_raw")
        and path.name not in excluded_files
        and not path.name.startswith(".")
    )


def _collect_from_directory(
    directory: Path,
    recursive: bool = False,
    excluded_files: frozenset[str] = EXCLUDED_FILES,
) -> list[Path]:
    """Collect supported transcript files from a directory."""
    if not directory.is_dir():
        return []

    if not recursive:
        return sorted(
            (
                entry
                for entry in directory.iterdir()
                if is_supported_file(entry, excluded_files)
            ),
            key=lambda p: p.name.lower(),
        )

    collected: list[Path] = []
    for root_str, dirnames, filenames in os.walk(directory):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in EXCLUDED_DIRS and not d.startswith(".")
        )
        root_path = Path(root_str)
        for filename in sorted(filenames, key=str.lower):
            candidate = root_path / filename
            if is_supported_file(candidate, excluded_files):
                collected.append(candidate)
    return collected


def _literal_prefix_parts(pattern: str) -> tuple[str, ...]:
    """Return leading path parts before the first part containing glob wildcards."""
    parts = Path(pattern).parts
    prefix: list[str] = []
    for part in parts:
        if glob.has_magic(part):
            break
        prefix.append(part)
    return tuple(prefix)


def _has_excluded_dir_after_prefix(path: Path, prefix_len: int) -> bool:
    """Return True if any directory component after the literal prefix is excluded or hidden."""
    for part in path.parent.parts[prefix_len:]:
        if part in (".", ".."):
            continue
        if part in EXCLUDED_DIRS or part.startswith("."):
            return True
    return False


def _resolve_glob_matches(
    effective_pattern: str,
    recursive: bool,
    excluded_files: frozenset[str],
) -> list[Path]:
    """Expand a glob mask and collect matching supported files or directory contents."""
    matches = sorted(glob.glob(effective_pattern, recursive=True))
    prefix_len = len(_literal_prefix_parts(effective_pattern))
    found: list[Path] = []

    for match_str in matches:
        match_path = Path(match_str)
        if _has_excluded_dir_after_prefix(match_path, prefix_len):
            continue
        if match_path.is_dir():
            if match_path.name in EXCLUDED_DIRS or match_path.name.startswith("."):
                continue
            found.extend(_collect_from_directory(match_path, recursive=recursive, excluded_files=excluded_files))
        elif is_supported_file(match_path, excluded_files):
            found.append(match_path)

    return found


def _resolve_single_target(
    raw_target: str,
    base_dir: Optional[str | Path],
    recursive: bool,
    excluded_files: frozenset[str],
) -> list[Path]:
    """Resolve one positional target (file, directory, or glob mask)."""
    target_path = Path(raw_target)
    if base_dir is not None and not target_path.is_absolute():
        effective = str(Path(base_dir) / raw_target)
    else:
        effective = raw_target

    literal = Path(effective)
    if literal.exists():
        if literal.is_file():
            if (
                literal.suffix.lower() in SUPPORTED_EXTENSIONS
                and "_rag" not in literal.name
                and not literal.stem.endswith("_raw")
            ):
                return [literal]
            logger.warning(f"Unsupported or already processed file ignored: {raw_target}")
            return []
        if literal.is_dir():
            return _collect_from_directory(literal, recursive=recursive, excluded_files=excluded_files)

    if glob.has_magic(effective):
        matched = _resolve_glob_matches(effective, recursive=recursive, excluded_files=excluded_files)
        if not matched:
            logger.warning(f"No supported files matched pattern: {raw_target}")
        return matched

    logger.warning(f"Path or pattern not found: {raw_target}")
    return []


def _resolve_legacy_files(
    legacy_files: Sequence[str],
    base_dir: Optional[str | Path],
    recursive: bool,
    excluded_files: frozenset[str],
) -> list[Path]:
    """Resolve legacy --files patterns with glob and substring fallback."""
    root = Path(base_dir) if base_dir is not None else Path(".")
    if not root.exists():
        logger.error(f"Directory not found: {root}")
        return []

    dir_files: Optional[list[Path]] = None
    results: list[Path] = []

    for pattern in legacy_files:
        pattern_path = Path(pattern)
        literal = pattern_path if pattern_path.is_absolute() else root / pattern
        if literal.exists():
            if literal.is_file():
                if is_supported_file(literal, excluded_files):
                    results.append(literal)
            elif literal.is_dir():
                results.extend(_collect_from_directory(literal, recursive=recursive, excluded_files=excluded_files))
            continue

        glob_pattern = pattern if pattern_path.is_absolute() else str(root / pattern)
        if glob.has_magic(glob_pattern):
            results.extend(_resolve_glob_matches(glob_pattern, recursive=recursive, excluded_files=excluded_files))
            continue

        # Legacy substring fallback inside root
        if dir_files is None and root.is_dir():
            dir_files = _collect_from_directory(root, recursive=recursive, excluded_files=excluded_files)
        if dir_files:
            results.extend(f for f in dir_files if pattern in f.name)

    return results


def _deduplicate_paths(paths: Sequence[Path]) -> list[Path]:
    """Deduplicate Paths by resolved path while preserving order."""
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def resolve_input_files(
    targets: Optional[Sequence[str]] = None,
    base_dir: Optional[str | Path] = None,
    legacy_files: Optional[Sequence[str]] = None,
    recursive: bool = False,
    excluded_files: frozenset[str] = EXCLUDED_FILES,
) -> list[Path]:
    """
    Resolve input targets (files, directories, glob masks) into an ordered, deduplicated list of Paths.
    Supports positional targets, optional base_dir (--dir), legacy --files, and recursive traversal.
    """
    collected: list[Path] = []

    if targets:
        for raw_target in targets:
            collected.extend(
                _resolve_single_target(
                    raw_target,
                    base_dir=base_dir,
                    recursive=recursive,
                    excluded_files=excluded_files,
                )
            )
    elif legacy_files:
        collected.extend(
            _resolve_legacy_files(
                legacy_files,
                base_dir=base_dir,
                recursive=recursive,
                excluded_files=excluded_files,
            )
        )
    else:
        root = Path(base_dir) if base_dir is not None else Path(".")
        if not root.exists():
            logger.error(f"Directory not found: {root}")
            return []
        if root.is_file():
            if is_supported_file(root, excluded_files):
                collected.append(root)
        else:
            collected.extend(_collect_from_directory(root, recursive=recursive, excluded_files=excluded_files))

    return _deduplicate_paths(collected)
