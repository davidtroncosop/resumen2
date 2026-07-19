from __future__ import annotations

import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse


def is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def slugify(value: str, fallback: str = "video") -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", normalized).strip("-").lower()
    return slug[:80] or fallback


def timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def split_text(text: str, limit: int) -> list[str]:
    """Divide texto largo intentando respetar parrafos, oraciones y palabras."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    if limit < 100:
        raise ValueError("El limite de texto debe ser al menos 100 caracteres")

    units = [unit.strip() for unit in re.split(r"\n{2,}|(?<=[.!?])\s+", text) if unit.strip()]
    chunks: list[str] = []
    current = ""

    for unit in units:
        pieces = [unit]
        if len(unit) > limit:
            words = unit.split()
            pieces = []
            piece = ""
            for word in words:
                if len(word) > limit:
                    if piece:
                        pieces.append(piece)
                        piece = ""
                    pieces.extend(
                        word[index : index + limit] for index in range(0, len(word), limit)
                    )
                elif not piece or len(piece) + len(word) + 1 <= limit:
                    piece = f"{piece} {word}".strip()
                else:
                    pieces.append(piece)
                    piece = word
            if piece:
                pieces.append(piece)

        for piece in pieces:
            candidate = f"{current} {piece}".strip()
            if current and len(candidate) > limit:
                chunks.append(current)
                current = piece
            else:
                current = candidate

    if current:
        chunks.append(current)
    return chunks


def excerpt(text: str, limit: int = 14_000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n\n[...parte central omitida...]\n\n" + text[-half:]
