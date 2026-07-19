from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

from .command import run
from .config import Settings
from .errors import ApiError
from .utils import split_text

LOGGER = logging.getLogger(__name__)


def _fish_request(text: str, settings: Settings, session: requests.Session) -> bytes:
    headers = {
        "Authorization": f"Bearer {settings.fish_audio_api_key}",
        "Content-Type": "application/json",
        "model": settings.fish_audio_model,
    }
    payload = {
        "text": text,
        "reference_id": settings.fish_audio_voice_id,
        "format": "mp3",
        "normalize": True,
    }
    last_error = "error desconocido"
    for attempt in range(1, settings.fish_audio_retries + 1):
        try:
            response = session.post(
                settings.fish_audio_api_url,
                headers=headers,
                json=payload,
                timeout=settings.fish_audio_timeout_seconds,
            )
            if response.status_code == 200 and response.content:
                return response.content
            details = response.text[:800].strip()
            last_error = f"HTTP {response.status_code}: {details}"
            if response.status_code not in {408, 409, 429, 500, 502, 503, 504}:
                break
        except requests.RequestException as error:
            last_error = str(error)
        if attempt < settings.fish_audio_retries:
            delay = min(30, 2 ** (attempt - 1))
            LOGGER.warning("Fish Audio fallo; reintento %d en %ds", attempt + 1, delay)
            time.sleep(delay)
    raise ApiError(f"Fish Audio no pudo generar un fragmento: {last_error}")


def synthesize(
    transcript: str,
    output_dir: Path,
    settings: Settings,
    *,
    ffmpeg: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    text_chunks = split_text(transcript, settings.fish_audio_chunk_chars)
    if not text_chunks:
        raise ApiError("No hay texto para generar la locucion")

    audio_parts: list[Path] = []
    with requests.Session() as session:
        for index, text in enumerate(text_chunks, start=1):
            part = output_dir / f"voice-{index:04d}.mp3"
            if part.exists() and part.stat().st_size > 1024:
                LOGGER.info("Reutilizando locucion %d/%d", index, len(text_chunks))
            else:
                LOGGER.info("Generando locucion %d/%d con Fish Audio", index, len(text_chunks))
                audio = _fish_request(text, settings, session)
                temporary = part.with_suffix(".mp3.part")
                temporary.write_bytes(audio)
                temporary.replace(part)
            audio_parts.append(part)

    narration = output_dir / "narration.mp3"
    if (
        narration.exists()
        and narration.stat().st_size > 1024
        and narration.stat().st_mtime >= max(part.stat().st_mtime for part in audio_parts)
    ):
        LOGGER.info("Reutilizando locucion combinada")
        return narration

    concat_file = output_dir / "narration-concat.txt"
    concat_lines = []
    for path in audio_parts:
        escaped = str(path.resolve()).replace("'", "'\\''")
        concat_lines.append(f"file '{escaped}'")
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_file,
            "-vn",
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            narration,
        ]
    )
    return narration
