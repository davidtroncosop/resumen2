from __future__ import annotations

import logging
from pathlib import Path

from .command import run
from .config import Settings
from .errors import ApiError

LOGGER = logging.getLogger(__name__)


def _request_groq(client, chunk: Path, settings: Settings, mode: str, language: str | None):
    with chunk.open("rb") as audio:
        file_value = (chunk.name, audio.read())
    if mode == "translate":
        return client.audio.translations.create(
            file=file_value,
            model=settings.groq_whisper_model,
            response_format="json",
            temperature=0.0,
        )

    arguments = {
        "file": file_value,
        "model": settings.groq_whisper_model,
        "response_format": "json",
        "temperature": 0.0,
    }
    if language:
        arguments["language"] = language
    return client.audio.transcriptions.create(**arguments)


def _can_split_after(error: Exception) -> bool:
    details = str(error).lower()
    return any(
        marker in details
        for marker in (
            "502",
            "service_unavailable",
            "internal_server_error",
            "timeout",
            "timed out",
        )
    )


def _split_for_retry(chunk: Path, destination: Path, settings: Settings) -> list[Path]:
    ffmpeg = settings.executable("ffmpeg")
    if not ffmpeg:
        raise ApiError("No se encontro FFmpeg para subdividir el audio")

    destination.mkdir(parents=True, exist_ok=True)
    pattern = destination / "audio-%04d.flac"
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            chunk,
            "-af",
            "asetpts=PTS-STARTPTS",
            "-c:a",
            "flac",
            "-f",
            "segment",
            "-segment_time",
            "240",
            "-reset_timestamps",
            "1",
            pattern,
        ]
    )
    parts = sorted(destination.glob("audio-*.flac"))
    if not parts:
        raise ApiError(f"No se pudo subdividir {chunk.name}")
    for part in parts:
        normalized = part.with_name(f"{part.stem}.normalized.flac")
        run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                part,
                "-map",
                "0:a:0",
                "-af",
                "asetpts=PTS-STARTPTS",
                "-c:a",
                "flac",
                normalized,
            ]
        )
        normalized.replace(part)
    return parts


def _request_with_split_fallback(
    client,
    chunk: Path,
    output_dir: Path,
    index: int,
    settings: Settings,
    mode: str,
    language: str | None,
) -> str:
    try:
        result = _request_groq(client, chunk, settings, mode, language)
        text = str(getattr(result, "text", "")).strip()
        if not text:
            raise ApiError("Groq devolvio texto vacio")
        return text
    except Exception as error:
        if not _can_split_after(error):
            raise
        LOGGER.warning(
            "Groq no pudo procesar %s; reintentando en subfragmentos de 4 minutos",
            chunk.name,
        )

    fallback_dir = output_dir / f"fallback-{index:04d}"
    parts = _split_for_retry(chunk, fallback_dir, settings)
    texts: list[str] = []
    for part_index, part in enumerate(parts, start=1):
        cached = fallback_dir / f"transcript-{part_index:04d}.txt"
        if cached.exists() and cached.stat().st_size:
            LOGGER.info(
                "Reutilizando subfragmento %d/%d de audio %d",
                part_index,
                len(parts),
                index,
            )
            texts.append(cached.read_text(encoding="utf-8").strip())
            continue

        LOGGER.info(
            "Procesando subfragmento %d/%d de audio %d con Groq",
            part_index,
            len(parts),
            index,
        )
        try:
            result = _request_groq(client, part, settings, mode, language)
        except Exception as error:
            raise ApiError(
                f"Groq fallo en el subfragmento {part_index}/{len(parts)} "
                f"del audio {index}: {error}"
            ) from error
        text = str(getattr(result, "text", "")).strip()
        if not text:
            raise ApiError(
                f"Groq devolvio texto vacio para el subfragmento "
                f"{part_index}/{len(parts)} del audio {index}"
            )
        cached.write_text(text + "\n", encoding="utf-8")
        texts.append(text)
    return "\n\n".join(texts).strip()


def transcribe_chunks(
    chunks: list[Path],
    output_dir: Path,
    settings: Settings,
    *,
    mode: str = "translate",
    language: str | None = None,
) -> str:
    if mode not in {"translate", "transcribe"}:
        raise ValueError("mode debe ser 'translate' o 'transcribe'")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from groq import Groq
    except ImportError as error:
        raise ApiError(
            "Falta el SDK de Groq. Instala el proyecto con: python3 -m pip install -e ."
        ) from error

    client = Groq(api_key=settings.groq_api_key)
    texts: list[str] = []

    for index, chunk in enumerate(chunks, start=1):
        cached = output_dir / f"transcript-{index:04d}.txt"
        if cached.exists() and cached.stat().st_size:
            LOGGER.info("Reutilizando transcripcion %d/%d", index, len(chunks))
            texts.append(cached.read_text(encoding="utf-8").strip())
            continue

        LOGGER.info("Procesando audio %d/%d con Groq", index, len(chunks))
        try:
            text = _request_with_split_fallback(
                client,
                chunk,
                output_dir,
                index,
                settings,
                mode,
                language,
            )
        except Exception as error:
            raise ApiError(f"Groq fallo en el fragmento {index}: {error}") from error

        if not text:
            raise ApiError(f"Groq devolvio texto vacio para el fragmento {index}")
        cached.write_text(text + "\n", encoding="utf-8")
        texts.append(text)

    transcript = "\n\n".join(texts).strip()
    (output_dir / "transcript.txt").write_text(transcript + "\n", encoding="utf-8")
    return transcript
