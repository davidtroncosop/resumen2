from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .downloader import AcquiredSource, acquire
from .media import (
    compact_video,
    compose_video,
    detect_silences,
    ensure_free_space,
    extract_audio_chunks,
    keep_intervals,
    make_contact_sheet,
    probe_duration,
    require_media_tools,
)
from .metadata import VideoMetadata, build_metadata, load_metadata
from .speech import synthesize
from .thumbnail import choose_best, generate_variants
from .transcription import transcribe_chunks
from .utils import slugify, timestamp, write_json
from .youtube import upload as upload_to_youtube

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineOptions:
    source: str
    upload: bool = False
    thumbnails: bool = True
    speech_mode: str = "translate"
    source_language: str | None = None
    resume_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class PipelineResult:
    job_dir: Path
    video: Path
    thumbnail: Path | None
    metadata: VideoMetadata
    youtube_id: str = ""


def _clean_stale_partials(settings: Settings) -> None:
    if not settings.cleanup_partials or not settings.output_dir.exists():
        return
    cutoff = time.time() - settings.partial_max_age_hours * 3600
    for path in settings.output_dir.rglob("*.part"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            LOGGER.warning("No se pudo limpiar el parcial %s", path)


def _job_dir(options: PipelineOptions, settings: Settings) -> Path:
    if options.resume_dir:
        job_dir = options.resume_dir.expanduser().resolve()
    else:
        source_name = Path(options.source).stem if "://" not in options.source else options.source
        job_dir = settings.output_dir / f"{timestamp()}-{slugify(source_name)}"
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def _load_manifest(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _resume_source(
    options: PipelineOptions, manifest: dict[str, object]
) -> AcquiredSource | None:
    if not options.resume_dir:
        return None
    source_value = manifest.get("source_video")
    if not isinstance(source_value, str) or not source_value:
        return None
    source_path = Path(source_value).expanduser().resolve()
    if not source_path.is_file() or not source_path.stat().st_size:
        return None
    title = str(manifest.get("source_title") or source_path.stem)
    webpage_url = str(manifest.get("source_url") or options.source)
    return AcquiredSource(path=source_path, title=title, webpage_url=webpage_url)


def _resume_audio_chunks(
    options: PipelineOptions, job_dir: Path, max_upload_mb: int
) -> list[Path]:
    if not options.resume_dir:
        return []
    chunks = sorted((job_dir / "audio" / "source_chunks").glob("audio-*.flac"))
    limit_bytes = max_upload_mb * 1024 * 1024
    if chunks and all(0 < chunk.stat().st_size <= limit_bytes for chunk in chunks):
        return chunks
    return []


def run_pipeline(options: PipelineOptions, settings: Settings) -> PipelineResult:
    settings.validate(thumbnails=options.thumbnails, upload=options.upload)
    ffmpeg, ffprobe = require_media_tools(settings)
    _clean_stale_partials(settings)
    ensure_free_space(settings.output_dir, settings.minimum_free_space_gb)

    job_dir = _job_dir(options, settings)
    manifest_path = job_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest.update(
        {
            "status": "running",
            "source_input": options.source,
            "job_dir": str(job_dir),
            "speech_mode": options.speech_mode,
        }
    )
    write_json(manifest_path, manifest)

    try:
        LOGGER.info("1/8 Adquiriendo video")
        source = _resume_source(options, manifest)
        if source:
            LOGGER.info("Reutilizando video descargado: %s", source.path)
        else:
            source = acquire(options.source, job_dir, settings)
        manifest.update(
            {
                "source_video": str(source.path),
                "source_title": source.title,
                "source_url": source.webpage_url,
            }
        )
        write_json(manifest_path, manifest)

        LOGGER.info("2/8 Extrayendo y dividiendo audio")
        chunks = _resume_audio_chunks(options, job_dir, settings.groq_max_upload_mb)
        if chunks:
            LOGGER.info("Reutilizando %d fragmentos de audio", len(chunks))
        else:
            chunks = extract_audio_chunks(
                source.path,
                job_dir / "audio" / "source_chunks",
                ffmpeg=ffmpeg,
                chunk_seconds=settings.groq_audio_chunk_seconds,
                max_upload_mb=settings.groq_max_upload_mb,
            )

        LOGGER.info("3/8 Transcribiendo o traduciendo con Groq")
        transcript = transcribe_chunks(
            chunks,
            job_dir / "transcript",
            settings,
            mode=options.speech_mode,
            language=options.source_language,
        )
        manifest["transcript"] = str(job_dir / "transcript" / "transcript.txt")
        write_json(manifest_path, manifest)

        metadata_path = job_dir / "metadata.json"
        if metadata_path.is_file():
            LOGGER.info("Reutilizando metadatos existentes: %s", metadata_path)
            metadata = load_metadata(metadata_path)
        else:
            metadata = build_metadata(transcript, source.title, settings)
            write_json(metadata_path, metadata.as_dict())
        manifest["metadata"] = str(metadata_path)
        write_json(manifest_path, manifest)

        LOGGER.info("4/8 Generando locucion con Fish Audio")
        narration = synthesize(transcript, job_dir / "audio" / "voice", settings, ffmpeg=ffmpeg)
        manifest["narration"] = str(narration)
        write_json(manifest_path, manifest)

        LOGGER.info("5/8 Preparando cortes dinamicos")
        edit_source = source.path
        silence_removed = 0.0
        compacted_video = job_dir / "video" / "compacted.mp4"
        if options.resume_dir and "silence_removed_percent" in manifest:
            silence_removed = float(manifest["silence_removed_percent"])
            if silence_removed and compacted_video.is_file():
                LOGGER.info("Reutilizando video compactado (%.2f%% de silencio removido)", silence_removed)
                edit_source = compacted_video
            else:
                LOGGER.info("Reutilizando analisis de silencios (%.2f%% removido)", silence_removed)
        elif settings.dynamic_cuts:
            source_duration = probe_duration(source.path, ffprobe)
            silences = detect_silences(
                source.path,
                ffmpeg=ffmpeg,
                threshold_db=settings.silence_threshold_db,
                minimum_seconds=settings.silence_min_seconds,
                duration=source_duration,
            )
            intervals, silence_removed = keep_intervals(
                source_duration,
                silences,
                settings.silence_padding_seconds,
                settings.max_silence_removal_percent,
            )
            if silence_removed:
                LOGGER.info("Se eliminara %.2f%% de silencio", silence_removed)
            elif silences:
                LOGGER.info("Los cortes de silencio se omitieron por el limite de seguridad")
            if silence_removed:
                edit_source = compact_video(
                    source.path,
                    compacted_video,
                    intervals,
                    ffmpeg=ffmpeg,
                )
        manifest["silence_removed_percent"] = round(silence_removed, 3)

        LOGGER.info("6/8 Sincronizando video y locucion")
        final_video = job_dir / "video" / "final.mp4"
        audio_duration, final_duration = compose_video(
            edit_source,
            narration,
            final_video,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            tolerance=settings.sync_tolerance_seconds,
        )
        manifest.update(
            {
                "final_video": str(final_video),
                "narration_duration_seconds": round(audio_duration, 3),
                "final_duration_seconds": round(final_duration, 3),
            }
        )
        write_json(manifest_path, manifest)

        selected_thumbnail: Path | None = None
        if options.thumbnails:
            LOGGER.info("7/8 Generando y revisando miniaturas")
            reference = None
            if settings.thumbnail_mode in {"frames", "hybrid"}:
                reference = make_contact_sheet(
                    source.path,
                    job_dir / "thumbnails" / "reference-sheet.jpg",
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    frame_count=settings.thumbnail_frame_count,
                )
            variants = generate_variants(
                reference,
                transcript,
                metadata,
                job_dir / "thumbnails",
                settings,
            )
            selected = choose_best(variants, metadata, settings)
            selected_thumbnail = job_dir / "thumbnails" / "selected-thumbnail.jpg"
            shutil.copy2(selected, selected_thumbnail)
            manifest["thumbnail"] = str(selected_thumbnail)
            write_json(manifest_path, manifest)
        else:
            LOGGER.info("7/8 Miniaturas omitidas")

        youtube_id = ""
        if options.upload:
            LOGGER.info("8/8 Subiendo a YouTube")
            youtube_id = upload_to_youtube(final_video, selected_thumbnail, metadata, settings)
            manifest["youtube_id"] = youtube_id
            manifest["youtube_url"] = f"https://youtu.be/{youtube_id}"
        else:
            LOGGER.info("8/8 Subida omitida (usa --upload para activarla)")

        if not settings.keep_source_video and source.path.exists():
            source.path.unlink()
        manifest["status"] = "complete"
        manifest.pop("error", None)
        write_json(manifest_path, manifest)
        return PipelineResult(
            job_dir=job_dir,
            video=final_video,
            thumbnail=selected_thumbnail,
            metadata=metadata,
            youtube_id=youtube_id,
        )
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        write_json(manifest_path, manifest)
        raise
