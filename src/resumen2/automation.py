from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from .config import Settings
from .errors import ApiError, ConfigurationError
from .media import ensure_free_space, require_media_tools
from .metadata import VideoMetadata, load_metadata
from .pipeline import PipelineOptions, PipelineResult, run_pipeline
from .sync import synchronize_job
from .utils import is_url, slugify, timestamp, write_json
from .youtube import (
    fetch_video_state,
    update_job_visibility,
    upload_job,
    verify_video_availability,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AutomationOptions:
    source: str
    visibility: str = "private"
    thumbnails: bool = True
    speech_mode: str = "translate"
    source_language: str | None = None
    resume_dir: Path | None = None
    target_seconds: float = 60.0
    workers: int = 3
    processing_timeout_seconds: int = 1800
    link_timeout_seconds: int = 120


@dataclass(frozen=True, slots=True)
class AutomationPreflight:
    output_dir: Path
    ffmpeg: str
    ffprobe: str
    javascript_runtime: str | None
    external_volume: Path | None


@dataclass(frozen=True, slots=True)
class AutomationResult:
    job_dir: Path
    video: Path
    thumbnail: Path | None
    metadata: VideoMetadata
    youtube_id: str
    visibility: str
    processing_status: str
    link_verified: bool

    @property
    def youtube_url(self) -> str:
        return f"https://youtu.be/{self.youtube_id}"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _load_manifest(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"Manifest invalido: {path}") from error
    if not isinstance(payload, dict):
        raise ConfigurationError(f"Manifest invalido: {path}")
    return payload


def _record_automation(
    job_dir: Path,
    *,
    status: str | None = None,
    stage: str | None = None,
    stage_status: str | None = None,
    details: dict[str, object] | None = None,
    options: AutomationOptions | None = None,
    error: str | None = None,
) -> None:
    manifest_path = job_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)
    raw_automation = manifest.get("automation")
    automation = dict(raw_automation) if isinstance(raw_automation, dict) else {}
    if options:
        automation.update(
            {
                "requested_visibility": options.visibility,
                "target_block_seconds": options.target_seconds,
                "workers": options.workers,
                "processing_timeout_seconds": options.processing_timeout_seconds,
            }
        )
    if status:
        automation["status"] = status
    automation["updated_at"] = _now()
    if status == "running":
        automation.setdefault("started_at", automation["updated_at"])
        automation.pop("error", None)
    if status == "complete":
        automation["completed_at"] = automation["updated_at"]
        automation.pop("error", None)
        manifest.pop("error", None)
    if error:
        automation["error"] = error

    raw_stages = automation.get("stages")
    stages = dict(raw_stages) if isinstance(raw_stages, dict) else {}
    if stage and stage_status:
        stage_value: dict[str, object] = {
            "status": stage_status,
            "updated_at": automation["updated_at"],
        }
        if details:
            stage_value.update(details)
        stages[stage] = stage_value
    automation["stages"] = stages
    manifest["automation"] = automation
    write_json(manifest_path, manifest)


def _external_volume(path: Path) -> Path | None:
    parts = path.resolve().parts
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "Volumes":
        return Path(parts[0], parts[1], parts[2])
    return None


def _missing_modules(options: AutomationOptions, settings: Settings) -> list[str]:
    modules = {
        "groq": "groq",
        "requests": "requests",
        "googleapiclient": "google-api-python-client",
    }
    if is_url(options.source):
        modules["yt_dlp"] = "yt-dlp"
    if options.thumbnails:
        modules["openai"] = "openai"
        modules["PIL"] = "Pillow"
        if settings.thumbnail_mode in {"frames", "hybrid"}:
            modules["rembg"] = "rembg[cpu]"
    return [
        package
        for module, package in modules.items()
        if importlib.util.find_spec(module) is None
    ]


def _validate_oauth_files(settings: Settings) -> None:
    try:
        secrets = json.loads(
            settings.youtube_client_secrets_file.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(
            f"Credenciales OAuth invalidas: {settings.youtube_client_secrets_file}"
        ) from error
    if not isinstance(secrets, dict) or not any(key in secrets for key in ("installed", "web")):
        raise ConfigurationError(
            "client_secrets.json no contiene credenciales OAuth de tipo installed o web"
        )
    if settings.youtube_token_file.exists():
        try:
            token = json.loads(settings.youtube_token_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ConfigurationError(
                f"Token OAuth invalido: {settings.youtube_token_file}"
            ) from error
        if not isinstance(token, dict):
            raise ConfigurationError(f"Token OAuth invalido: {settings.youtube_token_file}")


def preflight_automation(
    options: AutomationOptions,
    settings: Settings,
) -> AutomationPreflight:
    if options.visibility not in {"private", "unlisted", "public"}:
        raise ConfigurationError("--visibility debe ser private, unlisted o public")
    if options.speech_mode not in {"translate", "transcribe"}:
        raise ConfigurationError("--mode debe ser translate o transcribe")
    if not 30.0 <= options.target_seconds <= 90.0:
        raise ConfigurationError("--target-seconds debe estar entre 30 y 90")
    if not 1 <= options.workers <= 6:
        raise ConfigurationError("--workers debe estar entre 1 y 6")
    if options.processing_timeout_seconds < 0 or options.link_timeout_seconds < 0:
        raise ConfigurationError("Los tiempos de espera no pueden ser negativos")

    settings.validate(thumbnails=options.thumbnails, upload=True)
    _validate_oauth_files(settings)
    missing = _missing_modules(options, settings)
    if missing:
        raise ConfigurationError(
            "Faltan dependencias de Python: " + ", ".join(sorted(missing))
        )

    if not is_url(options.source):
        source = Path(options.source).expanduser().resolve()
        if not source.is_file():
            raise ConfigurationError(f"No existe el video de entrada: {source}")

    volume = _external_volume(settings.output_dir)
    if volume and (not volume.is_dir() or not os.path.ismount(volume)):
        raise ConfigurationError(
            f"El disco externo no esta conectado o montado: {volume}"
        )

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(settings.output_dir, os.W_OK):
        raise ConfigurationError(
            f"La carpeta de salida no permite escritura: {settings.output_dir}"
        )
    ensure_free_space(settings.output_dir, settings.minimum_free_space_gb)
    ffmpeg, ffprobe = require_media_tools(settings)

    javascript_runtime = settings.executable("deno") or shutil.which("node")
    if is_url(options.source) and not javascript_runtime:
        raise ConfigurationError(
            "Las URLs requieren Deno o Node para que yt-dlp funcione de forma confiable"
        )
    return AutomationPreflight(
        output_dir=settings.output_dir,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        javascript_runtime=javascript_runtime,
        external_volume=volume,
    )


def _new_job_dir(source: str, settings: Settings) -> Path:
    source_name = source if is_url(source) else Path(source).stem
    return settings.output_dir / f"{timestamp()}-{slugify(source_name)}"


def _valid_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _base_result(job_dir: Path, *, thumbnails: bool) -> PipelineResult | None:
    final_video = job_dir / "video" / "final.mp4"
    metadata_path = job_dir / "metadata.json"
    thumbnail = job_dir / "thumbnails" / "selected-thumbnail.jpg"
    if not _valid_file(final_video) or not _valid_file(metadata_path):
        return None
    if thumbnails and not _valid_file(thumbnail):
        return None
    manifest = _load_manifest(job_dir / "manifest.json")
    return PipelineResult(
        job_dir=job_dir,
        video=final_video,
        thumbnail=thumbnail if thumbnails else None,
        metadata=load_metadata(metadata_path),
        youtube_id=str(manifest.get("youtube_id") or ""),
    )


def _sync_result(job_dir: Path) -> Path | None:
    output = job_dir / "video" / "final-synced.mp4"
    manifest_path = job_dir / "sync" / "manifest.json"
    if not _valid_file(output) or not _valid_file(manifest_path):
        return None
    manifest = _load_manifest(manifest_path)
    return output if manifest.get("status") == "complete" else None


def _sync_inputs_ready(job_dir: Path) -> bool:
    manifest = _load_manifest(job_dir / "manifest.json")
    source_value = str(manifest.get("source_video") or "")
    source_ready = _valid_file(Path(source_value).expanduser()) if source_value else False
    if not source_ready:
        source_ready = any(
            _valid_file(path)
            for path in (job_dir / "source").glob("video.*")
            if path.suffix not in {".part", ".ytdl", ".json"}
        )
    chunks_ready = any(
        _valid_file(path)
        for path in (job_dir / "audio" / "source_chunks").glob("audio-*.flac")
    )
    return source_ready and chunks_ready


def _store_synced_video(job_dir: Path, video: Path) -> None:
    manifest_path = job_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest["synced_video"] = str(video)
    write_json(manifest_path, manifest)


def _store_verification(job_dir: Path, youtube_id: str, visibility: str) -> None:
    manifest_path = job_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest.update(
        {
            "youtube_id": youtube_id,
            "youtube_url": f"https://youtu.be/{youtube_id}",
            "youtube_privacy_status": visibility,
            "youtube_link_verified": True,
            "youtube_link_verified_at": _now(),
        }
    )
    write_json(manifest_path, manifest)


def run_automatic_pipeline(
    options: AutomationOptions,
    settings: Settings,
) -> AutomationResult:
    preflight_automation(options, settings)
    if options.resume_dir:
        job_dir = options.resume_dir.expanduser().resolve()
        if not job_dir.is_dir():
            raise ConfigurationError(f"No existe el trabajo para reanudar: {job_dir}")
    else:
        job_dir = _new_job_dir(options.source, settings)
        job_dir.mkdir(parents=True, exist_ok=False)

    _record_automation(job_dir, status="running", options=options)
    current_stage = "base_pipeline"
    try:
        synced_video = _sync_result(job_dir)
        base = _base_result(job_dir, thumbnails=options.thumbnails)
        if base and (synced_video or _sync_inputs_ready(job_dir)):
            LOGGER.info("1/5 Reutilizando pipeline base completo")
        else:
            LOGGER.info("1/5 Ejecutando descarga, traduccion, voz, video base y miniatura")
            pipeline_settings = replace(settings, keep_source_video=True)
            base = run_pipeline(
                PipelineOptions(
                    source=options.source,
                    upload=False,
                    thumbnails=options.thumbnails,
                    speech_mode=options.speech_mode,
                    source_language=options.source_language,
                    resume_dir=job_dir,
                ),
                pipeline_settings,
            )
        _record_automation(
            job_dir,
            stage="base_pipeline",
            stage_status="complete",
            details={"video": str(base.video)},
        )

        current_stage = "scene_sync"
        if synced_video:
            LOGGER.info("2/5 Reutilizando version sincronizada por escenas")
        else:
            LOGGER.info("2/5 Sincronizando narracion e imagenes por escenas")
            synced_video = synchronize_job(
                job_dir,
                settings,
                target_seconds=options.target_seconds,
                workers=options.workers,
            )
        _store_synced_video(job_dir, synced_video)
        _record_automation(
            job_dir,
            stage="scene_sync",
            stage_status="complete",
            details={"video": str(synced_video)},
        )

        current_stage = "youtube_upload"
        LOGGER.info("3/5 Subiendo primero como privado y esperando procesamiento")
        private_settings = replace(settings, youtube_privacy_status="private")
        youtube_id = upload_job(
            job_dir,
            private_settings,
            reupload_missing=True,
            processing_timeout_seconds=options.processing_timeout_seconds,
        )
        state = fetch_video_state(youtube_id, settings)
        if not state.ready:
            raise ApiError(
                "YouTube conserva la carga, pero no termino de procesarla dentro del tiempo "
                "configurado; reanuda el mismo trabajo para continuar sin duplicarla"
            )
        _record_automation(
            job_dir,
            stage="youtube_upload",
            stage_status="complete",
            details={
                "youtube_id": youtube_id,
                "upload_status": state.upload_status,
                "processing_status": state.processing_status,
            },
        )

        current_stage = "visibility"
        LOGGER.info("4/5 Aplicando visibilidad final: %s", options.visibility)
        state = update_job_visibility(job_dir, options.visibility, settings)
        _record_automation(
            job_dir,
            stage="visibility",
            stage_status="complete",
            details={"privacy_status": state.privacy_status},
        )

        current_stage = "verification"
        LOGGER.info("5/5 Verificando estado y enlace final")
        state = verify_video_availability(
            youtube_id,
            options.visibility,
            settings,
            timeout_seconds=options.link_timeout_seconds,
        )
        _store_verification(job_dir, youtube_id, state.privacy_status)
        _record_automation(
            job_dir,
            status="complete",
            stage="verification",
            stage_status="complete",
            details={
                "youtube_url": f"https://youtu.be/{youtube_id}",
                "privacy_status": state.privacy_status,
                "processing_status": state.processing_status,
                "link_verified": True,
            },
        )

        if not settings.keep_source_video:
            manifest = _load_manifest(job_dir / "manifest.json")
            source_value = str(manifest.get("source_video") or "")
            if source_value:
                source_path = Path(source_value).expanduser().resolve()
                if source_path.is_file():
                    source_path.unlink()

        return AutomationResult(
            job_dir=job_dir,
            video=synced_video,
            thumbnail=base.thumbnail,
            metadata=base.metadata,
            youtube_id=youtube_id,
            visibility=state.privacy_status,
            processing_status=state.processing_status,
            link_verified=True,
        )
    except Exception as error:
        _record_automation(
            job_dir,
            status="failed",
            stage=current_stage,
            stage_status="failed",
            error=str(error),
        )
        raise
