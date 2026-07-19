from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import Settings
from .errors import ApiError, ConfigurationError
from .metadata import VideoMetadata, load_metadata
from .utils import write_json

LOGGER = logging.getLogger(__name__)
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}
PROCESSING_TIMEOUT_SECONDS = 300
PROCESSING_POLL_SECONDS = 5
WATCH_URL_TIMEOUT_SECONDS = 120
WRITABLE_STATUS_FIELDS = (
    "license",
    "embeddable",
    "publicStatsViewable",
    "selfDeclaredMadeForKids",
    "containsSyntheticMedia",
)


@dataclass(frozen=True, slots=True)
class YouTubeUploadResult:
    video_id: str
    thumbnail_status: str

    @property
    def url(self) -> str:
        return f"https://youtu.be/{self.video_id}"


@dataclass(frozen=True, slots=True)
class YouTubeVideoState:
    exists: bool
    upload_status: str = ""
    processing_status: str = ""
    privacy_status: str = ""
    failure_reason: str = ""
    failure_message: str = ""

    @property
    def ready(self) -> bool:
        return self.upload_status == "processed" and self.processing_status == "succeeded"


def _service(settings: Settings, *, force_reauthorize: bool = False):
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as error:
        raise ApiError(
            "Faltan las librerias de Google. Instala con: python3 -m pip install -e ."
        ) from error

    credentials = None
    if settings.youtube_token_file.exists() and not force_reauthorize:
        credentials = Credentials.from_authorized_user_file(
            str(settings.youtube_token_file), SCOPES
        )
    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
    if not credentials or not credentials.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            str(settings.youtube_client_secrets_file), SCOPES
        )
        credentials = flow.run_local_server(
            port=0,
            prompt="consent" if force_reauthorize else None,
            include_granted_scopes="true",
        )
    settings.youtube_token_file.parent.mkdir(parents=True, exist_ok=True)
    settings.youtube_token_file.write_text(credentials.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


def _resumable(request) -> dict[str, object]:
    try:
        from googleapiclient.errors import HttpError
    except ImportError as error:
        raise ApiError("No esta instalada la libreria de Google API") from error

    response = None
    retries = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                LOGGER.info("Subida a YouTube: %.1f%%", status.progress() * 100)
        except HttpError as error:
            if error.resp.status not in RETRIABLE_STATUS_CODES or retries >= 8:
                raise ApiError(f"YouTube rechazo la subida: {error}") from error
            retries += 1
            delay = random.random() * (2**retries)
            LOGGER.warning("YouTube no respondio; reintento en %.1fs", delay)
            time.sleep(delay)
    if not isinstance(response, dict) or not response.get("id"):
        raise ApiError(f"Respuesta inesperada al subir a YouTube: {response!r}")
    return response


def _set_thumbnail(youtube, video_id: str, thumbnail: Path) -> bool:
    try:
        from googleapiclient.http import MediaFileUpload
    except ImportError as error:
        raise ApiError("No esta instalada la libreria de Google API") from error

    thumbnail_media = MediaFileUpload(str(thumbnail), mimetype="image/jpeg", resumable=False)
    try:
        youtube.thumbnails().set(videoId=video_id, media_body=thumbnail_media).execute()
    except Exception as error:
        # El video ya existe en este punto. No debemos presentar toda la subida como
        # fallida ni provocar que un reintento cree un duplicado.
        LOGGER.warning(
            "Video subido, pero YouTube no permitio aplicar la miniatura: %s", error
        )
        return False
    LOGGER.info("Miniatura personalizada aplicada")
    return True


def upload_with_status(
    video: Path,
    thumbnail: Path | None,
    metadata: VideoMetadata,
    settings: Settings,
) -> YouTubeUploadResult:
    try:
        from googleapiclient.http import MediaFileUpload
    except ImportError as error:
        raise ApiError("No esta instalada la libreria de Google API") from error

    youtube = _service(settings)
    body = {
        "snippet": {
            "title": metadata.title,
            "description": metadata.description,
            "tags": list(metadata.tags),
            "categoryId": settings.youtube_category_id,
        },
        "status": {"privacyStatus": settings.youtube_privacy_status},
    }
    media = MediaFileUpload(
        str(video), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True
    )
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = _resumable(request)
    video_id = str(response["id"])
    LOGGER.info("Video subido: https://youtu.be/%s", video_id)

    thumbnail_status = "not_requested"
    if thumbnail:
        thumbnail_status = "applied" if _set_thumbnail(youtube, video_id, thumbnail) else "failed"
    return YouTubeUploadResult(video_id=video_id, thumbnail_status=thumbnail_status)


def upload(
    video: Path,
    thumbnail: Path | None,
    metadata: VideoMetadata,
    settings: Settings,
) -> str:
    return upload_with_status(video, thumbnail, metadata, settings).video_id


def fetch_video_state(video_id: str, settings: Settings) -> YouTubeVideoState:
    youtube = _service(settings)
    try:
        response = youtube.videos().list(
            part="status,processingDetails",
            id=video_id,
        ).execute()
    except Exception as error:
        raise ApiError(f"No se pudo verificar el video en YouTube: {error}") from error
    items = response.get("items") if isinstance(response, dict) else None
    if not isinstance(items, list) or not items:
        return YouTubeVideoState(exists=False)
    item = items[0] if isinstance(items[0], dict) else {}
    status = item.get("status") if isinstance(item.get("status"), dict) else {}
    processing = (
        item.get("processingDetails")
        if isinstance(item.get("processingDetails"), dict)
        else {}
    )
    return YouTubeVideoState(
        exists=True,
        upload_status=str(status.get("uploadStatus") or ""),
        processing_status=str(processing.get("processingStatus") or ""),
        privacy_status=str(status.get("privacyStatus") or ""),
        failure_reason=str(processing.get("processingFailureReason") or ""),
        failure_message=str(processing.get("processingFailureMessage") or ""),
    )


def wait_for_processing(
    video_id: str,
    settings: Settings,
    *,
    timeout_seconds: int = PROCESSING_TIMEOUT_SECONDS,
    poll_seconds: int = PROCESSING_POLL_SECONDS,
) -> YouTubeVideoState:
    deadline = time.monotonic() + max(0, timeout_seconds)
    missing_polls = 0
    last_state = YouTubeVideoState(exists=False)
    while True:
        state = fetch_video_state(video_id, settings)
        last_state = state
        if not state.exists:
            missing_polls += 1
            if missing_polls >= 2:
                raise ApiError(
                    f"YouTube creo el ID {video_id}, pero luego el video desaparecio"
                )
        else:
            missing_polls = 0
            if state.ready:
                LOGGER.info("Procesamiento de YouTube completado")
                return state
            if state.processing_status in {"failed", "terminated"} or state.upload_status in {
                "failed",
                "rejected",
                "deleted",
            }:
                detail = state.failure_reason or state.failure_message or state.upload_status
                raise ApiError(f"YouTube no pudo procesar el video: {detail}")

        if time.monotonic() >= deadline:
            LOGGER.warning(
                "La subida existe, pero YouTube sigue procesandola (%s)",
                last_state.processing_status or "pendiente",
            )
            return last_state
        LOGGER.info(
            "Esperando procesamiento de YouTube: %s",
            state.processing_status or "propagando",
        )
        time.sleep(max(1, poll_seconds))


def _wait_for_processing_timeout(
    video_id: str,
    settings: Settings,
    timeout_seconds: int,
) -> YouTubeVideoState:
    if timeout_seconds == PROCESSING_TIMEOUT_SECONDS:
        return wait_for_processing(video_id, settings)
    return wait_for_processing(
        video_id,
        settings,
        timeout_seconds=max(0, timeout_seconds),
    )


def apply_thumbnail(video_id: str, thumbnail: Path, settings: Settings) -> bool:
    return _set_thumbnail(_service(settings), video_id, thumbnail)


def update_video_visibility(
    video_id: str,
    visibility: str,
    settings: Settings,
) -> YouTubeVideoState:
    if visibility not in {"private", "unlisted", "public"}:
        raise ConfigurationError("La visibilidad debe ser private, unlisted o public")

    youtube = _service(settings)
    try:
        response = youtube.videos().list(part="status", id=video_id).execute()
    except Exception as error:
        raise ApiError(f"No se pudo leer la visibilidad de YouTube: {error}") from error
    items = response.get("items") if isinstance(response, dict) else None
    if not isinstance(items, list) or not items:
        raise ApiError(f"El video {video_id} ya no existe en YouTube")

    current = items[0].get("status") if isinstance(items[0], dict) else None
    current = current if isinstance(current, dict) else {}
    status: dict[str, object] = {"privacyStatus": visibility}
    for field in WRITABLE_STATUS_FIELDS:
        if field in current:
            status[field] = current[field]

    try:
        updated = youtube.videos().update(
            part="status",
            body={"id": video_id, "status": status},
        ).execute()
    except Exception as error:
        raise ApiError(
            f"YouTube no permitio cambiar la visibilidad a {visibility}: {error}"
        ) from error
    updated_status = updated.get("status") if isinstance(updated, dict) else None
    actual = (
        str(updated_status.get("privacyStatus") or "")
        if isinstance(updated_status, dict)
        else ""
    )
    if actual and actual != visibility:
        raise ApiError(
            f"YouTube mantuvo el video como {actual} en vez de {visibility}"
        )

    state = fetch_video_state(video_id, settings)
    if not state.exists or state.privacy_status != visibility:
        actual = state.privacy_status or "desconocida"
        raise ApiError(
            f"No se pudo confirmar la visibilidad {visibility}; YouTube informa {actual}"
        )
    LOGGER.info("Visibilidad de YouTube actualizada: %s", visibility)
    return state


def verify_video_availability(
    video_id: str,
    expected_visibility: str,
    settings: Settings,
    *,
    timeout_seconds: int = WATCH_URL_TIMEOUT_SECONDS,
    poll_seconds: int = PROCESSING_POLL_SECONDS,
    session: requests.Session | None = None,
) -> YouTubeVideoState:
    if expected_visibility not in {"private", "unlisted", "public"}:
        raise ConfigurationError("La visibilidad debe ser private, unlisted o public")

    deadline = time.monotonic() + max(0, timeout_seconds)
    own_session = session is None
    client = session or requests.Session()
    try:
        while True:
            state = fetch_video_state(video_id, settings)
            api_ready = (
                state.exists
                and state.ready
                and state.privacy_status == expected_visibility
            )
            link_ready = expected_visibility == "private"
            if api_ready and not link_ready:
                try:
                    response = client.get(
                        "https://www.youtube.com/oembed",
                        params={
                            "url": f"https://www.youtube.com/watch?v={video_id}",
                            "format": "json",
                        },
                        timeout=20,
                    )
                    link_ready = response.status_code == 200
                except requests.RequestException:
                    link_ready = False
            if api_ready and link_ready:
                LOGGER.info("Enlace de YouTube verificado: https://youtu.be/%s", video_id)
                return state
            if time.monotonic() >= deadline:
                details = (
                    f"existe={state.exists}, subida={state.upload_status or 'desconocida'}, "
                    f"procesamiento={state.processing_status or 'desconocido'}, "
                    f"visibilidad={state.privacy_status or 'desconocida'}"
                )
                raise ApiError(
                    f"YouTube no confirmo el enlace https://youtu.be/{video_id} ({details})"
                )
            time.sleep(max(1, poll_seconds))
    finally:
        if own_session:
            client.close()


def _validated_title(title: str) -> str:
    cleaned = " ".join(title.split()).strip()
    if not cleaned:
        raise ConfigurationError("El titulo de YouTube no puede estar vacio")
    if len(cleaned) > 100:
        raise ConfigurationError(
            f"El titulo tiene {len(cleaned)} caracteres; YouTube permite un maximo de 100"
        )
    if "<" in cleaned or ">" in cleaned:
        raise ConfigurationError("El titulo de YouTube no puede contener < ni >")
    return cleaned


def update_video_title(
    video_id: str,
    title: str,
    metadata: VideoMetadata,
    settings: Settings,
) -> None:
    title = _validated_title(title)
    body = {
        "id": video_id,
        "snippet": {
            "title": title,
            "description": metadata.description,
            "tags": list(metadata.tags),
            "categoryId": settings.youtube_category_id,
            "defaultLanguage": "en",
        },
    }
    try:
        from googleapiclient.errors import HttpError
    except ImportError as error:
        raise ApiError("No esta instalada la libreria de Google API") from error

    youtube = _service(settings)
    try:
        youtube.videos().update(part="snippet", body=body).execute()
    except HttpError as error:
        if error.resp.status != 403 or "insufficientPermissions" not in str(error):
            raise ApiError(f"YouTube no permitio actualizar el titulo: {error}") from error
        LOGGER.info("YouTube requiere ampliar el permiso OAuth para editar metadata")
        youtube = _service(settings, force_reauthorize=True)
        try:
            youtube.videos().update(part="snippet", body=body).execute()
        except Exception as retry_error:
            raise ApiError(
                f"YouTube no permitio actualizar el titulo: {retry_error}"
            ) from retry_error
    except Exception as error:
        raise ApiError(f"YouTube no permitio actualizar el titulo: {error}") from error
    LOGGER.info("Titulo de YouTube actualizado: %s", title)


def update_job_title(job_dir: Path, title: str, settings: Settings) -> None:
    job_dir = job_dir.expanduser().resolve()
    title = _validated_title(title)
    metadata_path = job_dir / "metadata.json"
    metadata = load_metadata(metadata_path)
    updated_metadata = VideoMetadata(
        title=title,
        description=metadata.description,
        tags=metadata.tags,
        hook=metadata.hook,
    )

    manifest_path = job_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"No se pudo leer {manifest_path}") from error
    if not isinstance(manifest, dict):
        raise ConfigurationError(f"Manifest invalido: {manifest_path}")

    video_id = str(manifest.get("youtube_id") or "").strip()
    if video_id:
        update_video_title(video_id, title, updated_metadata, settings)

    payload = {
        "title": updated_metadata.title,
        "description": updated_metadata.description,
        "tags": list(updated_metadata.tags),
        "hook": updated_metadata.hook,
    }
    write_json(metadata_path, payload)
    manifest["youtube_title"] = title
    write_json(manifest_path, manifest)


def update_job_visibility(
    job_dir: Path,
    visibility: str,
    settings: Settings,
) -> YouTubeVideoState:
    job_dir = job_dir.expanduser().resolve()
    manifest_path = job_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"No se pudo leer {manifest_path}") from error
    if not isinstance(manifest, dict):
        raise ConfigurationError(f"Manifest invalido: {manifest_path}")
    video_id = str(manifest.get("youtube_id") or "").strip()
    if not video_id:
        raise ConfigurationError("El trabajo aun no tiene un ID de YouTube")

    state = fetch_video_state(video_id, settings)
    if not state.exists:
        raise ApiError(f"El video {video_id} ya no existe en YouTube")
    if state.privacy_status != visibility:
        state = update_video_visibility(video_id, visibility, settings)
    manifest["youtube_privacy_status"] = state.privacy_status or visibility
    manifest["youtube_upload_status"] = state.upload_status or "uploaded"
    manifest["youtube_processing_status"] = state.processing_status or "processing"
    write_json(manifest_path, manifest)
    return state


def _archive_missing_upload(manifest: dict[str, object]) -> None:
    video_id = str(manifest.get("youtube_id") or "").strip()
    if not video_id:
        return
    history_value = manifest.get("youtube_previous_uploads")
    history = list(history_value) if isinstance(history_value, list) else []
    if not any(
        isinstance(item, dict) and str(item.get("youtube_id") or "") == video_id
        for item in history
    ):
        history.append(
            {
                "youtube_id": video_id,
                "youtube_url": str(
                    manifest.get("youtube_url") or f"https://youtu.be/{video_id}"
                ),
                "upload_status": str(manifest.get("youtube_upload_status") or "missing"),
                "processing_status": str(
                    manifest.get("youtube_processing_status") or "missing"
                ),
            }
        )
    manifest["youtube_previous_uploads"] = history
    manifest["youtube_id"] = ""
    manifest["youtube_url"] = ""
    manifest["youtube_upload_status"] = "not_uploaded"
    manifest["youtube_processing_status"] = "not_started"
    manifest["youtube_thumbnail_status"] = "pending"
    manifest.pop("youtube_processing_error", None)


def upload_job(
    job_dir: Path,
    settings: Settings,
    *,
    retry_thumbnail: bool = False,
    reupload_missing: bool = False,
    processing_timeout_seconds: int = PROCESSING_TIMEOUT_SECONDS,
) -> str:
    job_dir = job_dir.expanduser().resolve()
    manifest_path = job_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"No se pudo leer {manifest_path}") from error
    if not isinstance(manifest, dict):
        raise ConfigurationError(f"Manifest invalido: {manifest_path}")

    thumbnail = job_dir / "thumbnails" / "selected-thumbnail.jpg"
    existing_id = str(manifest.get("youtube_id") or "").strip()
    if existing_id:
        state = fetch_video_state(existing_id, settings)
        manifest["youtube_upload_status"] = state.upload_status or "missing"
        manifest["youtube_processing_status"] = state.processing_status or "missing"
        if state.privacy_status:
            manifest["youtube_privacy_status"] = state.privacy_status
        write_json(manifest_path, manifest)
        if not state.exists:
            if not reupload_missing:
                raise ApiError(
                    f"El trabajo registra {existing_id}, pero ese video ya no existe en YouTube"
                )
            LOGGER.warning(
                "El video %s desaparecio; se archivara el ID y se creara una nueva carga",
                existing_id,
            )
            _archive_missing_upload(manifest)
            write_json(manifest_path, manifest)
            existing_id = ""
        else:
            LOGGER.info("El trabajo ya esta en YouTube: https://youtu.be/%s", existing_id)
            if not state.ready:
                state = _wait_for_processing_timeout(
                    existing_id,
                    settings,
                    processing_timeout_seconds,
                )
                manifest["youtube_upload_status"] = state.upload_status or "uploaded"
                manifest["youtube_processing_status"] = (
                    state.processing_status or "processing"
                )
                if state.privacy_status:
                    manifest["youtube_privacy_status"] = state.privacy_status
                write_json(manifest_path, manifest)
            if retry_thumbnail:
                if not thumbnail.is_file():
                    raise ConfigurationError(f"No existe la miniatura: {thumbnail}")
                applied = apply_thumbnail(existing_id, thumbnail, settings)
                manifest["youtube_thumbnail_status"] = "applied" if applied else "failed"
                write_json(manifest_path, manifest)
            return existing_id

    if not settings.youtube_client_secrets_file.is_file():
        raise ConfigurationError(
            f"No existe el archivo OAuth: {settings.youtube_client_secrets_file}"
        )
    video_candidates = (
        job_dir / "video" / "final-synced.mp4",
        job_dir / "video" / "final.mp4",
    )
    video = next((path for path in video_candidates if path.is_file()), None)
    if not video:
        raise ConfigurationError("El trabajo no contiene final-synced.mp4 ni final.mp4")
    metadata = load_metadata(job_dir / "metadata.json")

    LOGGER.info(
        "Subiendo %s con privacidad %s", video.name, settings.youtube_privacy_status
    )
    result = upload_with_status(
        video,
        thumbnail if thumbnail.is_file() else None,
        metadata,
        settings,
    )
    manifest.update(
        {
            "youtube_id": result.video_id,
            "youtube_url": result.url,
            "youtube_privacy_status": settings.youtube_privacy_status,
            "youtube_thumbnail_status": result.thumbnail_status,
            "youtube_uploaded_video": str(video),
            "youtube_upload_status": "uploaded",
            "youtube_processing_status": "processing",
        }
    )
    write_json(manifest_path, manifest)
    try:
        state = _wait_for_processing_timeout(
            result.video_id,
            settings,
            processing_timeout_seconds,
        )
    except ApiError as error:
        manifest["youtube_processing_status"] = "failed_or_missing"
        manifest["youtube_processing_error"] = str(error)
        write_json(manifest_path, manifest)
        raise
    manifest["youtube_upload_status"] = state.upload_status or "uploaded"
    manifest["youtube_processing_status"] = state.processing_status or "processing"
    if state.privacy_status:
        manifest["youtube_privacy_status"] = state.privacy_status
    manifest.pop("youtube_processing_error", None)
    write_json(manifest_path, manifest)
    return result.video_id
