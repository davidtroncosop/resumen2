from __future__ import annotations

import logging
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .automation import AutomationOptions, AutomationResult, run_automatic_pipeline
from .config import Settings
from .errors import ApiError, ConfigurationError
from .youtube import SCOPES as YOUTUBE_SCOPES

LOGGER = logging.getLogger(__name__)

SHEETS_SCOPE = "https://www.googleapis.com/auth/spreadsheets"
SHEET_HEADERS = (
    "url",
    "status",
    "started_at",
    "finished_at",
    "job_dir",
    "youtube_url",
    "error",
    "attempts",
)
ELIGIBLE_STATUSES = {"", "pending", "pendiente", "retry", "reintentar"}
SHEET_COLUMN_COUNT = len(SHEET_HEADERS)


@dataclass(frozen=True, slots=True)
class SheetRow:
    row_number: int
    url: str
    status: str
    attempts: int


@dataclass(frozen=True, slots=True)
class SheetBatchReport:
    selected: int
    completed: int
    failed: int
    skipped: int


@dataclass(frozen=True, slots=True)
class ChannelVideo:
    url: str
    title: str
    view_count: int


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _value(row: list[object], index: int) -> str:
    if index >= len(row) or row[index] is None:
        return ""
    return str(row[index]).strip()


def _attempts(row: list[object]) -> int:
    value = _value(row, 7)
    try:
        return max(0, int(value)) if value else 0
    except ValueError:
        return 0


def spreadsheet_id(value: str) -> str:
    """Accept either a spreadsheet ID or a full Google Sheets URL."""
    candidate = value.strip()
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9_-]+)", candidate)
    return match.group(1) if match else candidate


def list_channel_videos(channel_url: str, *, limit: int | None = None) -> list[ChannelVideo]:
    """Fetch channel videos and sort them by current YouTube view count."""
    try:
        import yt_dlp
    except ImportError as error:
        raise ApiError(
            "Falta yt-dlp. Instala el proyecto con: python -m pip install -e ."
        ) from error

    options = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "no_warnings": False,
        "skip_download": True,
    }
    deno_path = shutil.which("deno")
    node_path = shutil.which("node")
    if deno_path:
        options["js_runtimes"] = {"deno": {"path": deno_path}}
    elif node_path:
        options["js_runtimes"] = {"node": {"path": node_path}}
    videos: list[ChannelVideo] = []
    with yt_dlp.YoutubeDL(options) as downloader:
        playlist = downloader.extract_info(channel_url, download=False)
        entries = playlist.get("entries") if isinstance(playlist, dict) else None
        if not entries:
            raise ApiError(
                "yt-dlp no encontro videos en el canal. Revisa la URL y el soporte "
                "JavaScript de yt-dlp."
            )
        entries = [entry for entry in entries if isinstance(entry, dict)]
        LOGGER.info("Entradas encontradas en el canal: %d", len(entries))
        for index, entry in enumerate(entries, start=1):
            video_id = str(entry.get("id") or "").strip()
            if not video_id:
                continue
            url = f"https://www.youtube.com/watch?v={video_id}"
            try:
                details = downloader.extract_info(url, download=False)
            except Exception as error:
                LOGGER.warning("No se pudo leer el video %s: %s", video_id, error)
                continue
            view_count = int(details.get("view_count") or 0)
            title = str(details.get("title") or entry.get("title") or video_id)
            videos.append(ChannelVideo(url=url, title=title, view_count=view_count))
            LOGGER.info("Video %d/%d: %s vistas", index, len(entries), view_count)
    if not videos:
        raise ApiError(
            f"yt-dlp encontro {len(entries)} entradas, pero no pudo leer sus metadatos. "
            "Revisa el log del workflow."
        )
    videos = sorted(videos, key=lambda video: video.view_count, reverse=True)
    if limit is not None and limit > 0:
        return videos[:limit]
    return videos


def _sheets_service(settings: Settings):
    try:
        from googleapiclient.discovery import build
    except ImportError as error:
        raise ApiError(
            "Faltan las librerias de Google Sheets. Instala el proyecto con: "
            "python -m pip install -e ."
        ) from error

    service_account_file = os.environ.get(
        "GOOGLE_SHEETS_SERVICE_ACCOUNT_FILE", ""
    ).strip()
    if service_account_file:
        from google.oauth2 import service_account

        credentials_path = Path(service_account_file).expanduser()
        if not credentials_path.is_absolute():
            credentials_path = settings.root / credentials_path
        if not credentials_path.is_file():
            raise ConfigurationError(
                f"No existe la cuenta de servicio de Google Sheets: {credentials_path}"
            )
        credentials = service_account.Credentials.from_service_account_file(
            str(credentials_path), scopes=[SHEETS_SCOPE]
        )
        return build("sheets", "v4", credentials=credentials, cache_discovery=False)

    # Colab can grant Sheets access through its authenticated user without creating
    # another token file. YouTube OAuth remains managed by youtube.py.
    try:
        from google.colab import auth
        import google.auth
    except ImportError:
        auth = None
    else:
        try:
            auth.authenticate_user()
            credentials, _ = google.auth.default(scopes=[SHEETS_SCOPE])
            return build("sheets", "v4", credentials=credentials, cache_discovery=False)
        except Exception as error:
            raise ApiError(f"No se pudo autenticar Google Sheets en Colab: {error}") from error

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as error:
        raise ApiError(
            "Faltan las librerias OAuth de Google. Instala el proyecto con: "
            "python -m pip install -e ."
        ) from error

    required_scopes = list(dict.fromkeys([*YOUTUBE_SCOPES, SHEETS_SCOPE]))
    token_file = settings.youtube_token_file
    credentials = None
    if token_file.exists():
        credentials = Credentials.from_authorized_user_file(str(token_file), required_scopes)
    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
    if not credentials or not credentials.valid or not credentials.has_scopes(required_scopes):
        if not settings.youtube_client_secrets_file.is_file():
            raise ConfigurationError(
                "Google Sheets necesita client_secrets.json para autorizar la hoja"
            )
        flow = InstalledAppFlow.from_client_secrets_file(
            str(settings.youtube_client_secrets_file), required_scopes
        )
        credentials = flow.run_local_server(port=0, prompt="consent")
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(credentials.to_json(), encoding="utf-8")
    return build("sheets", "v4", credentials=credentials, cache_discovery=False)


class GoogleSheetQueue:
    def __init__(self, service, spreadsheet_id_value: str, worksheet: str) -> None:
        parsed_id = spreadsheet_id(spreadsheet_id_value)
        if not parsed_id:
            raise ConfigurationError("Falta GOOGLE_SHEETS_SPREADSHEET_ID")
        if not worksheet.strip():
            raise ConfigurationError("GOOGLE_SHEETS_WORKSHEET no puede estar vacio")
        self.service = service
        self.spreadsheet_id = parsed_id
        self.worksheet = worksheet.strip()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        spreadsheet_id_value: str | None = None,
        worksheet: str | None = None,
    ) -> GoogleSheetQueue:
        spreadsheet_value = spreadsheet_id_value or settings.google_sheets_spreadsheet_id
        worksheet_value = worksheet or settings.google_sheets_worksheet
        return cls(_sheets_service(settings), spreadsheet_value, worksheet_value)

    def _range(self, row_number: int | None = None) -> str:
        sheet = self.worksheet.replace("'", "''")
        if row_number is None:
            return f"'{sheet}'!A1:H"
        return f"'{sheet}'!A{row_number}:H{row_number}"

    def _read(self) -> list[list[object]]:
        response = (
            self.service.spreadsheets()
            .values()
            .get(spreadsheetId=self.spreadsheet_id, range=self._range())
            .execute()
        )
        values = response.get("values", [])
        return values if isinstance(values, list) else []

    def _write_row(self, row_number: int, row: list[object]) -> None:
        self.service.spreadsheets().values().update(
            spreadsheetId=self.spreadsheet_id,
            range=self._range(row_number),
            valueInputOption="RAW",
            body={"values": [row[:SHEET_COLUMN_COUNT]]},
        ).execute()

    def _ensure_headers(self, values: list[list[object]] | None = None) -> list[list[object]]:
        values = self._read() if values is None else values
        if not values:
            self._write_row(1, list(SHEET_HEADERS))
            return [list(SHEET_HEADERS)]

        first = [_value(values[0], index).lower() for index in range(SHEET_COLUMN_COUNT)]
        if not first or first[0] != "url":
            raise ConfigurationError(
                "La fila 1 de Google Sheets debe comenzar con la cabecera 'url'."
            )
        if first[:SHEET_COLUMN_COUNT] != list(SHEET_HEADERS):
            normalized = list(values[0][:SHEET_COLUMN_COUNT])
            normalized.extend(SHEET_HEADERS[len(normalized) :])
            self._write_row(1, normalized)
            values[0] = normalized
        return values

    def pending_rows(self, limit: int | None = 1) -> list[SheetRow]:
        values = self._ensure_headers()
        result: list[SheetRow] = []
        for row_number, raw in enumerate(values[1:], start=2):
            url = _value(raw, 0)
            status = _value(raw, 1).lower()
            if not url or status not in ELIGIBLE_STATUSES:
                continue
            result.append(
                SheetRow(
                    row_number=row_number,
                    url=url,
                    status=status,
                    attempts=_attempts(raw),
                )
            )
            if limit is not None and len(result) >= limit:
                break
        return result

    def claim(self, row: SheetRow) -> bool:
        """Claim a row after a fresh read so a second runner is less likely to duplicate it."""
        values = self._ensure_headers()
        index = row.row_number - 1
        if index >= len(values):
            return False
        current = list(values[index])
        if _value(current, 0) != row.url or _value(current, 1).lower() not in ELIGIBLE_STATUSES:
            return False
        current.extend([""] * (SHEET_COLUMN_COUNT - len(current)))
        current[1] = "processing"
        current[2] = _now()
        current[3] = ""
        current[4] = ""
        current[5] = ""
        current[6] = ""
        current[7] = str(row.attempts + 1)
        self._write_row(row.row_number, current)
        return True

    def mark_done(self, row_number: int, result: AutomationResult) -> None:
        values = self._ensure_headers()
        index = row_number - 1
        current = list(values[index]) if index < len(values) else []
        current.extend([""] * (SHEET_COLUMN_COUNT - len(current)))
        current[1] = "done"
        current[3] = _now()
        current[4] = str(result.job_dir)
        current[5] = result.youtube_url
        current[6] = ""
        self._write_row(row_number, current)

    def mark_error(self, row_number: int, error: Exception) -> None:
        values = self._ensure_headers()
        index = row_number - 1
        current = list(values[index]) if index < len(values) else []
        current.extend([""] * (SHEET_COLUMN_COUNT - len(current)))
        current[1] = "error"
        current[3] = _now()
        current[6] = str(error)[:50000]
        self._write_row(row_number, current)

    def append_urls(self, urls: list[str]) -> int:
        """Append new URLs as pending rows without duplicating existing URLs."""
        values = self._ensure_headers()
        existing = {_value(row, 0) for row in values[1:] if _value(row, 0)}
        new_urls = []
        for url in urls:
            normalized = url.strip()
            if normalized and normalized not in existing:
                new_urls.append(normalized)
                existing.add(normalized)
        if not new_urls:
            return 0
        sheet = self.worksheet.replace("'", "''")
        self.service.spreadsheets().values().append(
            spreadsheetId=self.spreadsheet_id,
            range=f"'{sheet}'!A:H",
            valueInputOption="RAW",
            insertDataOption="INSERT_ROWS",
            body={
                "values": [
                    [url, "pending", "", "", "", "", "", "0"] for url in new_urls
                ]
            },
        ).execute()
        return len(new_urls)


def run_sheet_batch(
    settings: Settings,
    *,
    spreadsheet_id_value: str | None = None,
    worksheet: str | None = None,
    limit: int | None = 1,
    visibility: str = "private",
    thumbnails: bool = True,
    speech_mode: str = "translate",
    source_language: str | None = None,
    target_seconds: float = 60.0,
    workers: int = 3,
    processing_timeout_seconds: int = 1800,
    link_timeout_seconds: int = 120,
    continue_on_error: bool = False,
    dry_run: bool = False,
) -> SheetBatchReport:
    if limit is not None and limit < 0:
        raise ConfigurationError(
            "--limit debe ser mayor que cero o igual a cero para procesar todo"
        )
    if limit == 0:
        limit = None
    queue = GoogleSheetQueue.from_settings(
        settings,
        spreadsheet_id_value=spreadsheet_id_value,
        worksheet=worksheet,
    )
    rows = queue.pending_rows(limit)
    if dry_run:
        for row in rows:
            print(f"Pendiente fila {row.row_number}: {row.url}")
        return SheetBatchReport(selected=len(rows), completed=0, failed=0, skipped=0)

    completed = 0
    failed = 0
    skipped = 0
    for row in rows:
        if not queue.claim(row):
            skipped += 1
            continue
        LOGGER.info("Procesando fila %d: %s", row.row_number, row.url)
        try:
            result = run_automatic_pipeline(
                AutomationOptions(
                    source=row.url,
                    visibility=visibility,
                    thumbnails=thumbnails,
                    speech_mode=speech_mode,
                    source_language=source_language,
                    target_seconds=target_seconds,
                    workers=workers,
                    processing_timeout_seconds=processing_timeout_seconds,
                    link_timeout_seconds=link_timeout_seconds,
                ),
                settings,
            )
        except Exception as error:
            failed += 1
            LOGGER.exception("Fallo la fila %d", row.row_number)
            try:
                queue.mark_error(row.row_number, error)
            except Exception:
                LOGGER.exception("No se pudo marcar como error la fila %d", row.row_number)
            if not continue_on_error:
                break
        else:
            queue.mark_done(row.row_number, result)
            completed += 1
            LOGGER.info("Fila %d completada: %s", row.row_number, result.youtube_url)
    return SheetBatchReport(
        selected=len(rows),
        completed=completed,
        failed=failed,
        skipped=skipped,
    )
