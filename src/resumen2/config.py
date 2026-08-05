from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from .errors import ConfigurationError


def _bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "si", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"Valor booleano invalido: {value!r}")


def _int(value: Any, default: int) -> int:
    try:
        return int(value) if value not in {None, ""} else default
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Se esperaba un entero y se recibio {value!r}") from error


def _float(value: Any, default: float) -> float:
    try:
        return float(value) if value not in {None, ""} else default
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Se esperaba un numero y se recibio {value!r}") from error


def _optional_path(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def _path(root: Path, value: str | None, default: str) -> Path:
    return _optional_path(root, value or default) or root / default


@dataclass(frozen=True, slots=True)
class Settings:
    root: Path

    groq_api_key: str = field(default="", repr=False)
    openai_api_key: str = field(default="", repr=False)
    fish_audio_api_key: str = field(default="", repr=False)
    fish_audio_voice_id: str = field(default="", repr=False)
    minimax_api_key: str = field(default="", repr=False)

    groq_whisper_model: str = "whisper-large-v3"
    groq_title_model: str = "llama-3.3-70b-versatile"
    groq_audio_chunk_seconds: int = 1800
    groq_max_upload_mb: int = 25

    fish_audio_api_url: str = "https://api.fish.audio/v1/tts"
    # Free Fish Audio API model while the provider's free window is active.
    fish_audio_model: str = "s2.1-pro-free"
    fish_audio_timeout_seconds: int = 900
    fish_audio_chunk_chars: int = 8000
    fish_audio_retries: int = 3

    minimax_api_base: str = "https://api.minimax.io"
    minimax_text_model: str = "MiniMax-M2.7"
    minimax_video_model: str = "MiniMax-Hailuo-2.3-Fast"
    minimax_timeout_seconds: int = 30
    minimax_video_enabled: bool = False
    minimax_max_video_clips_per_job: int = 0

    openai_image_model: str = "gpt-image-2"
    openai_image_size: str = "1536x1024"
    openai_image_quality: str = "medium"
    openai_thumbnail_review_model: str = "gpt-4o-mini"
    thumbnail_variants: int = 3
    thumbnail_copyright_safe: bool = True
    anime_name: str = ""
    thumbnail_mode: str = "frames"
    thumbnail_frame_count: int = 72
    thumbnail_background_model: str = "isnet-anime"
    thumbnail_prompt_file: Path = Path("prompts/thumbnail_prompt.txt")
    thumbnail_integration_prompt_file: Path = Path(
        "prompts/gpt_image2_thumbnail_integration.txt"
    )
    thumbnail_hook: str = "auto"

    youtube_client_secrets_file: Path = Path("client_secrets.json")
    youtube_token_file: Path = Path(".youtube_token.json")
    youtube_privacy_status: str = "private"
    youtube_category_id: str = "1"
    youtube_auto_title: bool = True
    youtube_title: str = ""
    youtube_description: str = ""
    youtube_tags: tuple[str, ...] = ()

    google_sheets_spreadsheet_id: str = ""
    google_sheets_worksheet: str = "Sheet1"

    ffmpeg_path: Path | None = None
    ffprobe_path: Path | None = None
    deno_path: Path | None = None
    output_dir: Path = Path("output")

    dynamic_cuts: bool = True
    silence_threshold_db: float = -35.0
    silence_min_seconds: float = 1.2
    silence_padding_seconds: float = 0.15
    max_silence_removal_percent: float = 35.0
    sync_tolerance_seconds: float = 0.25
    minimum_free_space_gb: float = 10.0
    cleanup_partials: bool = True
    partial_max_age_hours: int = 24
    keep_source_video: bool = True

    @classmethod
    def load(cls, root: Path | None = None, env_file: Path | None = None) -> Settings:
        root = (root or Path.cwd()).resolve()
        env_file = env_file or root / ".env"
        file_values = dotenv_values(env_file) if env_file.exists() else {}
        values = {**file_values, **os.environ}

        def get(name: str, default: str = "") -> str:
            value = values.get(name, default)
            return str(value).strip() if value is not None else default

        tags = tuple(tag.strip() for tag in get("YOUTUBE_TAGS").split(",") if tag.strip())
        ffmpeg = _optional_path(root, get("FFMPEG_PATH"))
        ffprobe = _optional_path(root, get("FFPROBE_PATH"))
        deno = _optional_path(root, get("DENO_PATH"))

        return cls(
            root=root,
            groq_api_key=get("GROQ_API_KEY"),
            openai_api_key=get("OPENAI_API_KEY"),
            fish_audio_api_key=get("FISH_AUDIO_API_KEY"),
            fish_audio_voice_id=get("FISH_AUDIO_VOICE_ID"),
            minimax_api_key=get("MINIMAX_API_KEY"),
            groq_whisper_model=get("GROQ_WHISPER_MODEL", "whisper-large-v3"),
            groq_title_model=get("GROQ_TITLE_MODEL", "llama-3.3-70b-versatile"),
            groq_audio_chunk_seconds=_int(get("GROQ_AUDIO_CHUNK_SECONDS"), 1800),
            groq_max_upload_mb=_int(get("GROQ_MAX_UPLOAD_MB"), 25),
            fish_audio_api_url=get("FISH_AUDIO_API_URL", "https://api.fish.audio/v1/tts"),
            fish_audio_model=get("FISH_AUDIO_MODEL", "s2.1-pro-free"),
            fish_audio_timeout_seconds=_int(get("FISH_AUDIO_TIMEOUT_SECONDS"), 900),
            fish_audio_chunk_chars=_int(get("FISH_AUDIO_CHUNK_CHARS"), 8000),
            fish_audio_retries=_int(get("FISH_AUDIO_RETRIES"), 3),
            minimax_api_base=get("MINIMAX_API_BASE", "https://api.minimax.io").rstrip("/"),
            minimax_text_model=get("MINIMAX_TEXT_MODEL", "MiniMax-M2.7"),
            minimax_video_model=get("MINIMAX_VIDEO_MODEL", "MiniMax-Hailuo-2.3-Fast"),
            minimax_timeout_seconds=max(1, _int(get("MINIMAX_TIMEOUT_SECONDS"), 30)),
            minimax_video_enabled=_bool(get("MINIMAX_VIDEO_ENABLED"), False),
            minimax_max_video_clips_per_job=_int(get("MINIMAX_MAX_VIDEO_CLIPS_PER_JOB"), 0),
            openai_image_model=get("OPENAI_IMAGE_MODEL", "gpt-image-2"),
            openai_image_size=get("OPENAI_IMAGE_SIZE", "1536x1024"),
            openai_image_quality=get("OPENAI_IMAGE_QUALITY", "medium"),
            openai_thumbnail_review_model=get("OPENAI_THUMBNAIL_REVIEW_MODEL", "gpt-4o-mini"),
            thumbnail_variants=max(1, _int(get("THUMBNAIL_VARIANTS"), 3)),
            thumbnail_copyright_safe=_bool(get("THUMBNAIL_COPYRIGHT_SAFE"), True),
            anime_name=get("ANIME_NAME"),
            thumbnail_mode=get("THUMBNAIL_MODE", "frames").lower(),
            thumbnail_frame_count=max(6, _int(get("THUMBNAIL_FRAME_COUNT"), 72)),
            thumbnail_background_model=get("THUMBNAIL_BACKGROUND_MODEL", "isnet-anime"),
            thumbnail_prompt_file=_path(
                root, get("THUMBNAIL_PROMPT_FILE"), "prompts/thumbnail_prompt.txt"
            ),
            thumbnail_integration_prompt_file=_path(
                root,
                get("THUMBNAIL_INTEGRATION_PROMPT_FILE"),
                "prompts/gpt_image2_thumbnail_integration.txt",
            ),
            thumbnail_hook=get("THUMBNAIL_HOOK", "auto"),
            youtube_client_secrets_file=_path(
                root, get("YOUTUBE_CLIENT_SECRETS_FILE"), "client_secrets.json"
            ),
            youtube_token_file=_path(root, get("YOUTUBE_TOKEN_FILE"), ".youtube_token.json"),
            youtube_privacy_status=get("YOUTUBE_PRIVACY_STATUS", "private"),
            youtube_category_id=get("YOUTUBE_CATEGORY_ID", "1"),
            youtube_auto_title=_bool(get("YOUTUBE_AUTO_TITLE"), True),
            youtube_title=get("YOUTUBE_TITLE"),
            youtube_description=get("YOUTUBE_DESCRIPTION"),
            youtube_tags=tags,
            google_sheets_spreadsheet_id=get("GOOGLE_SHEETS_SPREADSHEET_ID"),
            google_sheets_worksheet=get("GOOGLE_SHEETS_WORKSHEET", "Sheet1"),
            ffmpeg_path=ffmpeg,
            ffprobe_path=ffprobe,
            deno_path=deno,
            output_dir=_path(root, get("OUTPUT_DIR"), "output"),
            dynamic_cuts=_bool(get("DYNAMIC_CUTS"), True),
            silence_threshold_db=_float(get("SILENCE_THRESHOLD_DB"), -35.0),
            silence_min_seconds=_float(get("SILENCE_MIN_SECONDS"), 1.2),
            silence_padding_seconds=_float(get("SILENCE_PADDING_SECONDS"), 0.15),
            max_silence_removal_percent=_float(get("MAX_SILENCE_REMOVAL_PERCENT"), 35.0),
            sync_tolerance_seconds=_float(get("SYNC_TOLERANCE_SECONDS"), 0.25),
            minimum_free_space_gb=_float(get("MINIMUM_FREE_SPACE_GB"), 10.0),
            cleanup_partials=_bool(get("CLEANUP_PARTIALS"), True),
            partial_max_age_hours=_int(get("PARTIAL_MAX_AGE_HOURS"), 24),
            keep_source_video=_bool(get("KEEP_SOURCE_VIDEO"), True),
        )

    def executable(self, name: str) -> str | None:
        configured = {
            "ffmpeg": self.ffmpeg_path,
            "ffprobe": self.ffprobe_path,
            "deno": self.deno_path,
        }.get(name)
        if configured and configured.exists():
            return str(configured)
        discovered = shutil.which(name)
        if discovered:
            return discovered
        if name in {"ffmpeg", "ffprobe"}:
            try:
                from static_ffmpeg.run import get_platform_dir

                bundled = Path(get_platform_dir()) / name
                if bundled.is_file():
                    return str(bundled)
            except (ImportError, OSError, RuntimeError):
                pass
        return None

    def validate(self, *, thumbnails: bool = True, upload: bool = False) -> None:
        missing: list[str] = []
        if not self.groq_api_key:
            missing.append("GROQ_API_KEY")
        if not self.fish_audio_api_key:
            missing.append("FISH_AUDIO_API_KEY")
        if not self.fish_audio_voice_id:
            missing.append("FISH_AUDIO_VOICE_ID")
        if thumbnails and not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        if upload and not self.youtube_client_secrets_file.exists():
            missing.append(str(self.youtube_client_secrets_file))
        if missing:
            raise ConfigurationError("Falta configuracion obligatoria: " + ", ".join(missing))

        if self.minimax_max_video_clips_per_job < 0:
            raise ConfigurationError("MINIMAX_MAX_VIDEO_CLIPS_PER_JOB no puede ser negativo")
        if self.minimax_video_enabled:
            if not self.minimax_api_key:
                raise ConfigurationError("MINIMAX_VIDEO_ENABLED requiere MINIMAX_API_KEY")
            if self.minimax_max_video_clips_per_job < 1:
                raise ConfigurationError(
                    "MINIMAX_VIDEO_ENABLED requiere un limite positivo en "
                    "MINIMAX_MAX_VIDEO_CLIPS_PER_JOB"
                )

        if self.thumbnail_mode not in {"frames", "generated", "hybrid"}:
            raise ConfigurationError(
                "THUMBNAIL_MODE debe ser 'frames', 'generated' o 'hybrid'"
            )
        if self.thumbnail_mode == "hybrid" and self.openai_image_model != "gpt-image-2":
            raise ConfigurationError(
                "THUMBNAIL_MODE=hybrid requiere OPENAI_IMAGE_MODEL=gpt-image-2"
            )
        if self.youtube_privacy_status not in {"private", "unlisted", "public"}:
            raise ConfigurationError("YOUTUBE_PRIVACY_STATUS debe ser private, unlisted o public")
