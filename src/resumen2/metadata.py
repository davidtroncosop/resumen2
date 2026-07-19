from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Settings
from .errors import ConfigurationError
from .utils import excerpt

LOGGER = logging.getLogger(__name__)

BANNED_GENERIC_HOOKS = {"OVERPOWERED", "GOD LEVEL", "REBORN"}
DEFAULT_CURIOSITY_HOOK = "NO ONE SAW IT COMING"


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    title: str
    description: str
    tags: tuple[str, ...]
    hook: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def load_metadata(path: Path) -> VideoMetadata:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"Metadata invalida: {path}") from error
    if not isinstance(payload, dict) or not payload.get("title"):
        raise ConfigurationError(f"Metadata incompleta: {path}")
    raw_tags = payload.get("tags")
    tags = tuple(str(tag) for tag in raw_tags) if isinstance(raw_tags, list) else ()
    return VideoMetadata(
        title=str(payload["title"]),
        description=str(payload.get("description") or ""),
        tags=tags,
        hook=str(payload.get("hook") or ""),
    )


def _clean_title(value: str, fallback: str) -> str:
    title = re.sub(r"\s+", " ", value).strip(" \"'")
    return (title or fallback)[:100].rstrip()


def _hook(value: str, configured: str) -> str:
    if configured.lower() == "none":
        return ""
    if configured.lower() != "auto":
        return configured.strip()[:38]
    candidate = re.sub(r"[^A-Z0-9?!' -]+", "", value.strip().upper())
    candidate = re.sub(r"\s+", " ", candidate).strip()
    if (
        not candidate
        or candidate in BANNED_GENERIC_HOOKS
        or not 2 <= len(candidate.split()) <= 6
        or len(candidate) > 38
    ):
        return DEFAULT_CURIOSITY_HOOK
    return candidate


def _parse_json(text: str) -> dict[str, object]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def build_metadata(transcript: str, source_title: str, settings: Settings) -> VideoMetadata:
    fallback_title = _clean_title(settings.youtube_title, source_title)
    generated: dict[str, object] = {}

    if settings.youtube_auto_title or not settings.youtube_description or not settings.youtube_tags:
        try:
            from groq import Groq

            client = Groq(api_key=settings.groq_api_key)
            response = client.chat.completions.create(
                model=settings.groq_title_model,
                temperature=0.3,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You create accurate English YouTube metadata for anime recap videos. "
                            "Do not invent names or plot facts. Return only JSON with keys title, "
                            "description, tags, hook. title must be a faithful English translation "
                            "of the source title: preserve its meaning, hook, emphasis and overall "
                            "structure; translate Anime Resumen as Anime Recap and shorten only "
                            "when needed to stay within 100 characters. tags is an array of 8-15 "
                            "short strings. hook must be a "
                            "2-6 word English curiosity or emotion trigger that is accurate to "
                            "the story, such as HOW DID HE SURVIVE?, THE FORBIDDEN AWAKENING, or "
                            "NO ONE SAW IT COMING. Never use generic power labels such as GOD "
                            "LEVEL, OVERPOWERED, or REBORN."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Source title: {source_title}\n\nTranscript:\n{excerpt(transcript)}"
                        ),
                    },
                ],
            )
            generated = _parse_json(response.choices[0].message.content or "")
        except Exception as error:
            LOGGER.warning(
                "No se pudo generar metadata automatica; se usaran valores base: %s", error
            )

    generated_title = str(generated.get("title") or fallback_title)
    title = (
        _clean_title(generated_title, fallback_title)
        if settings.youtube_auto_title
        else fallback_title
    )
    description = (
        settings.youtube_description
        or str(
            generated.get("description")
            or "An English-narrated recap generated from the source video."
        ).strip()
    )
    raw_tags = generated.get("tags") or ()
    generated_tags = (
        tuple(str(tag).strip() for tag in raw_tags if str(tag).strip())
        if isinstance(raw_tags, list)
        else ()
    )
    tags = settings.youtube_tags or generated_tags or ("anime recap", "anime summary")
    hook = _hook(str(generated.get("hook") or ""), settings.thumbnail_hook)
    return VideoMetadata(title=title, description=description, tags=tags[:15], hook=hook)
