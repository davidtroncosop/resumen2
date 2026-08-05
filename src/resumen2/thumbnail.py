from __future__ import annotations

import base64
import json
import logging
import math
import mimetypes
import os
import re
import shutil
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from PIL import (
    Image,
    ImageChops,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
    ImageOps,
    ImageStat,
)

from .config import Settings
from .errors import ApiError, ConfigurationError
from .metadata import VideoMetadata, load_metadata
from .utils import write_json

LOGGER = logging.getLogger(__name__)
YOUTUBE_MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024
CANVAS_SIZE = (1280, 720)


@dataclass(frozen=True, slots=True)
class FrameSelection:
    hero: int
    secondary: int
    background: int
    hero_box: tuple[int, int, int, int] = (0, 0, 100, 100)
    secondary_box: tuple[int, int, int, int] = (0, 0, 100, 100)
    hero_valid: bool = True
    secondary_valid: bool = True
    rationale: str = ""


@dataclass(frozen=True, slots=True)
class FrameQuality:
    index: int
    mean_luma: float
    contrast: float
    dark_ratio: float
    edge_strength: float
    saturation: float
    vivid_ratio: float
    usable: bool
    score: float
    power_score: float


@dataclass(frozen=True, slots=True)
class ThumbnailReviewResult:
    output_dir: Path
    variants: tuple[Path, ...]
    recommended: Path
    review_sheet: Path


def _prompt(
    settings: Settings,
    metadata: VideoMetadata,
    transcript: str,
    variant: int,
) -> str:
    if settings.thumbnail_prompt_file.exists():
        template = settings.thumbnail_prompt_file.read_text(encoding="utf-8")
    else:
        template = "Create a dramatic 16:9 YouTube thumbnail for: {title}. Hook: {hook}."
    safe_rule = (
        "Use original anime-inspired characters and do not reproduce recognizable copyrighted "
        "characters, franchise logos, watermarks, or signatures."
        if settings.thumbnail_copyright_safe
        else "Do not add logos, watermarks, or signatures."
    )
    values = {
        "title": metadata.title,
        "hook": metadata.hook,
        "anime_name": settings.anime_name or "unspecified source",
        "summary": transcript[:2500],
        "copyright_rule": safe_rule,
        "variant": str(variant),
    }
    try:
        return template.format_map(values).strip()
    except KeyError as error:
        raise ApiError(
            f"Variable desconocida en {settings.thumbnail_prompt_file}: {error}"
        ) from error


def _response_bytes(result: object) -> bytes:
    data = getattr(result, "data", None)
    if not data:
        raise ApiError("OpenAI no devolvio datos de imagen")
    encoded = getattr(data[0], "b64_json", None)
    if not encoded:
        raise ApiError("OpenAI no devolvio la imagen en Base64")
    return base64.b64decode(encoded)


def _youtube_image(raw: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(raw) as image:
        image = ImageOps.fit(
            image.convert("RGB"),
            CANVAS_SIZE,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        for quality in (92, 88, 84, 80, 75, 70):
            image.save(destination, "JPEG", quality=quality, optimize=True, progressive=True)
            if destination.stat().st_size <= YOUTUBE_MAX_THUMBNAIL_BYTES:
                return destination
    raise ApiError("No se pudo comprimir la miniatura bajo el limite de 2 MB de YouTube")


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _json_object(text: str) -> dict[str, object]:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}


def _bounded_index(value: object, frame_count: int, fallback: int) -> int:
    try:
        index = int(value)
    except (TypeError, ValueError):
        return fallback
    return index if 1 <= index <= frame_count else fallback


def _frame_quality(path: Path, index: int) -> FrameQuality:
    with Image.open(path) as image:
        color = image.convert("RGB")
        color.thumbnail((320, 180), Image.Resampling.LANCZOS)
        gray = color.convert("L")
        statistics = ImageStat.Stat(gray)
        mean_luma = float(statistics.mean[0])
        contrast = float(statistics.stddev[0])
        histogram = gray.histogram()
        total = max(1, sum(histogram))
        dark_ratio = sum(histogram[:40]) / total
        width, height = gray.size
        inset = max(2, min(width, height) // 45)
        edges = gray.filter(ImageFilter.FIND_EDGES).crop(
            (inset, inset, max(inset + 1, width - inset), max(inset + 1, height - inset))
        )
        edge_strength = float(ImageStat.Stat(edges).mean[0])
        hsv = color.convert("HSV")
        saturation = float(ImageStat.Stat(hsv.getchannel("S")).mean[0])
        try:
            import numpy as np

            hsv_array = np.asarray(hsv)
            vivid_ratio = float(((hsv_array[:, :, 1] > 120) & (hsv_array[:, :, 2] > 55)).mean())
        except ImportError:
            vivid_ratio = 0.0

    usable = mean_luma >= 40.0 and contrast >= 18.0 and dark_ratio <= 0.76 and edge_strength >= 2.5
    score = contrast + edge_strength * 2.0 + min(mean_luma, 160.0) * 0.3 - dark_ratio * 60.0
    power_score = saturation * 0.45 + vivid_ratio * 80.0 + contrast * 0.35 + edge_strength
    return FrameQuality(
        index=index,
        mean_luma=round(mean_luma, 2),
        contrast=round(contrast, 2),
        dark_ratio=round(dark_ratio, 4),
        edge_strength=round(edge_strength, 2),
        saturation=round(saturation, 2),
        vivid_ratio=round(vivid_ratio, 4),
        usable=usable,
        score=round(score, 2),
        power_score=round(power_score, 2),
    )


def _frame_qualities(frames: list[Path]) -> list[FrameQuality]:
    return [_frame_quality(path, index) for index, path in enumerate(frames, start=1)]


def _make_candidate_sheet(
    frames: list[Path],
    indices: list[int],
    output: Path,
) -> Path:
    tile_width, tile_height = 320, 180
    columns = 4
    rows = max(1, (len(indices) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "black")
    draw = ImageDraw.Draw(sheet)
    label_font = _font(30)
    for position, frame_index in enumerate(indices):
        with Image.open(frames[frame_index - 1]) as image:
            tile = ImageOps.fit(image.convert("RGB"), (tile_width, tile_height))
        x = (position % columns) * tile_width
        y = (position // columns) * tile_height
        sheet.paste(tile, (x, y))
        draw.rounded_rectangle((x + 8, y + 8, x + 68, y + 50), radius=8, fill=(0, 0, 0))
        draw.text(
            (x + 38, y + 29),
            str(frame_index),
            font=label_font,
            fill=(255, 220, 45),
            anchor="mm",
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="JPEG", quality=90, optimize=True)
    return output


def _select_power_background(
    reference_sheet: Path,
    frames: list[Path],
    qualities: list[FrameQuality],
    metadata: VideoMetadata,
    settings: Settings,
    *,
    excluded: set[int],
    fallback: int,
) -> int:
    candidates = [
        quality.index
        for quality in sorted(qualities, key=lambda item: item.power_score, reverse=True)
        if quality.usable and quality.index not in excluded
    ][:12]
    if not candidates:
        return fallback
    candidate_sheet = _make_candidate_sheet(
        frames,
        candidates,
        reference_sheet.parent / "background-candidates.jpg",
    )
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.responses.create(
            model=settings.openai_thumbnail_review_model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Choose one vivid background for a high-performing anime recap "
                                f"thumbnail titled {metadata.title!r}. The yellow labels are the "
                                f"allowed original frame numbers: {candidates}. Prefer a monster, "
                                "portal, magic circle, system interface, supernatural energy, or "
                                "clear action spectacle with room for a hero cutout. Reject "
                                "close-up faces or body fragments, food, offices, stairs, plain "
                                "walls, gore, "
                                "subtitles, and ordinary conversations. Return only JSON with an "
                                "integer key background and a short string rationale."
                            ),
                        },
                        {"type": "input_image", "image_url": _data_url(candidate_sheet)},
                    ],
                }
            ],
        )
        parsed = _json_object(response.output_text or "")
        return _allowed_index(parsed.get("background"), candidates, fallback)
    except Exception as error:
        LOGGER.warning("No se pudo refinar el fondo de poder: %s", error)
        return fallback


def _select_clean_subject(
    reference_sheet: Path,
    frames: list[Path],
    candidates: list[int],
    metadata: VideoMetadata,
    settings: Settings,
    *,
    role: str,
    output_name: str,
    fallback: int,
    fallback_box: tuple[int, int, int, int],
) -> tuple[int, tuple[int, int, int, int]]:
    if not candidates:
        return fallback, _expanded_subject_box(list(fallback_box))
    candidate_sheet = _make_candidate_sheet(
        frames,
        candidates,
        reference_sheet.parent / output_name,
    )
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.responses.create(
            model=settings.openai_thumbnail_review_model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                f"Choose the cleanest {role} image for a high-performing anime "
                                f"recap thumbnail titled {metadata.title!r}. The yellow "
                                f"labels are the only allowed frame numbers: {candidates}. "
                                "Prefer a large, sharp, unobstructed face plus torso, a strong "
                                "expression, and a silhouette that can be cleanly removed from "
                                "its background. Reject UI panels crossing the body, body "
                                "fragments, backs of heads, food, gore, subtitles, blur, or a "
                                "tiny distant character. Return only JSON with integer key frame, "
                                "box as [left, top, right, bottom] percentages around the "
                                "whole visible head and torso with generous margin, and a short "
                                "string rationale."
                            ),
                        },
                        {"type": "input_image", "image_url": _data_url(candidate_sheet)},
                    ],
                }
            ],
        )
        parsed = _json_object(response.output_text or "")
        selected = _allowed_index(parsed.get("frame"), candidates, fallback)
        box = _expanded_subject_box(parsed.get("box"))
        return selected, box
    except Exception as error:
        LOGGER.warning("No se pudo refinar %s: %s", role, error)
        return fallback, _expanded_subject_box(list(fallback_box))


def _allowed_index(value: object, allowed: list[int], fallback: int) -> int:
    candidate = _bounded_index(value, max(allowed, default=fallback), fallback)
    return candidate if candidate in allowed else fallback


def _allowed_indices(
    value: object,
    allowed: list[int],
    fallback: int,
    *,
    limit: int = 8,
) -> list[int]:
    result: list[int] = []
    if isinstance(value, list):
        for item in value:
            candidate = _bounded_index(item, max(allowed, default=fallback), fallback)
            if candidate in allowed and candidate not in result:
                result.append(candidate)
            if len(result) >= limit:
                break
    if fallback in allowed and fallback not in result:
        result.insert(0, fallback)
    return result[:limit]


def _bounded_box(value: object) -> tuple[int, int, int, int]:
    if not isinstance(value, list) or len(value) != 4:
        return (0, 0, 100, 100)
    try:
        left, top, right, bottom = (max(0, min(100, int(item))) for item in value)
    except (TypeError, ValueError):
        return (0, 0, 100, 100)
    if right - left < 15 or bottom - top < 20:
        return (0, 0, 100, 100)
    return (left, top, right, bottom)


def _expanded_subject_box(
    value: object,
    *,
    minimum_width: int = 45,
    minimum_height: int = 65,
) -> tuple[int, int, int, int]:
    box = _bounded_box(value)
    if box == (0, 0, 100, 100):
        return box
    left, top, right, bottom = box
    left = max(0, left - 5)
    top = max(0, top - 5)
    right = min(100, right + 5)
    bottom = min(100, bottom + 5)

    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    width = max(right - left, minimum_width)
    height = max(bottom - top, minimum_height)
    left = max(0, min(100 - width, round(center_x - width / 2)))
    top = max(0, min(100 - height, round(center_y - height / 2)))
    return (round(left), round(top), round(left + width), round(top + height))


def _json_bool(value: object, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    return default


def _refine_subject_boxes(
    selection: FrameSelection,
    frames: list[Path],
    metadata: VideoMetadata,
    settings: Settings,
) -> FrameSelection:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    hero_frame = frames[selection.hero - 1]
    secondary_frame = frames[selection.secondary - 1]
    response = client.responses.create(
        model=settings.openai_thumbnail_review_model,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            f"Refine two subject crops for the anime recap {metadata.title!r}. "
                            "Image 1 contains the selected male protagonist. Image 2 contains "
                            "the selected female companion. In each image, isolate that named "
                            "character rather than another foreground person, a UI panel, shadow, "
                            "weapon, subtitles, or scenery. Return only JSON with "
                            "hero_valid, hero_box, secondary_valid, secondary_box. Each box is "
                            "[left, top, right, bottom] in percentages and must include the whole "
                            "visible head, hair, shoulders, and torso with a small margin while "
                            "excluding every unrelated person, UI element, subtitle, and scenery."
                        ),
                    },
                    {"type": "input_image", "image_url": _data_url(hero_frame)},
                    {"type": "input_image", "image_url": _data_url(secondary_frame)},
                ],
            }
        ],
    )
    parsed = _json_object(response.output_text or "")
    hero_valid = _json_bool(parsed.get("hero_valid"), True)
    secondary_valid = _json_bool(parsed.get("secondary_valid"), True)
    return FrameSelection(
        hero=selection.hero,
        secondary=selection.secondary,
        background=selection.background,
        hero_box=(
            _expanded_subject_box(parsed.get("hero_box")) if hero_valid else selection.hero_box
        ),
        secondary_box=(
            _expanded_subject_box(parsed.get("secondary_box"))
            if secondary_valid
            else selection.secondary_box
        ),
        hero_valid=hero_valid,
        secondary_valid=secondary_valid,
        rationale=selection.rationale,
    )


def _select_strategic_frames(
    reference_sheet: Path,
    metadata: VideoMetadata,
    settings: Settings,
    *,
    hero_override: int | None = None,
    secondary_override: int | None = None,
    background_override: int | None = None,
    hero_box_override: tuple[int, int, int, int] | None = None,
    secondary_box_override: tuple[int, int, int, int] | None = None,
) -> tuple[FrameSelection, list[Path]]:
    frames = sorted((reference_sheet.parent / "reference_frames").glob("frame-*.jpg"))
    if len(frames) < 3:
        raise ApiError("Se necesitan al menos tres fotogramas para componer la miniatura")
    for role, value in (
        ("chico", hero_override),
        ("chica", secondary_override),
        ("fondo", background_override),
    ):
        if value is not None and not 1 <= value <= len(frames):
            raise ConfigurationError(
                f"El fotograma de {role} debe estar entre 1 y {len(frames)}: {value}"
            )

    qualities = _frame_qualities(frames)
    approved = [quality.index for quality in qualities if quality.usable]
    if len(approved) < 3:
        approved = [
            quality.index
            for quality in sorted(qualities, key=lambda item: item.score, reverse=True)[:3]
        ]
    ranked = sorted(
        (quality for quality in qualities if quality.index in approved),
        key=lambda item: item.score,
        reverse=True,
    )
    fallback = FrameSelection(
        hero=hero_override or ranked[0].index,
        secondary=secondary_override or ranked[1].index,
        background=background_override or ranked[2].index,
        rationale="seleccion visible de respaldo",
    )
    if (
        hero_override is not None
        and secondary_override is not None
        and background_override is not None
        and hero_box_override is not None
        and secondary_box_override is not None
    ):
        return (
            FrameSelection(
                hero=hero_override,
                secondary=secondary_override,
                background=background_override,
                hero_box=hero_box_override,
                secondary_box=secondary_box_override,
                rationale="pareja y fondo fijados para revision",
            ),
            frames,
        )
    approved_text = ", ".join(str(index) for index in approved)
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.responses.create(
            model=settings.openai_thumbnail_review_model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "You are the art director for a high-performing anime recap "
                                f"thumbnail titled {metadata.title!r}. Inspect this numbered "
                                "contact sheet and select three real frames. Only choose from "
                                "these "
                                f"quality-approved frame numbers: {approved_text}. hero: a bright, "
                                "sharp and immediately recognizable male protagonist occupying "
                                "a large "
                                "part of the frame, preferably showing awakened power, a system "
                                "UI, "
                                "a weapon, determination, or a strong expression. Do not choose a "
                                "dark bloody face merely because it looks dramatic. Also return "
                                "hero_candidates: up to eight approved frame numbers ranked by "
                                "clean face, expression, unobstructed torso, and easy silhouette "
                                "extraction. secondary: a clearly recognizable female companion or "
                                "heroine with a visible face and torso, never another boy. Also "
                                "return girl_candidates: up to eight approved frames ranked by "
                                "clean female face, expression, unobstructed torso, and easy "
                                "silhouette extraction. "
                                "background: a vivid magic effect, system "
                                "interface, monster, battlefield, or action frame with room for "
                                "the "
                                "foreground. Avoid credits, logos, subtitles, black frames, blur, "
                                "gore as the focal point, office scenes, food, and duplicate "
                                "choices. Also return hero_box and secondary_box as [left, top, "
                                "right, bottom] percentages that tightly contain only the chosen "
                                "character, excluding UI panels and scenery. Return only JSON with "
                                "integer keys hero, secondary, background; arrays hero_candidates "
                                "and girl_candidates; those two boxes; and one short string "
                                "rationale."
                            ),
                        },
                        {"type": "input_image", "image_url": _data_url(reference_sheet)},
                    ],
                }
            ],
        )
        parsed = _json_object(response.output_text or "")
        initial_hero = _allowed_index(parsed.get("hero"), approved, fallback.hero)
        initial_secondary = _allowed_index(parsed.get("secondary"), approved, fallback.secondary)
        initial_hero_box = _bounded_box(parsed.get("hero_box"))
        initial_secondary_box = _bounded_box(parsed.get("secondary_box"))
        hero_candidates = (
            [hero_override]
            if hero_override is not None
            else _allowed_indices(
                parsed.get("hero_candidates"),
                approved,
                initial_hero,
            )
        )
        girl_candidates = (
            [secondary_override]
            if secondary_override is not None
            else _allowed_indices(
                parsed.get("girl_candidates"),
                approved,
                initial_secondary,
            )
        )
        if hero_override is not None and hero_box_override is not None:
            clean_hero, clean_hero_box = hero_override, hero_box_override
        else:
            clean_hero, clean_hero_box = _select_clean_subject(
                reference_sheet,
                frames,
                hero_candidates,
                metadata,
                settings,
                role="male protagonist",
                output_name="hero-candidates.jpg",
                fallback=hero_override or initial_hero,
                fallback_box=(0, 0, 100, 100) if hero_override else initial_hero_box,
            )
        if secondary_override is not None and secondary_box_override is not None:
            clean_secondary, clean_secondary_box = (
                secondary_override,
                secondary_box_override,
            )
        else:
            clean_secondary, clean_secondary_box = _select_clean_subject(
                reference_sheet,
                frames,
                girl_candidates,
                metadata,
                settings,
                role="female companion",
                output_name="girl-candidates.jpg",
                fallback=secondary_override or initial_secondary,
                fallback_box=((0, 0, 100, 100) if secondary_override else initial_secondary_box),
            )
        selection = FrameSelection(
            hero=clean_hero,
            secondary=clean_secondary,
            background=_allowed_index(parsed.get("background"), approved, fallback.background),
            hero_box=clean_hero_box,
            secondary_box=clean_secondary_box,
            rationale=str(parsed.get("rationale") or "")[:500],
        )
        if selection.secondary == selection.hero:
            alternate = next(
                (index for index in girl_candidates if index != selection.hero),
                next(index for index in approved if index != selection.hero),
            )
            selection = FrameSelection(
                hero=selection.hero,
                secondary=alternate,
                background=selection.background,
                hero_box=selection.hero_box,
                secondary_box=(0, 0, 100, 100),
                rationale=selection.rationale,
            )
        if selection.background in {selection.hero, selection.secondary}:
            alternate = next(
                index for index in approved if index not in {selection.hero, selection.secondary}
            )
            selection = FrameSelection(
                hero=selection.hero,
                secondary=selection.secondary,
                background=alternate,
                hero_box=selection.hero_box,
                secondary_box=selection.secondary_box,
                rationale=selection.rationale,
            )
        power_background = background_override or _select_power_background(
            reference_sheet,
            frames,
            qualities,
            metadata,
            settings,
            excluded={selection.hero, selection.secondary},
            fallback=selection.background,
        )
        selection = FrameSelection(
            hero=selection.hero,
            secondary=selection.secondary,
            background=power_background,
            hero_box=selection.hero_box,
            secondary_box=selection.secondary_box,
            hero_valid=selection.hero_valid,
            secondary_valid=selection.secondary_valid,
            rationale=selection.rationale,
        )
        needs_box_refinement = (
            hero_override is not None
            and hero_box_override is None
            or secondary_override is not None
            and secondary_box_override is None
        )
        if needs_box_refinement:
            try:
                selection = _refine_subject_boxes(selection, frames, metadata, settings)
            except Exception as error:
                LOGGER.warning("No se pudieron refinar los encuadres forzados: %s", error)
        if hero_box_override is not None or secondary_box_override is not None:
            selection = FrameSelection(
                hero=selection.hero,
                secondary=selection.secondary,
                background=selection.background,
                hero_box=hero_box_override or selection.hero_box,
                secondary_box=secondary_box_override or selection.secondary_box,
                hero_valid=selection.hero_valid,
                secondary_valid=selection.secondary_valid,
                rationale=selection.rationale,
            )
        return selection, frames
    except Exception as error:
        LOGGER.warning("No se pudieron seleccionar fotogramas con vision: %s", error)
        return fallback, frames


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Montserrat-ExtraBold.ttf",
        r"C:\Windows\Fonts\impact.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "DejaVuSans-Bold.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap_for_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        width = draw.textbbox((0, 0), candidate, font=font, stroke_width=8)[2]
        if current and width > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _fit_hook(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    max_height: int,
) -> tuple[list[str], ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    for size in range(126, 45, -4):
        font = _font(size)
        lines = _wrap_for_width(draw, text, font, max_width)
        joined = "\n".join(lines)
        box = draw.multiline_textbbox((0, 0), joined, font=font, spacing=-4, stroke_width=8)
        if len(lines) <= 3 and box[2] - box[0] <= max_width and box[3] - box[1] <= max_height:
            return lines, font
    font = _font(46)
    return _wrap_for_width(draw, text, font, max_width), font


def _draw_hook(
    canvas: Image.Image,
    hook: str,
    box: tuple[int, int, int, int],
    accent: tuple[int, int, int],
) -> None:
    if not hook:
        return
    draw = ImageDraw.Draw(canvas)
    x, y, width, height = box
    lines, font = _fit_hook(draw, hook.upper(), width, height)
    line_boxes = [draw.textbbox((0, 0), line, font=font, stroke_width=8) for line in lines]
    line_heights = [bounds[3] - bounds[1] for bounds in line_boxes]
    spacing = -5
    total_height = sum(line_heights) + spacing * max(0, len(lines) - 1)
    cursor_y = y + max(0, (height - total_height) // 2)

    draw.rounded_rectangle((x, cursor_y - 24, x + 120, cursor_y - 12), radius=6, fill=accent)
    for index, (line, line_height) in enumerate(zip(lines, line_heights, strict=True)):
        fill = accent if index == len(lines) - 1 else (255, 255, 255)
        draw.text(
            (x + 7, cursor_y + 8),
            line,
            font=font,
            fill=(0, 0, 0),
            stroke_width=10,
            stroke_fill=(0, 0, 0),
        )
        draw.text(
            (x, cursor_y),
            line,
            font=font,
            fill=fill,
            stroke_width=8,
            stroke_fill=(5, 7, 12),
        )
        cursor_y += line_height + spacing


def _compact_label(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.upper()).strip()
    lowered = normalized.lower()
    rules = (
        ("level f", "LEVEL F"),
        ("f-rank", "F-RANK"),
        ("f rank", "F-RANK"),
        ("rank f", "F-RANK"),
        ("weak", "WEAK?"),
        ("awaken", "AWAKENED"),
        ("s-rank", "S-RANK"),
        ("s rank", "S-RANK"),
        ("system", "SYSTEM"),
        ("reincarn", "REBORN"),
        ("surviv", "SURVIVE?"),
        ("magic", "MAGIC"),
        ("god", "GOD?"),
        ("strongest", "STRONGEST"),
        ("power", "POWER?"),
    )
    for marker, label in rules:
        if marker in lowered:
            return label
    words = re.findall(r"[A-Z0-9-]+", normalized)
    return " ".join(words[:2])[:18] or "POWER?"


def _power_label(metadata: VideoMetadata) -> str:
    return _compact_label(f"{metadata.title} {metadata.hook}")


def _draw_label(
    canvas: Image.Image,
    label: str,
    box: tuple[int, int, int, int],
    accent: tuple[int, int, int],
) -> None:
    label = _compact_label(label)
    draw = ImageDraw.Draw(canvas)
    x, y, width, height = box
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = _font(64)
    for size in range(126, 43, -2):
        candidate = _font(size)
        bounds = draw.textbbox((0, 0), label, font=candidate, stroke_width=9)
        if bounds[2] - bounds[0] <= width and bounds[3] - bounds[1] <= height:
            font = candidate
            break
    bounds = draw.textbbox((0, 0), label, font=font, stroke_width=9)
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    text_x = x + max(0, (width - text_width) // 2)
    text_y = y + max(0, (height - text_height) // 2) - bounds[1]
    draw.text(
        (text_x + 7, text_y + 8),
        label,
        font=font,
        fill=(0, 0, 0, 170),
        stroke_width=11,
        stroke_fill=(0, 0, 0, 170),
    )
    draw.text(
        (text_x, text_y),
        label,
        font=font,
        fill=accent,
        stroke_width=9,
        stroke_fill=(4, 5, 10),
    )


def _draw_arrow(
    canvas: Image.Image,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int] = (255, 220, 40),
) -> None:
    draw = ImageDraw.Draw(canvas)
    x1, y1 = start
    x2, y2 = end
    distance = math.hypot(x2 - x1, y2 - y1)
    if distance < 1:
        return
    unit_x = (x2 - x1) / distance
    unit_y = (y2 - y1) / distance
    normal_x = -unit_y
    normal_y = unit_x
    head = 54
    shaft = 22
    neck_x = x2 - unit_x * head
    neck_y = y2 - unit_y * head
    polygon = [
        (x1 + normal_x * shaft, y1 + normal_y * shaft),
        (neck_x + normal_x * shaft, neck_y + normal_y * shaft),
        (neck_x + normal_x * head, neck_y + normal_y * head),
        (x2, y2),
        (neck_x - normal_x * head, neck_y - normal_y * head),
        (neck_x - normal_x * shaft, neck_y - normal_y * shaft),
        (x1 - normal_x * shaft, y1 - normal_y * shaft),
    ]
    draw.line(polygon + [polygon[0]], fill=(4, 5, 10), width=16, joint="curve")
    draw.polygon(polygon, fill=color)
    draw.line(polygon + [polygon[0]], fill=(4, 5, 10), width=8, joint="curve")


def apply_contextual_thumbnail_overlay(
    source: Path,
    metadata: VideoMetadata,
    raw_output: Path,
    destination: Path,
    *,
    label: str | None = None,
    target_side: str = "right",
) -> Path:
    """Add a crisp story-specific label and arrow to an integrated thumbnail base."""
    if target_side not in {"left", "right"}:
        raise ConfigurationError("El objetivo de la miniatura debe ser 'left' o 'right'")

    try:
        with Image.open(source) as image:
            canvas = ImageOps.fit(
                image.convert("RGBA"),
                CANVAS_SIZE,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
    except OSError as error:
        raise ApiError(f"No se pudo abrir la base de miniatura: {source}") from error

    chosen_label = label.strip() if label is not None else _power_label(metadata)
    if not chosen_label:
        raise ConfigurationError("La etiqueta de miniatura no puede estar vacia")

    accent = (255, 220, 45)
    if target_side == "right":
        _draw_label(canvas, chosen_label, (675, 12, 585, 175), accent)
        _draw_arrow(canvas, (925, 190), (1040, 300), accent)
    else:
        _draw_label(canvas, chosen_label, (20, 12, 585, 175), accent)
        _draw_arrow(canvas, (355, 190), (240, 300), accent)

    raw_output.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(raw_output, format="PNG", optimize=True)
    return _youtube_image(raw_output, destination)


def _radial_glow(
    canvas: Image.Image,
    center: tuple[int, int],
    color: tuple[int, int, int],
    radius: int,
) -> None:
    layer = Image.new("RGBA", CANVAS_SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = center
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(*color, 150))
    layer = layer.filter(ImageFilter.GaussianBlur(radius / 2.2))
    canvas.alpha_composite(layer)


def _background(
    image: Image.Image,
    *,
    dark_side: str | None,
    accent: tuple[int, int, int],
) -> Image.Image:
    base = ImageOps.fit(image.convert("RGB"), CANVAS_SIZE, method=Image.Resampling.LANCZOS)
    base = base.filter(ImageFilter.GaussianBlur(1.15))
    base = ImageEnhance.Color(base).enhance(1.48)
    base = ImageEnhance.Contrast(base).enhance(1.24)
    base = ImageEnhance.Brightness(base).enhance(0.94).convert("RGBA")

    if dark_side:
        shade = Image.new("RGBA", CANVAS_SIZE, (0, 0, 0, 0))
        shade_pixels = shade.load()
        for x in range(CANVAS_SIZE[0]):
            progress = x / (CANVAS_SIZE[0] - 1)
            strength = (1 - progress) if dark_side == "left" else progress
            alpha = int(118 * max(0.0, min(1.0, strength * 1.35)))
            for y in range(CANVAS_SIZE[1]):
                shade_pixels[x, y] = (2, 5, 12, alpha)
        base.alpha_composite(shade)
    return base


def _crop_percent(
    image: Image.Image,
    box: tuple[int, int, int, int],
    *,
    padding_percent: int = 6,
) -> Image.Image:
    left, top, right, bottom = box
    left = max(0, left - padding_percent)
    top = max(0, top - padding_percent)
    right = min(100, right + padding_percent)
    bottom = min(100, bottom + padding_percent)
    pixel_box = (
        round(image.width * left / 100),
        round(image.height * top / 100),
        max(1, round(image.width * right / 100)),
        max(1, round(image.height * bottom / 100)),
    )
    return image.crop(pixel_box)


def _cutout_is_usable(image: Image.Image) -> bool:
    cutout = image.convert("RGBA")
    alpha = cutout.getchannel("A")
    histogram = alpha.histogram()
    coverage = sum(histogram[32:]) / max(1, cutout.width * cutout.height)
    mask = alpha.point(lambda value: 255 if value >= 32 else 0)
    mean_luma = ImageStat.Stat(cutout.convert("L"), mask=mask).mean[0]
    return coverage >= 0.015 and mean_luma >= 12.0


def _focus_cutout_on_face(image: Image.Image) -> Image.Image:
    try:
        import numpy as np
    except ImportError:
        return image

    cutout = image.convert("RGBA")
    rgba = np.asarray(cutout)
    red = rgba[:, :, 0].astype(int)
    green = rgba[:, :, 1].astype(int)
    blue = rgba[:, :, 2].astype(int)
    alpha = rgba[:, :, 3]
    skin = (
        (alpha >= 32)
        & (red > 70)
        & (red > green * 1.05)
        & (red > blue * 1.08)
        & ((red - green) > 10)
    )
    y_values, x_values = np.where(skin)
    if len(x_values) < 220 or len(x_values) > cutout.width * cutout.height * 0.12:
        return cutout
    face_left = int(x_values.min())
    face_right = int(x_values.max()) + 1
    face_top = int(y_values.min())
    face_bottom = int(y_values.max()) + 1
    face_width = face_right - face_left
    face_height = face_bottom - face_top
    if face_width > cutout.width * 0.45 or face_height > cutout.height * 0.5:
        return cutout

    center_x = (face_left + face_right) / 2
    crop_width = min(cutout.width, max(face_width * 3.6, cutout.width * 0.34))
    left = max(0, round(center_x - crop_width / 2))
    right = min(cutout.width, round(left + crop_width))
    left = max(0, right - round(crop_width))
    top = max(0, round(face_top - face_height * 0.55))
    return cutout.crop((left, top, right, cutout.height))


def _prepare_cutout(image: Image.Image, max_size: tuple[int, int]) -> Image.Image:
    cutout = image.convert("RGBA")
    alpha_box = cutout.getchannel("A").getbbox()
    if alpha_box:
        cutout = cutout.crop(alpha_box)
    scale = min(max_size[0] / cutout.width, max_size[1] / cutout.height)
    target_size = (
        max(1, round(cutout.width * scale)),
        max(1, round(cutout.height * scale)),
    )
    if target_size != cutout.size:
        cutout = cutout.resize(target_size, Image.Resampling.LANCZOS)
    alpha = cutout.getchannel("A")
    color = cutout.convert("RGB")
    color = ImageEnhance.Brightness(color).enhance(1.18)
    color = ImageEnhance.Contrast(color).enhance(1.1)
    color = ImageEnhance.Color(color).enhance(1.16)
    color = ImageEnhance.Sharpness(color).enhance(1.35)
    enhanced = color.convert("RGBA")
    enhanced.putalpha(alpha)
    return enhanced


def _paste_glow(
    canvas: Image.Image,
    cutout: Image.Image,
    position: tuple[int, int],
    color: tuple[int, int, int],
    *,
    opacity: float = 1.0,
) -> None:
    alpha = cutout.getchannel("A")
    for radius, strength in ((30, 0.42), (14, 0.68), (5, 0.95)):
        mask = alpha.filter(ImageFilter.GaussianBlur(radius))
        mask = mask.point(lambda value, factor=strength: min(255, int(value * factor)))
        glow = Image.new("RGBA", cutout.size, (*color, 0))
        glow.putalpha(mask)
        canvas.alpha_composite(glow, dest=position)
    if opacity < 1:
        faded = cutout.copy()
        faded.putalpha(alpha.point(lambda value: int(value * opacity)))
        canvas.alpha_composite(faded, dest=position)
    else:
        canvas.alpha_composite(cutout, dest=position)


def _paste_integrated(
    canvas: Image.Image,
    cutout: Image.Image,
    position: tuple[int, int],
    light_color: tuple[int, int, int],
    *,
    opacity: float = 1.0,
) -> None:
    subject = cutout.convert("RGBA")
    alpha = subject.getchannel("A").filter(ImageFilter.GaussianBlur(0.75))
    if opacity < 1.0:
        alpha = alpha.point(lambda value: round(value * opacity))
    subject.putalpha(alpha)

    shadow_mask = alpha.filter(ImageFilter.GaussianBlur(18)).point(
        lambda value: round(value * 0.52)
    )
    shadow = Image.new("RGBA", subject.size, (0, 0, 0, 0))
    shadow.putalpha(shadow_mask)
    canvas.alpha_composite(shadow, dest=(position[0] + 10, position[1] + 14))

    expanded = alpha.filter(ImageFilter.MaxFilter(7))
    rim_mask = ImageChops.subtract(expanded, alpha).filter(ImageFilter.GaussianBlur(1.2))
    rim_mask = rim_mask.point(lambda value: round(value * 0.72))
    rim = Image.new("RGBA", subject.size, (*light_color, 0))
    rim.putalpha(rim_mask)
    canvas.alpha_composite(rim, dest=position)
    canvas.alpha_composite(subject, dest=position)


def _compose_magazine(
    background: Image.Image,
    hero: Image.Image,
    secondary: Image.Image,
    hook: str,
    layout: int,
    *,
    alternate_hook: str | None = None,
) -> Image.Image:
    concept = (layout - 1) % 3 + 1
    label = _compact_label(hook)
    alternate_label = _compact_label(alternate_hook or hook)

    if concept == 1:
        # Story-specific rank: boy and girl overlap naturally in one shared scene.
        accent = (255, 220, 45)
        canvas = _background(background, dark_side=None, accent=accent)
        _radial_glow(canvas, (1040, 410), (255, 78, 86), 245)
        _radial_glow(canvas, (250, 420), (70, 210, 255), 270)
        secondary_cutout = _prepare_cutout(secondary, (730, 760))
        secondary_position = (1280 - secondary_cutout.width - 10, -20)
        _paste_integrated(
            canvas,
            secondary_cutout,
            secondary_position,
            (255, 128, 88),
            opacity=0.94,
        )
        hero_cutout = _prepare_cutout(hero, (670, 690))
        hero_position = (-25, 728 - hero_cutout.height)
        _paste_integrated(canvas, hero_cutout, hero_position, (86, 226, 255))
        _draw_label(canvas, label, (25, 24, 390, 125), accent)
        _draw_arrow(canvas, (385, 150), (300, 245), accent)

    elif concept == 2:
        # Curiosity alternative: reverse visual weight and compare a simpler word.
        accent = (255, 220, 45)
        canvas = _background(background, dark_side=None, accent=accent)
        _radial_glow(canvas, (240, 410), (255, 86, 110), 250)
        _radial_glow(canvas, (1030, 410), (60, 217, 255), 270)
        secondary_cutout = _prepare_cutout(secondary, (730, 760))
        secondary_position = (-10, -20)
        _paste_integrated(
            canvas,
            secondary_cutout,
            secondary_position,
            (255, 126, 92),
            opacity=0.94,
        )
        hero_cutout = _prepare_cutout(hero, (690, 700))
        hero_position = (1280 - hero_cutout.width + 22, 730 - hero_cutout.height)
        _paste_integrated(canvas, hero_cutout, hero_position, (82, 226, 255))
        _draw_label(canvas, alternate_label, (865, 24, 390, 125), accent)
        _draw_arrow(canvas, (885, 150), (975, 245), accent)

    else:
        # Clean control: the same natural duo without text or graphic dividers.
        accent = (78, 221, 255)
        canvas = _background(background, dark_side=None, accent=accent)
        _radial_glow(canvas, (990, 430), (255, 84, 104), 250)
        _radial_glow(canvas, (275, 430), accent, 275)
        secondary_cutout = _prepare_cutout(secondary, (730, 760))
        secondary_position = (1280 - secondary_cutout.width - 10, -20)
        _paste_integrated(
            canvas,
            secondary_cutout,
            secondary_position,
            (255, 128, 92),
            opacity=0.95,
        )
        hero_cutout = _prepare_cutout(hero, (690, 700))
        hero_position = (-35, 730 - hero_cutout.height)
        _paste_integrated(canvas, hero_cutout, hero_position, accent)

    return canvas.convert("RGB")


def _magazine_variants(
    reference_sheet: Path,
    metadata: VideoMetadata,
    output_dir: Path,
    settings: Settings,
    *,
    hero_frame: int | None = None,
    secondary_frame: int | None = None,
    background_frame: int | None = None,
    hero_box: tuple[int, int, int, int] | None = None,
    secondary_box: tuple[int, int, int, int] | None = None,
    primary_text: str | None = None,
    alternate_text: str | None = None,
) -> list[Path]:
    selection, frames = _select_strategic_frames(
        reference_sheet,
        metadata,
        settings,
        hero_override=hero_frame,
        secondary_override=secondary_frame,
        background_override=background_frame,
        hero_box_override=hero_box,
        secondary_box_override=secondary_box,
    )
    write_json(output_dir / "frame-selection.json", asdict(selection))
    write_json(
        output_dir / "frame-quality.json",
        {"frames": [asdict(quality) for quality in _frame_qualities(frames)]},
    )
    LOGGER.info(
        "Fotogramas elegidos: protagonista=%d, secundario=%d, fondo=%d",
        selection.hero,
        selection.secondary,
        selection.background,
    )

    model_home = settings.output_dir / ".models" / "rembg"
    model_home.mkdir(parents=True, exist_ok=True)
    os.environ["U2NET_HOME"] = str(model_home)
    numba_cache = settings.output_dir / ".models" / "numba"
    numba_cache.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(numba_cache)
    try:
        from rembg import new_session, remove

        session = new_session(settings.thumbnail_background_model)
    except Exception as error:
        raise ApiError(
            "No se pudo iniciar el recorte de personajes. Ejecuta "
            f"python -m pip install 'rembg[cpu]': {error}"
        ) from error

    hero_source = frames[selection.hero - 1]
    secondary_source = frames[selection.secondary - 1]
    background_source = frames[selection.background - 1]
    try:
        with Image.open(hero_source) as image:
            full_hero_source = image.convert("RGB")
            hero_source_image = _crop_percent(full_hero_source, selection.hero_box)
            hero = remove(hero_source_image, session=session).convert("RGBA")
            if not _cutout_is_usable(hero) and selection.hero_box != (0, 0, 100, 100):
                LOGGER.warning(
                    "El encuadre del protagonista fallo; reintentando con el fotograma completo"
                )
                hero = remove(full_hero_source, session=session).convert("RGBA")
        with Image.open(secondary_source) as image:
            full_secondary_source = image.convert("RGB")
            secondary_source_image = _crop_percent(
                full_secondary_source,
                selection.secondary_box,
            )
            secondary = remove(secondary_source_image, session=session).convert("RGBA")
            if not _cutout_is_usable(secondary) and selection.secondary_box != (
                0,
                0,
                100,
                100,
            ):
                LOGGER.warning(
                    "El encuadre de la chica fallo; reintentando con el fotograma completo"
                )
                secondary = remove(full_secondary_source, session=session).convert("RGBA")
        with Image.open(background_source) as image:
            background = image.convert("RGB").copy()
    except Exception as error:
        raise ApiError(f"No se pudieron recortar los personajes: {error}") from error

    hero = _focus_cutout_on_face(hero)
    secondary = _focus_cutout_on_face(secondary)
    hero.save(output_dir / "hero-cutout.png")
    secondary.save(output_dir / "secondary-cutout.png")
    if not _cutout_is_usable(hero):
        raise ApiError("El recorte del protagonista no es suficientemente visible")
    if not _cutout_is_usable(secondary):
        raise ApiError("El recorte de la chica no es suficientemente visible")
    label = primary_text or _power_label(metadata)
    alternate_label = alternate_text or label
    variants: list[Path] = []
    for index in range(1, settings.thumbnail_variants + 1):
        LOGGER.info(
            "Componiendo miniatura tipo revista %d/%d",
            index,
            settings.thumbnail_variants,
        )
        composed = _compose_magazine(
            background,
            hero,
            secondary,
            label,
            index,
            alternate_hook=alternate_label,
        )
        raw = output_dir / f"thumbnail-{index:02d}-raw.png"
        composed.save(raw, format="PNG", optimize=True)
        final = output_dir / f"thumbnail-{index:02d}.jpg"
        variants.append(_youtube_image(raw, final))
    return variants


def _integration_prompt(settings: Settings) -> str:
    path = settings.thumbnail_integration_prompt_file
    if path.is_file():
        prompt = path.read_text(encoding="utf-8").strip()
        if prompt:
            return prompt
    return (
        "Rebuild Image 1 as one naturally integrated 16:9 anime frame using the other "
        "images as exact character and background references. Preserve identities, hair, "
        "outfits, monster design, and composition. Make both human facial expressions "
        "substantially more exaggerated and click-worthy but not grotesque. Keep both faces "
        "large and unobstructed. Harmonize lighting, edges, shadows, color, scale, and depth. "
        "Leave upper-right negative space. Do not add text, arrows, logos, subtitles, extra "
        "people, duplicate faces, or extra limbs."
    )


def _request_integrated_base(
    inputs: list[Path],
    output: Path,
    settings: Settings,
) -> Path:
    try:
        from openai import OpenAI
    except ImportError as error:
        raise ApiError(
            "Falta el SDK de OpenAI. Instala el proyecto con: python3 -m pip install -e ."
        ) from error

    if len(inputs) < 2 or any(not path.is_file() for path in inputs):
        raise ApiError("Faltan referencias para integrar la miniatura con GPT Image 2")

    output.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=settings.openai_api_key)
    try:
        with ExitStack() as stack:
            image_files = [stack.enter_context(path.open("rb")) for path in inputs]
            result = client.images.edit(
                model=settings.openai_image_model,
                image=image_files,
                prompt=_integration_prompt(settings),
                n=1,
                size="1280x720",
                quality=settings.openai_image_quality,
                output_format="png",
            )
        output.write_bytes(_response_bytes(result))
    except Exception as error:
        raise ApiError(f"GPT Image 2 no pudo integrar la miniatura: {error}") from error
    return output


def _hybrid_variants(
    reference_sheet: Path,
    metadata: VideoMetadata,
    output_dir: Path,
    settings: Settings,
    *,
    hero_frame: int | None = None,
    secondary_frame: int | None = None,
    background_frame: int | None = None,
    hero_box: tuple[int, int, int, int] | None = None,
    secondary_box: tuple[int, int, int, int] | None = None,
    primary_text: str | None = None,
    alternate_text: str | None = None,
) -> list[Path]:
    # Variant 2 always places the woman on the left and the man on the right, leaving
    # upper-right room for a short contextual label.
    guide_settings = replace(settings, thumbnail_variants=max(2, settings.thumbnail_variants))
    local_variants = _magazine_variants(
        reference_sheet,
        metadata,
        output_dir,
        guide_settings,
        hero_frame=hero_frame,
        secondary_frame=secondary_frame,
        background_frame=background_frame,
        hero_box=hero_box,
        secondary_box=secondary_box,
        primary_text=primary_text,
        alternate_text=alternate_text,
    )
    guide = local_variants[1]

    try:
        selection_payload = json.loads((output_dir / "frame-selection.json").read_text("utf-8"))
        frames = sorted((reference_sheet.parent / "reference_frames").glob("frame-*.jpg"))
        references = [
            guide,
            frames[int(selection_payload["hero"]) - 1],
            frames[int(selection_payload["secondary"]) - 1],
            frames[int(selection_payload["background"]) - 1],
        ]
        integrated_raw = _request_integrated_base(
            references,
            output_dir / "gpt-image2-integrated-base.png",
            settings,
        )
        integrated = _youtube_image(
            integrated_raw,
            output_dir / "gpt-image2-integrated-base.jpg",
        )
        contextual = apply_contextual_thumbnail_overlay(
            integrated_raw,
            metadata,
            output_dir / "gpt-image2-contextual-raw.png",
            output_dir / "gpt-image2-contextual.jpg",
            label=primary_text,
            target_side="right",
        )
        write_json(
            output_dir / "hybrid-manifest.json",
            {
                "model": settings.openai_image_model,
                "operation": "multi-image edit plus deterministic contextual overlay",
                "quality": settings.openai_image_quality,
                "size": "1280x720",
                "prompt": str(settings.thumbnail_integration_prompt_file),
                "inputs": [str(path) for path in references],
                "contextual_label": primary_text or _power_label(metadata),
                "integrated_base": str(integrated),
                "contextual_thumbnail": str(contextual),
                "api_edits": 1,
            },
        )
        return [guide, integrated, contextual]
    except (ApiError, KeyError, IndexError, OSError, TypeError, ValueError) as error:
        LOGGER.warning(
            "La integracion GPT Image 2 fallo; se conservaran las variantes locales: %s",
            error,
        )
        return local_variants[: settings.thumbnail_variants]


def _generated_variants(
    transcript: str,
    metadata: VideoMetadata,
    output_dir: Path,
    settings: Settings,
) -> list[Path]:
    try:
        from openai import OpenAI
    except ImportError as error:
        raise ApiError(
            "Falta el SDK de OpenAI. Instala el proyecto con: python3 -m pip install -e ."
        ) from error
    client = OpenAI(api_key=settings.openai_api_key)
    variants: list[Path] = []
    for index in range(1, settings.thumbnail_variants + 1):
        LOGGER.info("Generando miniatura %d/%d con OpenAI", index, settings.thumbnail_variants)
        try:
            result = client.images.generate(
                model=settings.openai_image_model,
                prompt=_prompt(settings, metadata, transcript, index),
                size=settings.openai_image_size,
                quality=settings.openai_image_quality,
            )
        except Exception as error:
            raise ApiError(f"OpenAI fallo al generar la miniatura {index}: {error}") from error
        raw = output_dir / f"thumbnail-{index:02d}-raw.png"
        raw.write_bytes(_response_bytes(result))
        final = output_dir / f"thumbnail-{index:02d}.jpg"
        variants.append(_youtube_image(raw, final))
    return variants


def generate_variants(
    reference_sheet: Path | None,
    transcript: str,
    metadata: VideoMetadata,
    output_dir: Path,
    settings: Settings,
    *,
    hero_frame: int | None = None,
    secondary_frame: int | None = None,
    background_frame: int | None = None,
    hero_box: tuple[int, int, int, int] | None = None,
    secondary_box: tuple[int, int, int, int] | None = None,
    primary_text: str | None = None,
    alternate_text: str | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if settings.thumbnail_mode in {"frames", "hybrid"}:
        if not reference_sheet:
            raise ApiError(f"THUMBNAIL_MODE={settings.thumbnail_mode} requiere referencias")
        if settings.thumbnail_mode == "hybrid":
            return _hybrid_variants(
                reference_sheet,
                metadata,
                output_dir,
                settings,
                hero_frame=hero_frame,
                secondary_frame=secondary_frame,
                background_frame=background_frame,
                hero_box=hero_box,
                secondary_box=secondary_box,
                primary_text=primary_text,
                alternate_text=alternate_text,
            )
        return _magazine_variants(
            reference_sheet,
            metadata,
            output_dir,
            settings,
            hero_frame=hero_frame,
            secondary_frame=secondary_frame,
            background_frame=background_frame,
            hero_box=hero_box,
            secondary_box=secondary_box,
            primary_text=primary_text,
            alternate_text=alternate_text,
        )
    return _generated_variants(transcript, metadata, output_dir, settings)


def choose_best(variants: list[Path], metadata: VideoMetadata, settings: Settings) -> Path:
    if not variants:
        raise ApiError("No hay miniaturas para seleccionar")
    if len(variants) == 1:
        return variants[0]

    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        content: list[dict[str, str]] = [
            {
                "type": "input_text",
                "text": (
                    f"Choose the strongest YouTube thumbnail for the title {metadata.title!r}. "
                    "Judge each image as if reduced to 160x90 pixels. Prioritize an immediately "
                    "recognizable bright protagonist or power spectacle, one dominant story idea, "
                    "clean subject edges, strong local contrast, and an accurate promise that "
                    "matches the title. Reject dark or blurry faces, tiny subjects, generic long "
                    "questions, decorative borders, clutter, gore as the focal point, and cutout "
                    "artifacts. Textless is preferable when it tells the story; any text must be "
                    "two words or fewer. Images are numbered in order. Reply only with the integer "
                    f"1 through {len(variants)}."
                ),
            }
        ]
        content.extend({"type": "input_image", "image_url": _data_url(path)} for path in variants)
        response = client.responses.create(
            model=settings.openai_thumbnail_review_model,
            input=[{"role": "user", "content": content}],
        )
        match = re.search(r"\b([1-9][0-9]*)\b", response.output_text or "")
        selected = int(match.group(1)) if match else 1
        if not 1 <= selected <= len(variants):
            selected = 1
        LOGGER.info("Miniatura seleccionada por revision visual: %d", selected)
        return variants[selected - 1]
    except Exception as error:
        LOGGER.warning("No se pudo revisar las miniaturas; se usara la primera: %s", error)
        return variants[0]


def _make_review_sheet(
    variants: list[Path],
    recommended: Path,
    output: Path,
) -> Path:
    card_width, card_height = 640, 420
    preview_size = (620, 349)
    sheet = Image.new("RGB", (card_width * len(variants), card_height), (8, 10, 16))
    draw = ImageDraw.Draw(sheet)
    label_font = _font(30)
    for index, path in enumerate(variants):
        x = index * card_width + 10
        y = 60
        with Image.open(path) as image:
            preview = ImageOps.fit(
                image.convert("RGB"),
                preview_size,
                method=Image.Resampling.LANCZOS,
            )
        sheet.paste(preview, (x, y))
        selected = path.resolve() == recommended.resolve()
        color = (255, 220, 45) if selected else (74, 86, 110)
        draw.rectangle(
            (x - 3, y - 3, x + preview_size[0] + 2, y + preview_size[1] + 2),
            outline=color,
            width=6 if selected else 3,
        )
        label = f"{chr(65 + index)}{'  RECOMMENDED' if selected else ''}"
        draw.text((x, 15), label, font=label_font, fill=color)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="JPEG", quality=91, optimize=True)
    return output


def regenerate_job_thumbnails(
    job_dir: Path,
    settings: Settings,
    *,
    frame_count: int | None = None,
    hero_frame: int | None = None,
    secondary_frame: int | None = None,
    background_frame: int | None = None,
    hero_box: tuple[int, int, int, int] | None = None,
    secondary_box: tuple[int, int, int, int] | None = None,
    primary_text: str | None = None,
    alternate_text: str | None = None,
) -> ThumbnailReviewResult:
    from .media import make_contact_sheet, require_media_tools

    job_dir = job_dir.expanduser().resolve()
    manifest_path = job_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"Manifest invalido: {manifest_path}") from error
    if not isinstance(manifest, dict):
        raise ConfigurationError(f"Manifest invalido: {manifest_path}")

    source = Path(str(manifest.get("source_video") or job_dir / "source" / "video.mp4"))
    metadata_path = Path(str(manifest.get("metadata") or job_dir / "metadata.json"))
    transcript_path = Path(
        str(manifest.get("transcript") or job_dir / "transcript" / "transcript.txt")
    )
    if not source.is_file():
        raise ConfigurationError(f"No existe el video fuente del trabajo: {source}")
    if not transcript_path.is_file():
        raise ConfigurationError(f"No existe la transcripcion del trabajo: {transcript_path}")
    metadata = load_metadata(metadata_path)
    transcript = transcript_path.read_text(encoding="utf-8")
    ffmpeg, ffprobe = require_media_tools(settings)

    review_name = (
        "thumbnail-review-v8"
        if settings.thumbnail_mode == "hybrid"
        else "thumbnail-review-v7"
    )
    output_dir = job_dir / review_name
    reference_sheet = make_contact_sheet(
        source,
        output_dir / "reference-sheet.jpg",
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        frame_count=max(6, frame_count or settings.thumbnail_frame_count),
    )
    variants = generate_variants(
        reference_sheet,
        transcript,
        metadata,
        output_dir,
        settings,
        hero_frame=hero_frame,
        secondary_frame=secondary_frame,
        background_frame=background_frame,
        hero_box=hero_box,
        secondary_box=secondary_box,
        primary_text=primary_text,
        alternate_text=alternate_text,
    )
    recommended_source = choose_best(variants, metadata, settings)
    recommended = output_dir / "recommended.jpg"
    shutil.copy2(recommended_source, recommended)
    review_sheet = _make_review_sheet(
        variants,
        recommended_source,
        output_dir / "review-sheet.jpg",
    )
    write_json(
        output_dir / "review-manifest.json",
        {
            "source_video": str(source),
            "published_thumbnail_unchanged": True,
            "composition_rule": "male_female_pair",
            "frame_count": max(6, frame_count or settings.thumbnail_frame_count),
            "hero_frame_override": hero_frame,
            "girl_frame_override": secondary_frame,
            "background_frame_override": background_frame,
            "hero_box_override": hero_box,
            "girl_box_override": secondary_box,
            "primary_text": primary_text,
            "alternate_text": alternate_text,
            "variants": [str(path) for path in variants],
            "recommended": str(recommended),
            "review_sheet": str(review_sheet),
        },
    )
    return ThumbnailReviewResult(
        output_dir=output_dir,
        variants=tuple(variants),
        recommended=recommended,
        review_sheet=review_sheet,
    )
