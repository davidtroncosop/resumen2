from __future__ import annotations

import json
import logging
import math
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .command import run
from .config import Settings
from .errors import ConfigurationError, ExternalToolError

LOGGER = logging.getLogger(__name__)

SILENCE_START = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END = re.compile(r"silence_end:\s*([0-9.]+)")


def require_media_tools(settings: Settings) -> tuple[str, str]:
    ffmpeg = settings.executable("ffmpeg")
    ffprobe = settings.executable("ffprobe")
    missing = [name for name, value in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)) if not value]
    if missing:
        raise ConfigurationError(
            "Faltan herramientas de video: "
            + ", ".join(missing)
            + ". Instala FFmpeg o configura FFMPEG_PATH/FFPROBE_PATH."
        )
    return ffmpeg, ffprobe


def ensure_free_space(path: Path, minimum_gb: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(path).free / (1024**3)
    if free_gb < minimum_gb:
        raise ExternalToolError(
            f"Espacio insuficiente: {free_gb:.1f} GB libres; se requieren {minimum_gb:.1f} GB"
        )


def probe_duration(path: Path, ffprobe: str) -> float:
    completed = run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            path,
        ]
    )
    try:
        duration = float(json.loads(completed.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ExternalToolError(f"No se pudo leer la duracion de {path}") from error
    if duration <= 0:
        raise ExternalToolError(f"Duracion invalida para {path}: {duration}")
    return duration


def extract_audio_chunks(
    video: Path,
    destination: Path,
    *,
    ffmpeg: str,
    chunk_seconds: int,
    max_upload_mb: int,
) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    pattern = destination / "audio-%04d.flac"
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-i",
            video,
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "flac",
            "-f",
            "segment",
            "-segment_time",
            str(chunk_seconds),
            "-reset_timestamps",
            "1",
            pattern,
        ]
    )
    chunks = sorted(destination.glob("audio-*.flac"))
    if not chunks:
        raise ExternalToolError("No se pudo extraer una pista de audio del video")
    limit_bytes = max_upload_mb * 1024 * 1024
    oversized = [path for path in chunks if path.stat().st_size > limit_bytes]
    if oversized:
        details = ", ".join(
            f"{path.name} ({path.stat().st_size / 1024**2:.1f} MB)" for path in oversized
        )
        raise ExternalToolError(
            f"Hay fragmentos mayores al limite de {max_upload_mb} MB: {details}. "
            "Reduce GROQ_AUDIO_CHUNK_SECONDS."
        )
    return chunks


def detect_silences(
    video: Path,
    *,
    ffmpeg: str,
    threshold_db: float,
    minimum_seconds: float,
    duration: float,
) -> list[tuple[float, float]]:
    completed = run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            video,
            "-vn",
            "-af",
            f"silencedetect=noise={threshold_db}dB:d={minimum_seconds}",
            "-f",
            "null",
            "-",
        ]
    )
    starts = [float(value) for value in SILENCE_START.findall(completed.stderr)]
    ends = [float(value) for value in SILENCE_END.findall(completed.stderr)]
    silences: list[tuple[float, float]] = []
    for index, start in enumerate(starts):
        end = ends[index] if index < len(ends) else duration
        if end > start:
            silences.append((max(0.0, start), min(duration, end)))
    return silences


def keep_intervals(
    duration: float,
    silences: list[tuple[float, float]],
    padding: float,
    max_removal_percent: float,
) -> tuple[list[tuple[float, float]], float]:
    removals: list[tuple[float, float]] = []
    for start, end in sorted(silences):
        cut_start = max(0.0, start + padding)
        cut_end = min(duration, end - padding)
        if cut_end <= cut_start:
            continue
        if removals and cut_start <= removals[-1][1]:
            removals[-1] = (removals[-1][0], max(removals[-1][1], cut_end))
        else:
            removals.append((cut_start, cut_end))

    removed = sum(end - start for start, end in removals)
    percent = (removed / duration * 100) if duration else 0.0
    if percent > max_removal_percent:
        return [(0.0, duration)], 0.0

    keeps: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in removals:
        if start - cursor > 0.04:
            keeps.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor > 0.04:
        keeps.append((cursor, duration))
    return keeps or [(0.0, duration)], percent


def _video_encoder_args(ffmpeg: str) -> list[str]:
    try:
        encoders = run([ffmpeg, "-hide_banner", "-encoders"]).stdout
    except ExternalToolError:
        encoders = ""
    if "h264_videotoolbox" in encoders:
        LOGGER.info("Usando codificacion H.264 por hardware (VideoToolbox)")
        return [
            "-c:v",
            "h264_videotoolbox",
            "-profile:v",
            "high",
            "-b:v",
            "5M",
            "-maxrate",
            "8M",
            "-bufsize",
            "10M",
            "-allow_sw",
            "1",
            "-pix_fmt",
            "nv12",
        ]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]


def compact_video(
    video: Path,
    output: Path,
    intervals: list[tuple[float, float]],
    *,
    ffmpeg: str,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    script_path = output.with_suffix(".filter.txt")
    lines = []
    labels = []
    for index, (start, end) in enumerate(intervals):
        label = f"v{index}"
        labels.append(f"[{label}]")
        lines.append(f"[0:v:0]trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS[{label}]")
    lines.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[vout]")
    script_path.write_text(";\n".join(lines) + "\n", encoding="utf-8")
    encoder_args = _video_encoder_args(ffmpeg)
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-i",
            video,
            "-filter_complex_script",
            script_path,
            "-map",
            "[vout]",
            "-an",
            *encoder_args,
            output,
        ]
    )
    return output


def compose_video(
    video: Path,
    narration: Path,
    output: Path,
    *,
    ffmpeg: str,
    ffprobe: str,
    tolerance: float,
) -> tuple[float, float]:
    audio_duration = probe_duration(narration, ffprobe)
    if output.is_file() and output.stat().st_size > 1024 * 1024:
        try:
            final_dur = probe_duration(output, ffprobe)
            if final_dur > 0:
                LOGGER.info("Reutilizando video compuesto existente: %s", output)
                return audio_duration, final_dur
        except Exception:
            LOGGER.warning("Video existente %s incompleto o dañado; se re-renderizara.", output)
            output.unlink(missing_ok=True)

    video_duration = probe_duration(video, ffprobe)
    ratio = audio_duration / video_duration
    LOGGER.info(
        "Ajustando video %.2fs -> %.2fs (factor de tiempo %.4f)",
        video_duration,
        audio_duration,
        ratio,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    video_filter = (
        f"[0:v:0]setpts={ratio:.10f}*PTS,"
        "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[vout]"
    )
    encoder_args = _video_encoder_args(ffmpeg)
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-i",
            video,
            "-i",
            narration,
            "-filter_complex",
            video_filter,
            "-map",
            "[vout]",
            "-map",
            "1:a:0",
            *encoder_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{audio_duration:.6f}",
            "-movflags",
            "+faststart",
            output,
        ]
    )
    final_duration = probe_duration(output, ffprobe)
    difference = abs(final_duration - audio_duration)
    if difference > tolerance:
        raise ExternalToolError(
            f"El video quedo desincronizado por {difference:.3f}s (tolerancia {tolerance:.3f}s)"
        )
    return audio_duration, final_duration


def make_contact_sheet(
    video: Path,
    output: Path,
    *,
    ffmpeg: str,
    ffprobe: str,
    frame_count: int,
) -> Path:
    duration = probe_duration(video, ffprobe)
    frame_dir = output.parent / "reference_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for stale_frame in frame_dir.glob("frame-*.jpg"):
        stale_frame.unlink()
    frames: list[Path] = []
    digits = max(2, len(str(frame_count)))
    for index in range(frame_count):
        moment = duration * (index + 1) / (frame_count + 1)
        frame = frame_dir / f"frame-{index + 1:0{digits}d}.jpg"
        run(
            [
                ffmpeg,
                "-hide_banner",
                "-y",
                "-ss",
                f"{moment:.3f}",
                "-i",
                video,
                "-frames:v",
                "1",
                "-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2:black",
                "-q:v",
                "2",
                frame,
            ]
        )
        frames.append(frame)

    tile_width, tile_height = (320, 180) if frame_count <= 36 else (256, 144)
    columns = min(8, max(3, math.ceil(math.sqrt(frame_count * 0.75))))
    rows = math.ceil(frame_count / columns)
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "black")
    draw = ImageDraw.Draw(sheet)
    try:
        label_font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            30 if tile_width >= 320 else 23,
        )
    except OSError:
        label_font = ImageFont.load_default()
    for index, frame in enumerate(frames):
        with Image.open(frame) as image:
            image = ImageOps.fit(image.convert("RGB"), (tile_width, tile_height))
            x = (index % columns) * tile_width
            y = (index // columns) * tile_height
            sheet.paste(image, (x, y))
            badge_width = 50 if tile_width >= 320 else 42
            badge_height = 42 if tile_width >= 320 else 34
            draw.rounded_rectangle(
                (x + 8, y + 8, x + 8 + badge_width, y + 8 + badge_height),
                radius=8,
                fill=(0, 0, 0),
            )
            draw.text(
                (x + 8 + badge_width // 2, y + 8 + badge_height // 2),
                str(index + 1),
                font=label_font,
                fill=(255, 222, 54),
                anchor="mm",
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="JPEG", quality=88, optimize=True)
    return output
