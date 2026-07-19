from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from .command import run
from .config import Settings
from .errors import ApiError, ConfigurationError, ExternalToolError
from .media import (
    _video_encoder_args,
    ensure_free_space,
    probe_duration,
    require_media_tools,
)
from .speech import _fish_request
from .utils import write_json

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TimedSegment:
    start: float
    end: float
    text: str


@dataclass(slots=True)
class SyncBlock:
    index: int
    source_start: float
    source_end: float
    text: str
    audio_path: str = ""
    audio_duration: float = 0.0
    visual_start: float = 0.0
    visual_end: float = 0.0
    mode: str = ""
    speed: float = 1.0
    removed_seconds: float = 0.0
    extended_seconds: float = 0.0


def _source_video_for_job(job_dir: Path) -> Path | None:
    manifest_path = job_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        source_value = manifest.get("source_video") if isinstance(manifest, dict) else None
        if isinstance(source_value, str) and source_value:
            source_path = Path(source_value).expanduser().resolve()
            if source_path.is_file() and source_path.stat().st_size:
                return source_path
    candidates = sorted(
        path
        for path in (job_dir / "source").glob("video.*")
        if path.is_file() and path.suffix not in {".part", ".ytdl", ".json"}
    )
    return max(candidates, key=lambda path: path.stat().st_size) if candidates else None


def _normalize_audio(source: Path, output: Path, ffmpeg: str) -> Path:
    if output.exists() and output.stat().st_size > 1024:
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".flac.part")
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            source,
            "-map",
            "0:a:0",
            "-af",
            "asetpts=PTS-STARTPTS",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "flac",
            "-f",
            "flac",
            temporary,
        ]
    )
    temporary.replace(output)
    return output


def _translate_verbose(audio: Path, settings: Settings) -> dict[str, object]:
    try:
        from groq import Groq
    except ImportError as error:
        raise ApiError("Falta el SDK de Groq") from error

    client = Groq(api_key=settings.groq_api_key)
    with audio.open("rb") as handle:
        result = client.audio.translations.create(
            file=(audio.name, handle.read()),
            model=settings.groq_whisper_model,
            response_format="verbose_json",
            temperature=0.0,
        )
    data = result.to_dict()
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ApiError(f"Groq no devolvio timestamps para {audio.name}")
    segments = []
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        segments.append(
            {
                "start": float(item.get("start") or 0.0),
                "end": float(item.get("end") or 0.0),
                "text": text,
            }
        )
    if not segments:
        raise ApiError(f"Groq devolvio segmentos vacios para {audio.name}")
    return {
        "duration": float(data.get("duration") or 0.0),
        "language": str(data.get("language") or ""),
        "text": str(data.get("text") or "").strip(),
        "segments": segments,
    }


def _timed_chunks(
    chunks: list[Path], sync_dir: Path, settings: Settings, ffmpeg: str, ffprobe: str
) -> tuple[list[tuple[float, float, list[TimedSegment]]], float]:
    timed_dir = sync_dir / "timed"
    timeline = 0.0
    results: list[tuple[float, float, list[TimedSegment]]] = []

    for index, chunk in enumerate(chunks, start=1):
        normalized = _normalize_audio(chunk, timed_dir / f"audio-{index:04d}.flac", ffmpeg)
        duration = probe_duration(normalized, ffprobe)
        cache = timed_dir / f"segments-{index:04d}.json"
        if cache.exists() and cache.stat().st_size:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            LOGGER.info("Reutilizando timestamps %d/%d", index, len(chunks))
        else:
            LOGGER.info("Traduciendo con timestamps %d/%d", index, len(chunks))
            payload = _translate_verbose(normalized, settings)
            write_json(cache, payload)

        raw_segments = payload.get("segments") if isinstance(payload, dict) else None
        if not isinstance(raw_segments, list):
            raise ApiError(f"Cache de timestamps invalida: {cache}")
        segments: list[TimedSegment] = []
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            start = max(0.0, float(item.get("start") or 0.0))
            end = min(duration, float(item.get("end") or 0.0))
            text = str(item.get("text") or "").strip()
            if text and end > start:
                segments.append(TimedSegment(timeline + start, timeline + end, text))
        if not segments:
            raise ApiError(f"No hay segmentos utilizables en {cache}")
        results.append((timeline, timeline + duration, segments))
        timeline += duration
    return results, timeline


def _group_chunk(
    segments: list[TimedSegment], chunk_start: float, chunk_end: float, target_seconds: float
) -> list[SyncBlock]:
    blocks: list[SyncBlock] = []
    cursor = chunk_start
    current: list[TimedSegment] = []
    for segment in segments:
        current.append(segment)
        if segment.end - cursor >= target_seconds:
            blocks.append(
                SyncBlock(
                    index=0,
                    source_start=cursor,
                    source_end=segment.end,
                    text=" ".join(item.text for item in current).strip(),
                )
            )
            cursor = segment.end
            current = []

    if current:
        blocks.append(
            SyncBlock(
                index=0,
                source_start=cursor,
                source_end=chunk_end,
                text=" ".join(item.text for item in current).strip(),
            )
        )
    elif blocks:
        blocks[-1].source_end = chunk_end

    if len(blocks) > 1 and blocks[-1].source_end - blocks[-1].source_start < 25.0:
        tail = blocks.pop()
        blocks[-1].source_end = tail.source_end
        blocks[-1].text = f"{blocks[-1].text} {tail.text}".strip()
    return blocks


def build_blocks(
    timed_chunks: list[tuple[float, float, list[TimedSegment]]], target_seconds: float
) -> list[SyncBlock]:
    blocks: list[SyncBlock] = []
    for start, end, segments in timed_chunks:
        blocks.extend(_group_chunk(segments, start, end, target_seconds))
    for index, block in enumerate(blocks, start=1):
        block.index = index
    return blocks


def _synthesize_one(block: SyncBlock, voice_dir: Path, settings: Settings) -> Path:
    output = voice_dir / f"block-{block.index:04d}.mp3"
    if output.exists() and output.stat().st_size > 1024:
        return output
    with requests.Session() as session:
        audio = _fish_request(block.text, settings, session)
    temporary = output.with_suffix(".mp3.part")
    temporary.write_bytes(audio)
    temporary.replace(output)
    return output


def synthesize_blocks(
    blocks: list[SyncBlock], sync_dir: Path, settings: Settings, ffprobe: str, workers: int
) -> None:
    voice_dir = sync_dir / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        block
        for block in blocks
        if not (voice_dir / f"block-{block.index:04d}.mp3").exists()
        or (voice_dir / f"block-{block.index:04d}.mp3").stat().st_size <= 1024
    ]
    if pending:
        LOGGER.info("Generando %d bloques de voz con %d workers", len(pending), workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_synthesize_one, block, voice_dir, settings): block
                for block in pending
            }
            completed = 0
            for future in as_completed(futures):
                block = futures[future]
                try:
                    future.result()
                except Exception as error:
                    raise ApiError(
                        f"Fish Audio fallo en el bloque {block.index}: {error}"
                    ) from error
                completed += 1
                LOGGER.info("Voz sincronizada %d/%d", completed, len(pending))
    else:
        LOGGER.info("Reutilizando todos los bloques de voz")

    for block in blocks:
        path = voice_dir / f"block-{block.index:04d}.mp3"
        block.audio_path = str(path)
        block.audio_duration = probe_duration(path, ffprobe)


def _concat_narration(blocks: list[SyncBlock], sync_dir: Path, ffmpeg: str) -> Path:
    concat_file = sync_dir / "voice" / "concat.txt"
    lines = []
    for block in blocks:
        escaped = str(Path(block.audio_path).resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    narration = sync_dir / "narration-synced.mp3"
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_file,
            "-c:a",
            "copy",
            narration,
        ]
    )
    return narration


def _block_filter(
    block: SyncBlock,
    low_ratio: float = 1.0 / 1.15,
    high_ratio: float = 1.0 / 0.90,
) -> list[str]:
    start = block.visual_start
    end = block.visual_end
    visual_duration = end - start
    ratio = block.audio_duration / visual_duration
    output = f"vb{block.index:04d}"

    if low_ratio <= ratio <= high_ratio:
        block.mode = "speed"
        block.speed = 1.0 / ratio
        return [
            f"[0:v:0]trim=start={start:.6f}:end={end:.6f},"
            f"setpts={ratio:.10f}*(PTS-STARTPTS)[{output}]"
        ]

    if ratio < low_ratio:
        desired_input = block.audio_duration / low_ratio
        keep_duration = desired_input / 4.0
        start_span = max(0.0, visual_duration - keep_duration)
        labels: list[str] = []
        lines: list[str] = []
        for part in range(4):
            part_start = start + start_span * part / 3.0
            part_end = min(end, part_start + keep_duration)
            label = f"vb{block.index:04d}p{part}"
            labels.append(f"[{label}]")
            lines.append(
                f"[0:v:0]trim=start={part_start:.6f}:end={part_end:.6f},"
                f"setpts=PTS-STARTPTS[{label}]"
            )
        lines.append(
            "".join(labels)
            + f"concat=n=4:v=1:a=0,setpts={low_ratio:.10f}*PTS[{output}]"
        )
        block.mode = "trim"
        block.speed = 1.0 / low_ratio
        block.removed_seconds = max(0.0, visual_duration - desired_input)
        return lines

    slowed_duration = visual_duration * high_ratio
    extension = max(0.0, block.audio_duration - slowed_duration)
    repeat_input = min(visual_duration, extension / high_ratio)
    repeat_start = max(start, end - repeat_input)
    repeated_duration = repeat_input * high_ratio
    remaining = max(0.0, extension - repeated_duration)
    main = f"vb{block.index:04d}main"
    repeat = f"vb{block.index:04d}repeat"
    block.mode = "extend"
    block.speed = 1.0 / high_ratio
    block.extended_seconds = extension
    tail = f"[{main}][{repeat}]concat=n=2:v=1:a=0"
    if remaining:
        tail += f",tpad=stop_mode=clone:stop_duration={remaining:.6f}"
    tail += f"[{output}]"
    return [
        f"[0:v:0]trim=start={start:.6f}:end={end:.6f},"
        f"setpts={high_ratio:.10f}*(PTS-STARTPTS)[{main}]",
        f"[0:v:0]trim=start={repeat_start:.6f}:end={end:.6f},"
        f"setpts={high_ratio:.10f}*(PTS-STARTPTS)[{repeat}]",
        tail,
    ]


def _render_synced(
    base_video: Path,
    narration: Path,
    output: Path,
    blocks: list[SyncBlock],
    source_duration: float,
    ffmpeg: str,
    ffprobe: str,
    tolerance: float,
) -> tuple[float, float]:
    base_duration = probe_duration(base_video, ffprobe)
    visual_ratio = base_duration / source_duration
    lines: list[str] = []
    labels: list[str] = []
    for block in blocks:
        block.visual_start = block.source_start * visual_ratio
        block.visual_end = min(base_duration, block.source_end * visual_ratio)
        lines.extend(_block_filter(block))
        labels.append(f"[vb{block.index:04d}]")
    lines.append(
        "".join(labels)
        + f"concat=n={len(labels)}:v=1:a=0,fps=30,format=yuv420p[vout]"
    )

    filter_script = output.with_suffix(".filter.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    filter_script.write_text(";\n".join(lines) + "\n", encoding="utf-8")
    narration_duration = probe_duration(narration, ffprobe)
    encoder_args = _video_encoder_args(ffmpeg)
    run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-i",
            base_video,
            "-i",
            narration,
            "-filter_complex_script",
            filter_script,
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
            f"{narration_duration:.6f}",
            "-movflags",
            "+faststart",
            output,
        ]
    )
    final_duration = probe_duration(output, ffprobe)
    difference = abs(final_duration - narration_duration)
    if difference > tolerance:
        raise ExternalToolError(
            f"La version sincronizada difiere {difference:.3f}s de la narracion"
        )
    return narration_duration, final_duration


def synchronize_job(
    job_dir: Path,
    settings: Settings,
    *,
    target_seconds: float = 60.0,
    workers: int = 3,
) -> Path:
    settings.validate(thumbnails=False, upload=False)
    ffmpeg, ffprobe = require_media_tools(settings)
    ensure_free_space(settings.output_dir, settings.minimum_free_space_gb)
    job_dir = job_dir.expanduser().resolve()
    source_video = _source_video_for_job(job_dir)
    base_video = job_dir / "video" / "final.mp4"
    chunks = sorted((job_dir / "audio" / "source_chunks").glob("audio-*.flac"))
    if not source_video or not base_video.is_file() or not chunks:
        raise ConfigurationError("El trabajo no contiene fuente, video base y fragmentos de audio")

    sync_dir = job_dir / "sync"
    sync_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("1/4 Obteniendo traduccion con timestamps")
    timed_chunks, source_duration = _timed_chunks(
        chunks, sync_dir, settings, ffmpeg, ffprobe
    )
    blocks = build_blocks(timed_chunks, target_seconds)
    LOGGER.info("Se crearon %d bloques de sincronizacion", len(blocks))

    LOGGER.info("2/4 Generando narracion por bloque")
    synthesize_blocks(blocks, sync_dir, settings, ffprobe, max(1, workers))
    narration = _concat_narration(blocks, sync_dir, ffmpeg)

    LOGGER.info("3/4 Recortando, extendiendo y renderizando bloques")
    output = job_dir / "video" / "final-synced.mp4"
    temporary_output = output.with_name("final-synced.part.mp4")
    narration_duration, final_duration = _render_synced(
        base_video,
        narration,
        temporary_output,
        blocks,
        source_duration,
        ffmpeg,
        ffprobe,
        settings.sync_tolerance_seconds,
    )
    temporary_output.replace(output)
    counts = {
        mode: sum(block.mode == mode for block in blocks)
        for mode in ("speed", "trim", "extend")
    }
    manifest = {
        "status": "complete",
        "base_video": str(base_video),
        "output": str(output),
        "target_block_seconds": target_seconds,
        "block_count": len(blocks),
        "adjustments": counts,
        "removed_visual_seconds": round(sum(b.removed_seconds for b in blocks), 3),
        "extended_visual_seconds": round(sum(b.extended_seconds for b in blocks), 3),
        "narration_duration_seconds": round(narration_duration, 3),
        "final_duration_seconds": round(final_duration, 3),
        "blocks": [asdict(block) for block in blocks],
    }
    write_json(sync_dir / "manifest.json", manifest)
    LOGGER.info("4/4 Version sincronizada terminada: %s", output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resumen2-sync",
        description="Sincroniza semanticamente narracion e imagenes de un trabajo existente.",
    )
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--target-seconds", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=3)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        output = synchronize_job(
            args.job_dir,
            Settings.load(),
            target_seconds=max(30.0, min(args.target_seconds, 90.0)),
            workers=max(1, min(args.workers, 6)),
        )
    except (ApiError, ConfigurationError, ExternalToolError, OSError, ValueError) as error:
        LOGGER.error("%s", error)
        return 1
    print(f"Video sincronizado: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
