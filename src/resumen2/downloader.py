from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .errors import ExternalToolError
from .utils import is_url

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AcquiredSource:
    path: Path
    title: str
    webpage_url: str = ""


def acquire(source: str, job_dir: Path, settings: Settings) -> AcquiredSource:
    target_dir = job_dir / "source"
    target_dir.mkdir(parents=True, exist_ok=True)

    if not is_url(source):
        original = Path(source).expanduser().resolve()
        if not original.is_file():
            raise ExternalToolError(f"No existe el video de entrada: {original}")
        destination = target_dir / f"video{original.suffix.lower() or '.mp4'}"
        if original != destination:
            shutil.copy2(original, destination)
        return AcquiredSource(path=destination, title=original.stem)

    try:
        import yt_dlp
    except ImportError as error:
        raise ExternalToolError(
            "Falta yt-dlp. Instala el proyecto con: python3 -m pip install -e ."
        ) from error

    environment_path = os.environ.get("PATH", "")
    deno_path = settings.executable("deno")
    node_path = shutil.which("node")
    if deno_path:
        deno_dir = Path(deno_path).parent
        os.environ["PATH"] = f"{deno_dir}{os.pathsep}{environment_path}"

    output_template = str(target_dir / "video.%(ext)s")
    options = {
        "format": "bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": output_template,
        "noplaylist": True,
        "continuedl": True,
        "retries": 10,
        "fragment_retries": 10,
    }
    ffmpeg_path = settings.executable("ffmpeg")
    if ffmpeg_path:
        options["ffmpeg_location"] = str(Path(ffmpeg_path).parent)
    if deno_path:
        options["js_runtimes"] = {"deno": {"path": deno_path}}
    elif node_path:
        options["js_runtimes"] = {"node": {"path": node_path}}

    try:
        with yt_dlp.YoutubeDL(options) as client:
            info = client.extract_info(source, download=True)
    except Exception as error:
        raise ExternalToolError(f"No se pudo descargar el video: {error}") from error
    finally:
        os.environ["PATH"] = environment_path

    candidates = sorted(
        path
        for path in target_dir.glob("video.*")
        if path.is_file() and path.suffix not in {".part", ".ytdl", ".json"}
    )
    if not candidates:
        raise ExternalToolError("yt-dlp termino sin dejar un archivo de video")
    video = max(candidates, key=lambda path: path.stat().st_size)
    title = str(info.get("title") or video.stem)
    webpage_url = str(info.get("webpage_url") or source)
    LOGGER.info("Video descargado: %s", video)
    return AcquiredSource(path=video, title=title, webpage_url=webpage_url)
