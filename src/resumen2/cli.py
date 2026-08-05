from __future__ import annotations

import argparse
import importlib.util
import logging
import shutil
import sys
from pathlib import Path

from .automation import AutomationOptions, preflight_automation, run_automatic_pipeline
from .config import Settings
from .errors import Resumen2Error
from .minimax import MiniMaxModelQuota, fetch_token_plan_status
from .pipeline import PipelineOptions, run_pipeline
from .sheets import GoogleSheetQueue, list_channel_videos, run_sheet_batch
from .thumbnail import regenerate_job_thumbnails
from .youtube import update_job_title, upload_job


def _percent_box(value: str) -> tuple[int, int, int, int]:
    try:
        parts = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Usa cuatro porcentajes: izquierda,arriba,derecha,abajo"
        ) from error
    if (
        len(parts) != 4
        or any(item < 0 or item > 100 for item in parts)
        or parts[2] - parts[0] < 15
        or parts[3] - parts[1] < 20
    ):
        raise argparse.ArgumentTypeError(
            "El recorte debe usar cuatro porcentajes validos: izquierda,arriba,derecha,abajo"
        )
    return parts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resumen2",
        description="Traduce, relata, edita y publica videos de resumen.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Ejecutar el pipeline completo")
    run_parser.add_argument("source", help="Ruta de video local o URL compatible con yt-dlp")
    run_parser.add_argument(
        "--mode",
        choices=("translate", "transcribe"),
        default="translate",
        help="translate produce narracion en ingles; transcribe conserva el idioma",
    )
    run_parser.add_argument(
        "--language",
        help="Codigo ISO-639-1 del audio, util en modo transcribe (por ejemplo es o en)",
    )
    run_parser.add_argument("--upload", action="store_true", help="Publicar al terminar")
    run_parser.add_argument(
        "--no-thumbnail", action="store_true", help="No componer ni revisar miniaturas"
    )
    run_parser.add_argument(
        "--resume",
        type=Path,
        metavar="JOB_DIR",
        help="Reutilizar fragmentos de una ejecucion anterior",
    )
    run_parser.add_argument("-v", "--verbose", action="store_true")

    auto_parser = subparsers.add_parser(
        "auto",
        help="Ejecutar descarga, edicion, sincronizacion y publicacion de punta a punta",
    )
    auto_parser.add_argument("source", help="Ruta de video local o URL compatible con yt-dlp")
    auto_parser.add_argument(
        "--visibility",
        choices=("private", "unlisted", "public"),
        default="private",
        help="Visibilidad final; la carga inicial siempre se realiza como private",
    )
    auto_parser.add_argument(
        "--mode",
        choices=("translate", "transcribe"),
        default="translate",
        help="translate produce narracion en ingles; transcribe conserva el idioma",
    )
    auto_parser.add_argument(
        "--language",
        help="Codigo ISO-639-1 del audio en modo transcribe",
    )
    auto_parser.add_argument(
        "--resume",
        type=Path,
        metavar="JOB_DIR",
        help="Reanudar el mismo trabajo sin repetir etapas terminadas",
    )
    auto_parser.add_argument(
        "--target-seconds",
        type=float,
        default=60.0,
        help="Duracion objetivo de los bloques de sincronizacion (30-90)",
    )
    auto_parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Bloques de voz simultaneos (1-6)",
    )
    auto_parser.add_argument(
        "--processing-timeout",
        type=int,
        default=1800,
        metavar="SECONDS",
        help="Tiempo maximo para que YouTube procese la carga",
    )
    auto_parser.add_argument(
        "--link-timeout",
        type=int,
        default=120,
        metavar="SECONDS",
        help="Tiempo maximo para verificar el enlace final",
    )
    auto_parser.add_argument(
        "--no-thumbnail",
        action="store_true",
        help="Omitir generacion y aplicacion de miniatura",
    )
    auto_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validar disco, credenciales y dependencias sin consumir APIs",
    )
    auto_parser.add_argument("-v", "--verbose", action="store_true")

    sheet_parser = subparsers.add_parser(
        "sheet-auto",
        help="Procesar URLs pendientes desde una hoja de Google Sheets",
    )
    sheet_parser.add_argument(
        "--spreadsheet-id",
        help="ID o URL de la hoja; por defecto GOOGLE_SHEETS_SPREADSHEET_ID",
    )
    sheet_parser.add_argument(
        "--worksheet",
        help="Nombre de la pestaña; por defecto GOOGLE_SHEETS_WORKSHEET",
    )
    sheet_parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Cantidad de filas por ejecucion; 0 procesa todas las pendientes",
    )
    sheet_parser.add_argument(
        "--visibility",
        choices=("private", "unlisted", "public"),
        default="private",
        help="Visibilidad final de cada video",
    )
    sheet_parser.add_argument(
        "--mode",
        choices=("translate", "transcribe"),
        default="translate",
        help="translate produce narracion en ingles; transcribe conserva el idioma",
    )
    sheet_parser.add_argument("--language", help="Idioma de la fuente en modo transcribe")
    sheet_parser.add_argument("--target-seconds", type=float, default=60.0)
    sheet_parser.add_argument("--workers", type=int, default=3)
    sheet_parser.add_argument("--processing-timeout", type=int, default=1800)
    sheet_parser.add_argument("--link-timeout", type=int, default=120)
    sheet_parser.add_argument(
        "--no-thumbnail",
        action="store_true",
        help="Omitir generacion y aplicacion de miniatura",
    )
    sheet_parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continuar con las siguientes filas despues de un fallo",
    )
    sheet_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Mostrar filas pendientes sin marcar ni procesar",
    )
    sheet_parser.add_argument("-v", "--verbose", action="store_true")

    import_channel_parser = subparsers.add_parser(
        "sheet-import-channel",
        help="Importar videos de un canal ordenados por visitas a Google Sheets",
    )
    import_channel_parser.add_argument("channel_url", help="URL del canal o de su pestaña /videos")
    import_channel_parser.add_argument(
        "--spreadsheet-id",
        help="ID o URL de la hoja; por defecto GOOGLE_SHEETS_SPREADSHEET_ID",
    )
    import_channel_parser.add_argument(
        "--worksheet",
        help="Nombre de la pestaña; por defecto GOOGLE_SHEETS_WORKSHEET",
    )
    import_channel_parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cantidad de videos mas vistos; 0 importa todos",
    )
    import_channel_parser.add_argument("-v", "--verbose", action="store_true")

    doctor = subparsers.add_parser("doctor", help="Revisar dependencias y configuracion")
    doctor.add_argument("-v", "--verbose", action="store_true")
    setup_tools = subparsers.add_parser(
        "setup-tools", help="Descargar FFmpeg/ffprobe locales si no existen en el sistema"
    )
    setup_tools.add_argument("-v", "--verbose", action="store_true")
    minimax_status = subparsers.add_parser(
        "minimax-status",
        help="Consultar la cuota Token Plan sin generar contenido",
    )
    minimax_status.add_argument("-v", "--verbose", action="store_true")
    thumbnails_parser = subparsers.add_parser(
        "thumbnails",
        help="Regenerar tres miniaturas para revision sin cambiar YouTube",
    )
    thumbnails_parser.add_argument("job_dir", type=Path)
    thumbnails_parser.add_argument(
        "--frame-count",
        type=int,
        help="Cantidad de fotogramas estrategicos; usa THUMBNAIL_FRAME_COUNT por defecto",
    )
    thumbnails_parser.add_argument(
        "--boy-frame",
        type=int,
        help="Forzar el fotograma numerado del protagonista masculino",
    )
    thumbnails_parser.add_argument(
        "--girl-frame",
        type=int,
        help="Forzar el fotograma numerado de la protagonista femenina",
    )
    thumbnails_parser.add_argument(
        "--background-frame",
        type=int,
        help="Forzar el fotograma numerado usado como fondo",
    )
    thumbnails_parser.add_argument(
        "--boy-box",
        type=_percent_box,
        metavar="L,T,R,B",
        help="Recorte porcentual opcional del chico",
    )
    thumbnails_parser.add_argument(
        "--girl-box",
        type=_percent_box,
        metavar="L,T,R,B",
        help="Recorte porcentual opcional de la chica",
    )
    thumbnails_parser.add_argument(
        "--text",
        help="Texto principal corto, por ejemplo LEVEL F",
    )
    thumbnails_parser.add_argument(
        "--alternate-text",
        help="Texto alternativo para comparar, por ejemplo WEAK?",
    )
    thumbnails_parser.add_argument("-v", "--verbose", action="store_true")
    upload_parser = subparsers.add_parser(
        "upload",
        help="Subir un trabajo terminado sin duplicarlo",
    )
    upload_parser.add_argument("job_dir", type=Path)
    upload_parser.add_argument(
        "--retry-thumbnail",
        action="store_true",
        help="Reintentar solamente la miniatura de un video ya registrado",
    )
    upload_parser.add_argument(
        "--title",
        help="Cambiar el titulo local y, si ya existe, tambien en YouTube",
    )
    upload_parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _doctor(settings: Settings) -> int:
    checks: list[tuple[str, bool, str]] = []
    checks.append(("Archivo .env", (settings.root / ".env").exists(), str(settings.root / ".env")))
    for tool in ("ffmpeg", "ffprobe"):
        value = settings.executable(tool)
        checks.append((tool, bool(value), value or "no encontrado"))
    deno = settings.executable("deno")
    node = shutil.which("node")
    checks.append(
        (
            "Runtime JS (solo URLs)",
            bool(deno or node),
            deno or node or "no encontrado; opcional para archivos locales",
        )
    )
    output_parent = settings.output_dir if settings.output_dir.exists() else settings.root
    free_gb = shutil.disk_usage(output_parent).free / (1024**3)
    space_label = f"Espacio libre ({settings.minimum_free_space_gb:g} GB)"
    checks.append(
        (
            space_label,
            free_gb >= settings.minimum_free_space_gb,
            f"{free_gb:.1f} GB disponibles",
        )
    )

    for module, label in (
        ("groq", "SDK Groq"),
        ("openai", "SDK OpenAI"),
        ("PIL", "Pillow"),
        ("rembg", "Recorte anime"),
        ("yt_dlp", "yt-dlp"),
        ("googleapiclient", "Google API"),
    ):
        checks.append((label, importlib.util.find_spec(module) is not None, module))

    for label, present in (
        ("GROQ_API_KEY", bool(settings.groq_api_key)),
        ("FISH_AUDIO_API_KEY", bool(settings.fish_audio_api_key)),
        ("FISH_AUDIO_VOICE_ID", bool(settings.fish_audio_voice_id)),
        ("OPENAI_API_KEY", bool(settings.openai_api_key)),
    ):
        checks.append((label, present, "configurada" if present else "ausente"))

    width = max(len(label) for label, _, _ in checks)
    for label, success, details in checks:
        print(f"{'OK' if success else '--':>2}  {label:<{width}}  {details}")

    required = {
        "Archivo .env",
        "ffmpeg",
        "ffprobe",
        "SDK Groq",
        "SDK OpenAI",
        "Pillow",
        "Recorte anime",
        "yt-dlp",
        space_label,
    }
    failures = [label for label, success, _ in checks if label in required and not success]
    if failures:
        print("\nFaltan requisitos: " + ", ".join(failures))
        return 1
    print("\nEl entorno base esta listo.")
    return 0


def _quota_label(quota: MiniMaxModelQuota | None) -> str:
    if not quota:
        return "no informado por MiniMax"
    if not quota.included:
        return "no incluido en este plan"
    return (
        "disponible; "
        f"{quota.interval_remaining_percent}% del intervalo y "
        f"{quota.weekly_remaining_percent}% semanal restante"
    )


def _minimax_status(settings: Settings) -> int:
    status = fetch_token_plan_status(settings)
    print("MiniMax Token Plan: clave valida")
    print(f"Texto (general): {_quota_label(status.model('general'))}")
    print(f"Video (Hailuo):  {_quota_label(status.model('video'))}")
    if settings.minimax_video_enabled:
        print(
            "Generacion automatica: habilitada con limite de "
            f"{settings.minimax_max_video_clips_per_job} clip(s) por trabajo"
        )
    else:
        print("Generacion automatica: desactivada (limite predeterminado: 0 clips)")
    return 0


def _setup_tools() -> int:
    try:
        from static_ffmpeg.run import get_or_fetch_platform_executables_else_raise

        ffmpeg, ffprobe = get_or_fetch_platform_executables_else_raise()
    except Exception as error:
        logging.error("No se pudieron instalar FFmpeg/ffprobe locales: %s", error)
        return 1
    print(f"FFmpeg: {ffmpeg}")
    print(f"ffprobe: {ffprobe}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in {
        "run",
        "auto",
        "sheet-auto",
        "sheet-import-channel",
        "doctor",
        "setup-tools",
        "minimax-status",
        "thumbnails",
        "upload",
        "-h",
        "--help",
    }:
        argv.insert(0, "run")
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Los SDK de Groq/OpenAI incluyen el cuerpo binario multipart en DEBUG. Mantenerlos
    # en WARNING evita imprimir megabytes de audio o imagen incluso cuando nuestro CLI
    # se ejecuta con -v.
    for noisy_logger in ("groq", "openai", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    settings = Settings.load()

    if args.command == "sheet-import-channel":
        if args.limit < 0:
            logging.error("--limit no puede ser negativo")
            return 1
        try:
            videos = list_channel_videos(
                args.channel_url,
                limit=None if args.limit == 0 else args.limit,
            )
            queue = GoogleSheetQueue.from_settings(
                settings,
                spreadsheet_id_value=args.spreadsheet_id,
                worksheet=args.worksheet,
            )
            added = queue.append_urls([video.url for video in videos])
        except Exception as error:
            logging.error("%s", error)
            return 1
        print(f"Videos ordenados: {len(videos)}")
        print(f"URLs nuevas agregadas como pending: {added}")
        return 0

    if args.command == "sheet-auto":
        try:
            report = run_sheet_batch(
                settings,
                spreadsheet_id_value=args.spreadsheet_id,
                worksheet=args.worksheet,
                limit=args.limit,
                visibility=args.visibility,
                thumbnails=not args.no_thumbnail,
                speech_mode=args.mode,
                source_language=args.language,
                target_seconds=args.target_seconds,
                workers=args.workers,
                processing_timeout_seconds=args.processing_timeout,
                link_timeout_seconds=args.link_timeout,
                continue_on_error=args.continue_on_error,
                dry_run=args.dry_run,
            )
        except Exception as error:
            logging.error("%s", error)
            return 1
        print(
            "\nGoogle Sheets: "
            f"seleccionadas={report.selected}, completadas={report.completed}, "
            f"fallidas={report.failed}, omitidas={report.skipped}"
        )
        return 1 if report.failed else 0

    if args.command == "auto":
        options = AutomationOptions(
            source=args.source,
            visibility=args.visibility,
            thumbnails=not args.no_thumbnail,
            speech_mode=args.mode,
            source_language=args.language,
            resume_dir=args.resume,
            target_seconds=args.target_seconds,
            workers=args.workers,
            processing_timeout_seconds=args.processing_timeout,
            link_timeout_seconds=args.link_timeout,
        )
        try:
            if args.dry_run:
                report = preflight_automation(options, settings)
                print("Preflight automatico: OK")
                print(f"Salida: {report.output_dir}")
                print(f"FFmpeg: {report.ffmpeg}")
                print(f"FFprobe: {report.ffprobe}")
                if report.external_volume:
                    print(f"Disco externo: {report.external_volume}")
                if report.javascript_runtime:
                    print(f"Runtime JS: {report.javascript_runtime}")
                return 0
            result = run_automatic_pipeline(options, settings)
        except (Resumen2Error, OSError, ValueError) as error:
            logging.error("%s", error)
            return 1
        print(f"\nVideo: {result.video}")
        if result.thumbnail:
            print(f"Miniatura: {result.thumbnail}")
        print(f"Titulo: {result.metadata.title}")
        print(f"YouTube: {result.youtube_url}")
        print(f"Visibilidad: {result.visibility}")
        print(f"Procesamiento: {result.processing_status}")
        print(f"Enlace verificado: {'si' if result.link_verified else 'no'}")
        print(f"Trabajo: {result.job_dir}")
        return 0

    if args.command == "doctor":
        return _doctor(settings)
    if args.command == "setup-tools":
        return _setup_tools()
    if args.command == "minimax-status":
        try:
            return _minimax_status(settings)
        except Resumen2Error as error:
            logging.error("%s", error)
            return 1
    if args.command == "thumbnails":
        try:
            result = regenerate_job_thumbnails(
                args.job_dir,
                settings,
                frame_count=args.frame_count,
                hero_frame=args.boy_frame,
                secondary_frame=args.girl_frame,
                background_frame=args.background_frame,
                hero_box=args.boy_box,
                secondary_box=args.girl_box,
                primary_text=args.text,
                alternate_text=args.alternate_text,
            )
        except (Resumen2Error, OSError, ValueError) as error:
            logging.error("%s", error)
            return 1
        print(f"Revision: {result.review_sheet}")
        print(f"Recomendada: {result.recommended}")
        for index, path in enumerate(result.variants, start=1):
            print(f"Variante {index}: {path}")
        print("YouTube no fue modificado.")
        return 0
    if args.command == "upload":
        try:
            if args.title:
                update_job_title(args.job_dir, args.title, settings)
            video_id = upload_job(
                args.job_dir,
                settings,
                retry_thumbnail=args.retry_thumbnail,
            )
        except Resumen2Error as error:
            logging.error("%s", error)
            return 1
        print(f"YouTube: https://youtu.be/{video_id}")
        return 0

    try:
        result = run_pipeline(
            PipelineOptions(
                source=args.source,
                upload=args.upload,
                thumbnails=not args.no_thumbnail,
                speech_mode=args.mode,
                source_language=args.language,
                resume_dir=args.resume,
            ),
            settings,
        )
    except (Resumen2Error, OSError, ValueError) as error:
        logging.error("%s", error)
        return 1

    print(f"\nVideo: {result.video}")
    if result.thumbnail:
        print(f"Miniatura: {result.thumbnail}")
    print(f"Titulo: {result.metadata.title}")
    if result.youtube_id:
        print(f"YouTube: https://youtu.be/{result.youtube_id}")
    print(f"Trabajo: {result.job_dir}")
    return 0
