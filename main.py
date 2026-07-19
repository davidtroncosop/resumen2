"""Entrada compatible para ejecutar el proyecto sin instalarlo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from resumen2.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
