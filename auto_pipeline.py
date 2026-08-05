"""Ejecuta el flujo automatico completo sin requerir instalar el comando global."""

import site
import sys
from pathlib import Path

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from resumen2.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["auto", *sys.argv[1:]]))
