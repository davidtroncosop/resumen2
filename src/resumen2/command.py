from __future__ import annotations

import logging
import shlex
import subprocess
from collections.abc import Iterable
from pathlib import Path

from .errors import ExternalToolError

LOGGER = logging.getLogger(__name__)


def run(
    command: Iterable[str | Path],
    *,
    cwd: Path | None = None,
    capture: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    args = [str(item) for item in command]
    LOGGER.debug("$ %s", shlex.join(args))
    completed = subprocess.run(
        args,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        check=False,
    )
    if check and completed.returncode != 0:
        details = (completed.stderr or completed.stdout or "sin detalles").strip()
        if len(details) > 4000:
            details = details[-4000:]
        raise ExternalToolError(
            f"El comando termino con codigo {completed.returncode}: {shlex.join(args)}\n{details}"
        )
    return completed
