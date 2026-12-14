"""Atomic output replacement helper."""

from __future__ import annotations

import os
import secrets
import stat
from typing import Callable

_TEMP_PREFIX = ".scanlayer-"
_TEMP_SUFFIX = ".tmp"


def atomic_write(path: str, writer: Callable[[str], None]) -> None:
    """Write via a same-directory temp file, then atomically replace path."""
    destination = os.path.realpath(path) if os.path.islink(path) else path
    parent = os.path.dirname(os.path.abspath(destination)) or os.curdir
    existing_mode = None
    if os.path.exists(destination):
        existing_mode = stat.S_IMODE(os.stat(destination).st_mode)

    tmp = None
    try:
        for _attempt in range(100):
            candidate = os.path.join(
                parent,
                f"{_TEMP_PREFIX}{secrets.token_hex(6)}{_TEMP_SUFFIX}",
            )
            try:
                fd = os.open(
                    candidate,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o666,
                )
            except FileExistsError:
                continue
            tmp = candidate
            os.close(fd)
            break
        else:
            raise OSError(f"Could not create a unique temp file in {parent}")

        writer(tmp)
        if existing_mode is not None:
            os.chmod(tmp, existing_mode)
        os.replace(tmp, destination)
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            except PermissionError:
                try:
                    os.chmod(tmp, stat.S_IWRITE)
                    os.unlink(tmp)
                except OSError:
                    pass
            except OSError:
                pass
