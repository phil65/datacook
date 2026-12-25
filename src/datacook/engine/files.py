"""Writing files so that a failure leaves the old file as it was.

`replacing(path)` yields a path to write to; the finished file takes the place of `path`
only when the block ends without an exception. `write_text()` is the same for a text.
"""

import contextlib
import os
import pathlib
import shutil
import tempfile
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Generator


@contextlib.contextmanager
def replacing(path: str | pathlib.Path) -> Generator[pathlib.Path]:
    """A temporary path with the name of `path`; moved to `path` when the block succeeds.

    The name stays the same (in a temporary folder next to the target): writers take the
    format, the compression and the name inside a ZIP archive from it. A symbolic link stays
    one (its target is replaced), an existing file keeps its permissions. If the folder
    takes no new files, or the file has other names (hard links) or another owner, the
    finished file is copied into the old one instead of replacing it.

    Written directly, without a temporary file: what is not a regular file (a device, a
    pipe, a folder), files without write permission and folders that do not exist (the
    writer raises for both as it always did).
    """
    path = pathlib.Path(path)
    target = pathlib.Path(os.path.realpath(path))
    exists = target.exists()
    if not target.parent.is_dir() or (
        exists and not (target.is_file() and os.access(target, os.W_OK))
    ):
        yield path
        return
    try:
        folder = tempfile.mkdtemp(prefix=".datacook-", dir=target.parent)
    except OSError:  # no permission for new files, but maybe for this one
        folder = tempfile.mkdtemp(prefix="datacook-")
    try:
        temporary = pathlib.Path(folder, path.name)
        yield temporary
        if exists and _in_place(target):
            shutil.copyfile(temporary, target)
            return
        if exists:
            shutil.copymode(target, temporary)
        try:
            temporary.replace(target)
        except OSError:  # another file system, no permission in the folder
            shutil.copyfile(temporary, target)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _in_place(target: pathlib.Path) -> bool:
    """Whether a new file in place of `target` would lose its other names or its owner."""
    info = target.stat()
    uid = getattr(os, "geteuid", lambda: info.st_uid)()  # no owners on Windows
    return info.st_nlink > 1 or info.st_uid != uid


def write_text(path: str | pathlib.Path, text: str) -> None:
    """Write `text` as UTF-8 through `replacing()`."""
    with replacing(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
