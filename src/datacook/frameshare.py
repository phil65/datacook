"""Hand a frame to another process on this machine through shared memory (Qt-free).

`FrameShare.dump()` writes the frame's buffers once into a file in `/dev/shm` (elsewhere, or
if memory is short: the temp directory); `load()` in the other process maps that file instead
of reading it, so opening a large frame takes milliseconds and no extra memory.

- **Exact:** pickle protocol 5 with out-of-band buffers, so every dtype, the index and
  object columns arrive as they were (an Arrow file would change some of them).
- **Independent:** the mapping is private (`ACCESS_COPY`). The other process may write to
  the frame; the system copies only the touched pages, the sender never sees them.
- **Short-lived:** `load()` deletes the file once it is mapped. The memory stays until the
  loading process drops the frame (Windows cannot delete a mapped file: `close()` does it).

`load()` unpickles: only for files this application wrote (they are in a directory only the
user can access).
"""

import contextlib
import errno
import mmap
import os
import pathlib
import pickle
import shutil
import struct
import tempfile
import threading
from typing import TYPE_CHECKING
import uuid

lazy import psutil


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.engine.frames import Frame


SHM = pathlib.Path("/dev/shm")
ALIGNMENT = 64
"""Arrow's recommended buffer alignment."""
_TRAILER = struct.Struct("<QQ")
"""Offset and size of the index `(pickle stream, [(offset, size), …])` at the file's end."""

_CLOSED = "the frame share is closed"


class FrameShare:
    """The shared files of one receiver.

    One table at a time: `dump()` (any thread) deletes what earlier calls wrote, so the
    receiver must have loaded or given up on the last one. `close()` may run during a
    `dump()`, which then fails and leaves nothing behind.
    """

    def __init__(self, roots: Sequence[pathlib.Path] | None = None) -> None:
        """`roots`: directories to try in this order (default: shared memory, temp dir)."""
        if roots is None:
            roots = (SHM, pathlib.Path(tempfile.gettempdir()))
        self.roots = tuple(roots)
        self._dirs: dict[pathlib.Path, pathlib.Path] = {}
        self._closed = False
        self._lock = threading.Lock()
        """Guards `_dirs` and `_closed` (not held while writing)."""

    def dump(self, frame: Frame) -> pathlib.Path:
        """Write `frame` to a new shared file for one `load()`."""
        with self._lock:
            old = [path for directory in self._dirs.values() for path in directory.iterdir()]
        for path in old:  # Windows: `load()` could not delete them while they were mapped
            discard(path)
        buffers: list[pickle.PickleBuffer] = []
        stream = pickle.dumps(frame, protocol=5, buffer_callback=buffers.append)
        views = [b.raw() for b in buffers]
        size = len(stream) + sum(v.nbytes + ALIGNMENT for v in views)
        path = self._directory(size) / f"{uuid.uuid4().hex}.frame"
        try:
            with path.open("xb") as file:
                spans = []
                for view in views:
                    file.seek(-file.tell() % ALIGNMENT, os.SEEK_CUR)
                    spans.append((file.tell(), view.nbytes))
                    file.write(view)
                start = file.tell()
                index = pickle.dumps((stream, spans), protocol=5)
                file.write(index)
                file.write(_TRAILER.pack(start, len(index)))
        except BaseException:
            discard(path)
            raise
        with self._lock:
            closed = self._closed
        if closed:  # `close()` may have missed the file
            shutil.rmtree(path.parent, ignore_errors=True)
            raise RuntimeError(_CLOSED)
        return path

    def close(self) -> None:
        """Delete every file that is still there."""
        with self._lock:
            self._closed = True
            directories = [*self._dirs.values()]
            self._dirs.clear()
        for directory in directories:
            shutil.rmtree(directory, ignore_errors=True)

    def _directory(self, size: int) -> pathlib.Path:
        for root in self.roots:
            if not (root.is_dir() and os.access(root, os.W_OK)):
                continue
            free = shutil.disk_usage(root).free
            if root == SHM:  # its size limit says nothing about what is free right now
                free = min(free, psutil.virtual_memory().available)
            if free > size:
                with self._lock:
                    if self._closed:
                        raise RuntimeError(_CLOSED)
                    if root not in self._dirs:
                        self._dirs[root] = pathlib.Path(tempfile.mkdtemp("", "datacook-", root))
                    return self._dirs[root]
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


def load(path: str | os.PathLike[str]) -> Frame:
    """Map the frame written by `FrameShare.dump()` and delete the file."""
    with open(path, "rb") as file:  # noqa: PTH123 - runs in the console: no more than needed
        # the arrays keep the mapping alive, the file is not needed any more
        data = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY))
    start, size = _TRAILER.unpack(data[-_TRAILER.size :])
    stream, spans = pickle.loads(data[start : start + size])
    frame = pickle.loads(stream, buffers=[data[o : o + n] for o, n in spans])
    discard(path)
    return frame


def discard(path: str | os.PathLike[str]) -> None:
    """Delete a shared file if it is there (and not in use, on Windows)."""
    with contextlib.suppress(OSError):
        os.unlink(path)  # noqa: PTH108
