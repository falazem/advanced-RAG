#!/usr/bin/env python3
"""Run a repo script on Windows, tolerating ``os.fsync`` on a read-only handle.

The artifact cache calls ``os.fsync`` on a file opened with ``open("rb")``. Linux
allows that; Windows raises ``OSError: [Errno 9] Bad file descriptor``. This
wrapper makes that one call a no-op on Windows and changes nothing else, so no
library code is touched.

Usage::

    python accenture-one/kavita/run_on_windows.py <script.py> [script args...]
"""

import errno
import os
import runpy
import sys

_real_fsync = os.fsync


def _fsync(fd: int) -> None:
    try:
        _real_fsync(fd)
    except OSError as exc:
        if exc.errno != errno.EBADF:
            raise


os.fsync = _fsync

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
