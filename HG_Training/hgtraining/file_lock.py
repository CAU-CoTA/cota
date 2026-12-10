"""Exclusive lock file shared by processes on one machine."""
from contextlib import contextmanager
import time


@contextmanager
def locked(path):
    with open(path, "a+b") as handle:
        try:
            import fcntl
        except ImportError:
            import msvcrt
            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield
