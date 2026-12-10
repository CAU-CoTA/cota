"""Copy a dataset ZIP to a local folder once, before starting the detector."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import time
from zipfile import is_zipfile


@contextmanager
def exclusive(path):
    """Hold an exclusive lock on path until the block exits."""
    with path.open("a+b") as handle:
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


def stage_zip(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    origin = destination.with_suffix(".zip.source")
    # Two runs sharing this folder copy the ZIP one at a time.
    with exclusive(destination.with_suffix(".zip.lock")):
        previous_source = origin.read_text(encoding="utf-8") if origin.is_file() else ""
        if destination.is_file():
            if previous_source and previous_source != str(source):
                raise ValueError(f"{destination} holds {previous_source}. Select another local ZIP path for {source}.")
            if not is_zipfile(destination):
                raise ValueError(f"Invalid local ZIP: {destination}")
            print(f"로컬 ZIP 사용: {destination}", flush=True)
        else:
            size = source.stat().st_size
            print(f"ZIP 복사 중: {size / 1e9:.1f} GB → {destination}", flush=True)
            partial = destination.with_suffix(".zip.part")
            try:
                shutil.copyfile(source, partial)
                if partial.stat().st_size != size or not is_zipfile(partial):
                    raise OSError(f"Incomplete ZIP copy: {partial}")
                partial.replace(destination)
            finally:
                partial.unlink(missing_ok=True)
            print(f"복사 완료: {destination}", flush=True)
        if previous_source != str(source):
            origin.write_text(str(source), encoding="utf-8")
    return destination
