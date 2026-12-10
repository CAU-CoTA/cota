"""Copy test ZIPs to a local folder once and reuse the copies across evaluations."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zipfile import is_zipfile


def local_zip(filename, cache):
    requested = Path(filename).expanduser()
    if not cache:
        return requested

    from hgtraining.file_lock import locked

    source = requested.resolve()
    info = source.stat()
    version = json.dumps([str(source), info.st_size, info.st_mtime_ns]).encode()
    folder = Path(cache).expanduser() / sha256(version).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / requested.name
    with locked(folder / ".copy.lock"):
        if destination.is_file() and destination.stat().st_size == info.st_size and is_zipfile(destination):
            print(f"평가 ZIP 로컬 재사용: {destination}", flush=True)
            return destination
        print(f"평가 ZIP 로컬 복사: {requested} → {destination}", flush=True)
        partial = folder / ".copy.part"
        try:
            shutil.copyfile(source, partial)
            after = source.stat()
            if (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                raise OSError(f"Source ZIP changed during copy: {source}")
            if partial.stat().st_size != info.st_size or not is_zipfile(partial):
                raise OSError(f"Incomplete or invalid evaluation ZIP: {source}")
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
    return destination


def local_settings(settings, folder):
    cache = settings.get("local_cache")
    inputs = [dict(item, zip=str(local_zip(item["zip"], cache))) for item in settings["inputs"]]
    path = folder / "_local_evaluation.json"
    path.write_text(json.dumps(dict(settings, inputs=inputs)), encoding="utf-8")
    return path
