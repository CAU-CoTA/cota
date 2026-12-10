"""Read COCO annotations and RGB pages directly from the selected ZIP."""
from collections import defaultdict
from io import BytesIO
import json
import os
from pathlib import PurePosixPath
from zipfile import ZipFile

from datasets.publaynet import PageDataset
from training.experiment import resolve_path


class ZipMembers:
    def __init__(self, archive):
        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        self.names = set(names)
        if len(self.names) != len(names):
            raise ValueError(f"Duplicate ZIP member names in {archive.filename}")
        self.by_basename = defaultdict(list)
        for name in names:
            self.by_basename[PurePosixPath(name).name].append(name)

    def resolve(self, requested, directory=None):
        path = PurePosixPath(requested.replace("\\", "/"))
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid COCO member path: {requested!r}")
        name = path.as_posix()
        candidates = self.by_basename.get(path.name, ())
        if directory is not None:
            relative = path.relative_to(directory.name) if path.parts[0] == directory.name else path
            scoped = (directory / relative).as_posix()
            if scoped in self.names:
                return scoped
        if name in self.names:
            return name
        matches = [member for member in candidates if member.endswith("/" + name)]
        if len(matches) == 1:
            return matches[0]
        if directory is not None:
            suffix = "/" + (PurePosixPath(directory.name) / relative).as_posix()
            scoped_matches = [member for member in candidates if member.endswith(suffix)]
            if len(scoped_matches) == 1:
                return scoped_matches[0]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(f"Missing or ambiguous ZIP member {requested!r} ({len(candidates)} basename matches)")


class ZipImages:
    def __init__(self, filename):
        self.filename = filename
        self._handle = self._pid = None

    def __getstate__(self):
        return dict(self.__dict__, _handle=None, _pid=None)

    def open(self, filename):
        pid = os.getpid()
        if self._pid != pid:
            if self._handle is not None:
                self._handle.close()
            self._handle = ZipFile(self.filename)
            self._pid = pid
        return BytesIO(self._handle.read(filename))


def configure_data(experiment, split):
    config = experiment["data"]
    spec = config.get(split, {})
    filename = resolve_path(experiment, spec.get("path") or config["archive"])
    with ZipFile(filename) as archive:
        members = ZipMembers(archive)
        annotation = members.resolve(spec.get("annotations", f"COCO/{split}.json"))
        with archive.open(annotation) as stream:
            data = json.load(stream)
        parent = PurePosixPath(annotation).parent
        directory = (parent.parent if parent.name == "COCO" else parent) / split
        pages = [page for page in data["images"] if page.get("precedence", 0) == 0]
        if not pages:
            raise ValueError(f"Empty COCO split: {annotation}")
        if len(pages) != len(data["images"]):
            ids = {page["id"] for page in pages}
            data["annotations"] = [ann for ann in data["annotations"] if ann["image_id"] in ids]
            data["images"] = pages
        for page in pages:
            page["file_name"] = members.resolve(page["file_name"], directory)
    return PageDataset(data, ZipImages(filename), experiment, training=split == "train")
