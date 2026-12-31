"""Reissue sealed numerical files with attribution while keeping their payload hashes."""
from hashlib import sha256
import json
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from enemy_vision.release_memory import HISTORY_SHA
from examples.replay import DATA_LICENSE, check_members, license_bytes, read_weights
from .versions import SEALED_WEIGHTS, WEIGHTS, digest, verify


def experience_files(path):
    """Only names from the pinned manifest ever reach the caller's output directory."""
    with ZipFile(path) as archive:
        if archive.getinfo("manifest.json").file_size > 65536:
            raise ValueError("Unexpected experience manifest")
        raw = archive.read("manifest.json")
        if sha256(raw).hexdigest() != HISTORY_SHA:
            raise ValueError("Wrong R3 experience snapshot")
        files = json.loads(raw)["files"]
        check_members(archive, ["manifest.json", *files], "Unexpected experience files")
        yield "manifest.json", raw
        for name, expected in sorted(files.items()):
            if archive.getinfo(name).file_size > 128 * 1024**2:
                raise ValueError("Unexpected size for " + name)
            data = archive.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Wrong R3 experience member {name}")
            yield name, data


def _write(destination, items, compression):
    with ZipFile(destination, "x") as archive:
        def include(name, data):
            entry = ZipInfo(name, (2026, 12, 31, 0, 0, 0))
            entry.create_system = 0
            archive.writestr(entry, data, compress_type=compression)
        include(DATA_LICENSE, license_bytes())
        for name, data in items:
            include(name, data)


def write_weights(source, destination):
    # Use stored members for this small ZIP. Its SHA-256 is independent of zlib.
    expected = SEALED_WEIGHTS if digest(source) == SEALED_WEIGHTS else WEIGHTS
    files = read_weights(verify(source, expected))
    _write(destination, sorted(files.items()), ZIP_STORED)


def write_history(source, destination):
    _write(destination, experience_files(source), ZIP_DEFLATED)
