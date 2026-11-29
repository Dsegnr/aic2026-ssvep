"""Paths and immutable bindings for the official replay."""
from hashlib import file_digest
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bound(path, digest):
    assert path.resolve() == path and path.is_relative_to(ROOT) and sha(path) == digest, path
    return path


def write(name, value):
    with (HERE / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)

