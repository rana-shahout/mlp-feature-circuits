"""Small atomic artifact operations for stage-boundary recovery."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, writer):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value):
    atomic(path, lambda target: target.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"))


def read_json(path):
    return json.loads(Path(path).read_text())
