"""Fetch only the runtime files. All network downloads are explicit and checksum-verified."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from b_recall.config import load_settings

MANIFEST = Path(__file__).parent / "config" / "models.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def required_models():
    return json.loads(MANIFEST.read_text())["models"]


def fetch(entry, root):
    dest = root / entry["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file() or sha256(dest) != entry["sha256"]:
        # Keep an existing model intact if a replacement fails verification.
        print(f"Downloading {entry['name']} ...", flush=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            part = Path(work) / "download"
            req = urllib.request.Request(entry["url"], headers={"User-Agent": "BRecall/setup"})
            with urllib.request.urlopen(req, timeout=120) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            if sha256(part) != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {entry['name']}")
            part.replace(dest)
    if entry.get("extract_to"):
        with zipfile.ZipFile(dest) as archive:
            archive.extractall(root)


def run_setup():
    root = load_settings().models_dir
    for entry in required_models():
        fetch(entry, root)
        print(f"[ok] {entry['name']}")
