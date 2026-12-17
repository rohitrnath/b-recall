"""Explicit setup: download model checkpoints + datasets, verify SHA-256, cache locally.
Network is used ONLY here. Normal inference never touches the network."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from b_recall.config import REPO_ROOT, load_settings

MANIFEST = Path(__file__).resolve().parent / "config" / "models.json"
UA = "BRecall/0.1 (offline smart-glasses hackathon; setup downloader)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, retries: int = 3) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dst)
            return
        except Exception as e:  # pragma: no cover - network
            print(f"  download failed ({e}); retry {i + 1}/{retries}")
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"could not download {url}")


def fetch(entry: dict, dest_dir: Path, keep_archives: Path | None = None) -> dict:
    f = dest_dir / entry["file"]
    if entry.get("extract_to") and (dest_dir / entry["extract_to"]).exists() and not f.exists():
        return {"name": entry["name"], "status": "present (extracted)"}
    if f.exists() and sha256(f) == entry["sha256"]:
        status = "cached+verified"
    else:
        print(f"  downloading {entry['name']} ...")
        _download(entry["url"], f)
        got = sha256(f)
        if got != entry["sha256"]:
            f.unlink()
            raise RuntimeError(f"SHA-256 mismatch for {entry['name']}: {got}")
        status = "downloaded+verified"
    if entry.get("extract_to"):
        with zipfile.ZipFile(f) as z:
            z.extractall(dest_dir)
        if keep_archives:
            keep_archives.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), keep_archives / f.name)
    return {"name": entry["name"], "status": status}


def run_setup(with_datasets: bool = True) -> list[dict]:
    s = load_settings()
    man = json.loads(MANIFEST.read_text())
    out = []
    for m in man["models"]:
        out.append(fetch(m, s.models_dir, keep_archives=s.models_dir / "raw"))
    if with_datasets:
        for d in man["datasets"]:
            out.append(fetch(d, REPO_ROOT / d["dest"]))
        cdir = REPO_ROOT / "data_cache" / "commons"
        cdir.mkdir(parents=True, exist_ok=True)
        cand = {}
        for p in man["commons_photos"]:
            dst = cdir / p["file"]
            if not dst.exists():
                try:
                    _download(p["url"], dst)
                    time.sleep(0.5)
                except Exception as e:  # pragma: no cover
                    print("  commons photo unavailable:", p["file"], e)
            k, i = p["file"][:-4].rsplit("_", 1)
            cand.setdefault(k, {})[int(i)] = {"title": p["title"], "lic": p["license"], "artist": p["artist"],
                                             "page": p["page"], "thumb": p["url"]}
        cj = REPO_ROOT / "data_cache" / "commons_candidates.json"
        if not cj.exists():   # minimal candidate index for the sample generator
            full = {k: [v.get(i, {}) for i in range(max(v) + 1)] for k, v in cand.items()}
            cj.write_text(json.dumps(full, indent=1))
        out.append({"name": "wikimedia commons photos", "status": f"{len(man['commons_photos'])} listed"})
    return out


def run_setup_qwen() -> list[dict]:
    """Optional Qwen3-VL backend: pinned GGUFs (SHA-256 verified) + pinned llama.cpp CPU build."""
    import subprocess

    s = load_settings()
    man = json.loads(MANIFEST.read_text())
    out = []
    for m in man.get("qwen_models", []):
        d = s.models_dir / m["subdir"]
        d.mkdir(parents=True, exist_ok=True)
        out.append(fetch(m, d))
    binary = s.models_dir / s.get("qwen.server_binary")
    if binary.exists():
        out.append({"name": "llama.cpp llama-server", "status": "present"})
    else:
        print("  building llama.cpp b13401 (CPU) ...")
        subprocess.run(["bash", str(REPO_ROOT / "scripts" / "build_llama_cpp.sh"), str(s.models_dir)], check=True,
                       cwd=REPO_ROOT)
        out.append({"name": "llama.cpp llama-server", "status": "built"})
    return out


def run_setup_optional() -> list[dict]:
    """Optional models (TinyCLIP source files, FunctionGemma GGUF). TinyCLIP ONNX is produced by scripts/export_tinyclip.py."""
    s = load_settings()
    man = json.loads(MANIFEST.read_text())
    out = []
    for m in man.get("optional_models", []):
        d = s.models_dir / m["subdir"]
        d.mkdir(parents=True, exist_ok=True)
        out.append(fetch(m, d))
    return out
