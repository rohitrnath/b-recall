"""Optional test data only. Fetch original full frames without modifying the runtime install."""
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import cv2
from projectaria_tools.core import data_provider

ROOT = Path(__file__).resolve().parents[1] / "outputs/field"


def verified(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def extract(path, asset):
    stream = data_provider.create_vrs_data_provider(str(path))
    rgb = stream.get_stream_id_from_label("camera-rgb")
    for index in asset["frames"]:
        image = stream.get_image_data_by_index(rgb, index)[0].to_numpy_array()
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if asset["rotate_clockwise"]:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        if not cv2.imwrite(str(ROOT / f"{path.stem}-{index}.png"), bgr):
            raise OSError(f"Cannot write frame {index} from {path}")


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    sources = json.loads(Path(__file__).with_name("field_sources.json").read_text())
    for name, asset in sources.items():
        path = ROOT / name
        if not verified(path, asset["sha256"]):
            part = path.with_suffix(".part")
            with urllib.request.urlopen(asset["url"], timeout=180) as src, part.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            if not verified(part, asset["sha256"]):
                raise ValueError(f"Unexpected data for {name}")
            part.replace(path)
        if "frames" in asset:
            extract(path, asset)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    main()
