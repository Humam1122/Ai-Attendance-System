from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

# These URLs serve the Git LFS binaries. The raw.githubusercontent.com URLs
# return pointer text instead and must not be used for model downloads.
MODELS = {
    "face_detection_yunet_2023mar.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def download_model(url: str, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            first_chunk = response.read(128)
            if first_chunk.startswith(b"version https://git-lfs.github.com"):
                raise RuntimeError(
                    f"Received a Git LFS pointer instead of {destination.name}. "
                    "Use the model media URL, not raw.githubusercontent.com."
                )
            with temporary.open("wb") as file:
                file.write(first_chunk)
                shutil.copyfileobj(response, file)
        if temporary.stat().st_size < 1000:
            raise RuntimeError(f"Downloaded file is unexpectedly small: {destination.name}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OpenCV YuNet and SFace models.")
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for filename, url in MODELS.items():
        destination = args.output / filename
        if destination.exists() and destination.stat().st_size >= 1000:
            print(f"Already present: {destination}")
            continue
        print(f"Downloading {filename} from {url}")
        download_model(url, destination)
        print(f"Saved: {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
