"""Download Demucs safetensors model weights into models/ for offline use."""

from __future__ import annotations

from pathlib import Path
import requests

MODELS = [
    ("https://huggingface.co/adefossez/HTDemucs-6s/resolve/main/htdemucs_6s.yaml", "htdemucs_6s.yaml"),
    ("https://huggingface.co/adefossez/HTDemucs-6s/resolve/main/5c90dfd2.safetensors", "5c90dfd2.safetensors"),
    ("https://huggingface.co/adefossez/HTDemucs/resolve/main/htdemucs.yaml", "htdemucs.yaml"),
    ("https://huggingface.co/adefossez/HTDemucs/resolve/main/955717e8.safetensors", "955717e8.safetensors"),
]


def main() -> None:
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for url, fname in MODELS:
        dest = models_dir / fname
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"Already present: {dest.name}")
            continue
        print(f"Downloading {fname}...")
        with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(chunk_size=262144):
                    if chunk:
                        fh.write(chunk)
        print(f"Saved: {dest}")


if __name__ == "__main__":
    main()
