"""Explicit acquisition of the pinned photographic portrait model."""

import hashlib
import os
import sys
from contextlib import closing
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "fa2fa546052fba4c08921230a26cc69a333fca12"
URL = f"https://huggingface.co/Xenova/modnet/resolve/{REVISION}/onnx/model.onnx"
SHA256 = "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9"
SIZE = 25_888_640


def model_path() -> Path:
    home = Path.home()
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local")
    elif sys.platform == "darwin":
        root = home / "Library/Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache")
        if not root.is_absolute():
            root = home / ".cache"
    return root / "gitghost" / f"modnet-{SHA256[:16]}.onnx"


def verified_model(path: Path) -> bytes:
    try:
        with path.open("rb") as stream:
            data = stream.read(SIZE + 1)
    except FileNotFoundError as exc:
        raise ValueError("Missing MODNet. Run 'gitghost models download'.") from exc
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(
            "MODNet integrity check failed. Run 'gitghost models download'."
        )
    return data


def download_model() -> Path:
    path = model_path()
    if path.exists():
        try:
            verified_model(path)
        except ValueError:
            pass  # Replace a corrupt cache entry only after verification.
        else:
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "download"
        try:
            with closing(urlopen(URL, timeout=60)) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Expected HTTPS for the model download.")
                tmp.write_bytes(response.read(SIZE + 1))
        except (HTTPException, OSError) as exc:
            raise OSError(
                "Model download interrupted. Check connectivity and retry."
            ) from exc
        verified_model(tmp)
        tmp.replace(path)
    return path
