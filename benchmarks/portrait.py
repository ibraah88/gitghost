"""Run one CPU benchmark per process in an external asset directory."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

MODELS = ("modnet", "u2netp", "u2net_human_seg")
ASSETS = json.loads(Path(__file__).with_name("assets.json").read_text())


def verify(
    name: str, download: bool, assets: dict[str, dict[str, str]] = ASSETS
) -> None:
    path = Path(name)
    if download and not path.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-filesize",
                "200000000",
                assets[name]["url"],
                "-o",
                name,
            ],
            check=True,
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != assets[name]["sha256"]:
            raise ValueError(f"Unexpected digest for {name}")


def prepare(image: Image.Image, model: str) -> np.ndarray:
    if model == "modnet":
        scale = 512 / min(image.size)
        size = (
            int(image.width * scale) // 32 * 32,
            int(image.height * scale) // 32 * 32,
        )
        rgb = image.resize(size, Image.Resampling.BILINEAR)
        x = np.asarray(rgb, dtype=np.float32) / 127.5 - 1
    else:
        rgb = image.resize((320, 320), Image.Resampling.LANCZOS)
        x = np.asarray(rgb, dtype=np.float32)
        x /= max(float(x.max()), 1)
        x -= (0.485, 0.456, 0.406)
        x /= (0.229, 0.224, 0.225)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def mask(output: np.ndarray, size: tuple[int, int], model: str) -> Image.Image:
    y = output[0, 0]
    if model != "modnet":
        y = (y - y.min()) / max(float(np.ptp(y)), 1e-8)
    alpha = Image.fromarray((y.clip(0, 1) * 255).round().astype("uint8"))
    return alpha.resize(size, Image.Resampling.BILINEAR)


def save_row(image: Image.Image, alpha: Image.Image, stem: str) -> None:
    cut = image.copy()
    cut.putalpha(alpha)
    cut.save(stem + "-rgba.png")
    alpha.save(stem + "-alpha.png")
    row = Image.new("RGB", (4 * 400, 480), "#20252c")
    for i, panel in enumerate([image, alpha, cut, cut]):
        tile = ImageOps.contain(panel, (400, 480))
        if i >= 2:
            bg = Image.new("RGB", tile.size, "white" if i == 2 else "#00ebbf")
            bg.paste(tile, mask=tile.getchannel("A"))
            tile = bg
        row.paste(tile, (400 * i + (400 - tile.width) // 2, (480 - tile.height) // 2))
    row.save(stem + ".png")


def run(model: str, render: bool) -> None:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as ort

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    start = perf_counter()
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    init = (perf_counter() - start) * 1000
    key = session.get_inputs()[0].name
    names = [name for name in ASSETS if name not in MODELS]
    print(
        json.dumps(
            dict(
                init_ms=init,
                python=platform.python_version(),
                ort=ort.__version__,
                provider=session.get_providers(),
            )
        )
    )
    for name in names:
        with Image.open(name) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        samples = []
        for i in range(1 if render else 21):
            t0 = perf_counter()
            x = prepare(image, model)
            t1 = perf_counter()
            y = session.run(None, {key: x})[0]
            t2 = perf_counter()
            alpha = mask(y, image.size, model)
            t3 = perf_counter()
            if render:
                save_row(image, alpha, model + "-" + name)
            elif i:
                samples.append(np.diff([t0, t1, t2, t3]) * 1000)
            elif name == names[0]:
                print(json.dumps({"first_ms": (t2 - t1) * 1000}))
        if samples:
            print(
                json.dumps(
                    dict(
                        name=name, shape=x.shape, samples=np.round(samples, 3).tolist()
                    )
                )
            )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {"peak_mib": rss / (2**20 if platform.system() == "Darwin" else 1024)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for asset in ASSETS:
        if asset == args.model or asset not in MODELS:
            verify(asset, args.fetch)
    run(args.model, args.render)
