"""Reproduce the four single-session CPU runs in an external directory."""

import argparse
import csv
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from portrait import ASSETS, MODELS, verify

from gitghost.matting import load_image, prepare, restore

FILES = ASSETS | json.loads(Path(__file__).with_suffix(".json").read_text())


def fixtures(fetch: bool) -> list[Path]:
    paths: list[Path] = []
    for name in ("watkins", "hadfield", "jemison", "light"):
        verify(name + ".jpg", fetch, FILES)
        with Image.open(name + ".jpg") as source:
            image = ImageOps.exif_transpose(source)
            image.thumbnail((1200, 1200))
            path = Path(name + ".png")
            image.save(path)
            paths.append(path)
    with Image.open(paths[0]) as source:
        source.crop((0, 100, 960, 340)).save("wide.png")
    paths.append(Path("wide.png"))
    for name in ASSETS:
        if name not in MODELS:
            verify(name, fetch)
            paths.append(Path(name))
    return paths


def run(tag: str, fetch: bool) -> None:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as rt

    rt.disable_telemetry_events()
    graph = "modnet" if tag == "mod" else tag
    verify(graph, fetch, FILES)
    paths = fixtures(fetch)
    options = rt.SessionOptions()
    options.intra_op_num_threads = 4
    start = perf_counter()
    session = rt.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
    print("Initialization (ms)", round((perf_counter() - start) * 1000, 1))
    segmentation = tag in ("v1", "v2")
    warm: list[float] = []
    with Path(tag + ".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "graph",
                "fixture",
                "discarded_ms",
                "warm1_ms",
                "warm2_ms",
                "warm3_ms",
                "rss_high_water_mib",
                "intermediate_percent",
            ]
        )
        for path in paths:
            image = load_image(path)
            if segmentation:
                size = (1024, 1024)
                rgb = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                a = np.asarray(rgb, np.float32) / 255
                a -= (0.485, 0.456, 0.406)
                a /= (0.229, 0.224, 0.225)
                x = np.ascontiguousarray(a.transpose(2, 0, 1)[None])
            else:
                x, size = prepare(image)
            feed = {session.get_inputs()[0].name: x}
            times = []
            for _ in range(4):
                start = perf_counter()
                y = session.run(None, feed)[0]
                times.append(round(1000 * (perf_counter() - start), 3))
            warm.extend(times[1:])
            if segmentation:
                y = 1 / (1 + np.exp(-y.clip(-80, 80)))
            alpha = restore(y, size, image)
            mask = np.rint(alpha * 255).astype("uint8")
            Image.fromarray(mask).save(f"{tag}-{path.stem}.png")
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            fraction = np.mean((mask >= 26) & (mask <= 229)) * 100
            writer.writerow(
                [
                    tag,
                    path.stem,
                    *times,
                    rss / (2**20 if sys.platform == "darwin" else 1024),
                    round(fraction, 4),
                ]
            )
    print("Warm median and p95 (ms)", np.percentile(warm, [50, 95]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=("mod", "pp", "v1", "v2"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    run(args.tag, args.fetch)
