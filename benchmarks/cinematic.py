"""Profile one Cinematic CLI-equivalent export and warm inference on macOS/Linux."""

import base64
import cProfile
import json
import pstats
import resource
import sys
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from gitghost.banner import BannerOptions
from gitghost.cinematic import generate_cinematic
from gitghost.matting import PortraitMatte, load_image, prepare


def main(path: Path) -> None:
    opts = BannerOptions(
        "GitGhost",
        "Bring your GitHub banner to life with computer vision and local AI.",
        "COMPUTER VISION · BASE64 · PROCEDURAL GRAPHICS",
        width=1080,
        height=360,
    )
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "hero.gif"
        profile = cProfile.Profile()
        profile.runcall(generate_cinematic, path, target, opts)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            json.dumps(
                dict(
                    output_bytes=target.stat().st_size,
                    peak_mib=rss / (1048576 if sys.platform == "darwin" else 1024),
                )
            )
        )
        pstats.Stats(profile).strip_dirs().sort_stats("cumulative").print_stats(
            "cinematic.py|matting.py|GifImagePlugin.py.*getdata|quantize|writelines|banner_export.py|base64.py.*b64encode"
        )
        tracemalloc.start()
        generate_cinematic(path, Path(tmp) / "allocations.gif", opts)
        print("traced_peak_bytes", tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    engine = PortraitMatte()
    raw = path.read_bytes()
    rows = []
    for _ in range(21):
        start = perf_counter()
        image = load_image(path)
        decoded = perf_counter()
        tensor, _ = prepare(image)
        prepared = perf_counter()
        engine._infer(tensor)
        inferred = perf_counter()
        base64.b64encode(raw)
        rows.append(
            np.diff([start, decoded, prepared, inferred, perf_counter()]) * 1000
        )
    print(
        "decode, prepare, inference, Base64 (warm median/p95 ms)",
        np.percentile(rows[1:], [50, 95], axis=0).round(3).tolist(),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
