"""Measure one fresh CPU session on the five M1.1 images in the current folder."""

import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from portrait import ASSETS, MODELS, verify

from gitghost.matting import PortraitMatte, load_image, prepare, restore


def main() -> None:
    paths = [Path(name) for name in ASSETS if name not in MODELS]
    for path in paths:
        verify(str(path), False)
    start = perf_counter()
    engine = PortraitMatte()
    init = (perf_counter() - start) * 1000
    rows: list[list[float]] = []
    with TemporaryDirectory() as folder:
        output = Path(folder) / "output.png"
        for path in paths:
            for index in range(21):
                start = perf_counter()
                image = load_image(path)
                decoded = perf_counter()
                tensor, size = prepare(image)
                prepared = perf_counter()
                y = engine._infer(tensor)
                inferred = perf_counter()
                alpha = restore(y, size, image)
                image.putalpha(Image.fromarray(np.rint(alpha * 255).astype(np.uint8)))
                restored = perf_counter()
                image.save(output)
                end = perf_counter()
                row = [
                    (b - a) * 1000
                    for a, b in [
                        (start, decoded),
                        (decoded, prepared),
                        (prepared, inferred),
                        (inferred, restored),
                        (restored, end),
                        (start, end),
                    ]
                ]
                if index:
                    rows.append(row)
                elif path == paths[0]:
                    print(json.dumps({"init": init, "first": row}))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "warm": rows,
                "peak_mib": rss / (2**20 if sys.platform == "darwin" else 1024),
            }
        )
    )


if __name__ == "__main__":
    main()
