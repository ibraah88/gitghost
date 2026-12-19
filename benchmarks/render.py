"""Measure one static rendering configuration per fresh process."""

import argparse
import json
import platform
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version

from gitghost.matting import PortraitMatte
from gitghost.rendering import RenderOptions, Style, extract_features, rasterize, sample


def measure(path: Path, options: RenderOptions) -> None:
    start = perf_counter()
    engine = PortraitMatte()
    init = (perf_counter() - start) * 1000
    runs: list[list[float]] = []
    with TemporaryDirectory() as folder:
        output = Path(folder) / "art.png"
        for _ in range(21):
            start = perf_counter()
            image, alpha = engine.matte(path)
            matted = perf_counter()
            features = extract_features(image, alpha, options)
            extracted = perf_counter()
            particles = sample(features)
            sampled = perf_counter()
            result = rasterize(particles)
            rendered = perf_counter()
            result.save(output)
            end = perf_counter()
            runs.append(
                [
                    *np.diff([start, matted, extracted, sampled, rendered, end]) * 1000,
                    (end - start) * 1000,
                ]
            )
    import onnxruntime as ort

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                numpy=np.__version__,
                pillow=pillow_version,
                ort=ort.__version__,
                style=options.style,
                seed=options.seed,
                density=options.density,
                source=image.size,
                output=result.size,
                particles=len(particles.x),
                init_ms=round(init, 2),
                peak_mib=round(rss / (2**20 if sys.platform == "darwin" else 1024), 1),
                stages=["matte", "features", "sample", "raster", "png", "total"],
                first_ms=np.round(runs[0], 2).tolist(),
                median_p95_ms=np.percentile(runs[1:], [50, 95], axis=0)
                .round(2)
                .tolist(),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("style", type=Style)
    parser.add_argument("size", type=int)
    parser.add_argument("density", type=float)
    args = parser.parse_args()
    measure(
        args.portrait,
        RenderOptions(style=args.style, size=args.size, density=args.density),
    )
