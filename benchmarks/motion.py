"""Measure one complete animation per fresh process on macOS or Linux."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from PIL import Image

from gitghost.matting import PortraitMatte
from gitghost.motion import AnimationOptions, Effect, Motion, save_gif
from gitghost.rendering import (
    Particles,
    RenderOptions,
    Style,
    extract_features,
    rasterize_indexed,
    sample,
)


def measure(path: Path, output: Path, effect: Effect, size: int, fps: int) -> None:
    options = AnimationOptions(effect, fps=fps)
    render = RenderOptions(
        style=Style.POINTS if effect == Effect.PULSE else Style.MATRIX, size=size
    )
    start = perf_counter()
    engine = PortraitMatte()
    ready = perf_counter()
    image, alpha = engine.matte(path)
    matted = perf_counter()
    features = extract_features(image, alpha, render)
    extracted = perf_counter()
    particles = sample(features)
    sampled = perf_counter()
    motion = Motion(particles, options)
    prepared = perf_counter()
    evaluation = raster = 0.0

    def evaluate(phase: float) -> Particles:
        nonlocal evaluation
        before = perf_counter()
        result = original(phase)
        evaluation += perf_counter() - before
        return result

    def draw(frame: Particles) -> Image.Image:
        nonlocal raster
        before = perf_counter()
        result = rasterize_indexed(frame)
        raster += perf_counter() - before
        return result

    original = motion.at
    with (
        patch.object(motion, "at", evaluate),
        patch("gitghost.motion.rasterize_indexed", draw),
    ):
        begin = perf_counter()
        save_gif(motion, output)
        end = perf_counter()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                effect=effect,
                size=particles.size,
                frames=options.frames,
                fps=fps,
                particles=len(particles.x),
                init_ms=(ready - start) * 1000,
                matte_ms=(matted - ready) * 1000,
                features_ms=(extracted - matted) * 1000,
                sampling_ms=(sampled - extracted) * 1000,
                prepare_ms=(prepared - sampled) * 1000,
                motion_ms_per_frame=evaluation * 1000 / options.frames,
                raster_ms_per_frame=raster * 1000 / options.frames,
                encode_write_s=end - begin - evaluation - raster,
                total_s=end - start,
                peak_mib=rss / (1048576 if sys.platform == "darwin" else 1024),
                gif_bytes=output.stat().st_size,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("effect", type=Effect)
    parser.add_argument("size", type=int)
    parser.add_argument("fps", type=int)
    args = parser.parse_args()
    measure(args.portrait, args.output, args.effect, args.size, args.fps)
