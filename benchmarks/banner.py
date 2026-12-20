"""Measure one banner per process and compare identical frame sequences."""

import argparse
import json
import resource
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

from PIL import GifImagePlugin, Image, ImageChops

from gitghost import banner
from gitghost.banner_export import write_banner
from gitghost.matting import PortraitMatte
from gitghost.motion import AnimationOptions, Effect, Motion
from gitghost.rendering import RenderOptions, Style


def measure(
    path: Path,
    output: Path,
    effect: Effect,
    width: int,
    height: int,
    duration: int,
    fps: int,
    density: float,
    intensity: float,
) -> None:
    opts = banner.BannerOptions(
        "GitGhost",
        "Procedural portrait banners",
        "Local AI  ·  Open source  ·  Python",
        width=width,
        height=height,
    )
    render = RenderOptions(
        Style.POINTS if effect == Effect.PULSE else Style.MATRIX, density=density
    )
    animation = AnimationOptions(effect, duration, fps, intensity)
    times: dict[str, float] = {}

    def timed[**P, T](fn: Callable[P, T], key: str) -> Callable[P, T]:
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            t = clock()
            result = fn(*args, **kwargs)
            times[key] = times.get(key, 0) + clock() - t
            return result

        return wrapper

    with (
        patch.object(
            banner, "extract_features", timed(banner.extract_features, "features")
        ),
        patch.object(banner, "sample", timed(banner.sample, "sample")),
        patch.object(Motion, "at", timed(Motion.at, "motion")),
        patch.object(banner.Banner, "picture", timed(banner.Banner.picture, "raster")),
    ):
        start = clock()
        engine = PortraitMatte()
        ready = clock()
        im, alpha = engine.matte(path)
        matte = clock()
        scene = banner.compose(im, alpha, opts, render, ghost=effect == Effect.GHOST)
        layout = clock()
        write_banner(scene, output, animation)
        end = clock()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    n = animation.frames
    total = 0
    full = 0
    with Image.open(output) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.n_frames == n and gif.info["loop"] == 0
        palette = gif.getpalette()
        assert palette is not None
        motion = Motion(scene.particles, animation)
        for i in range(n):
            gif.seek(i)
            total += gif.info["duration"]
            reference = scene.canvas.copy()
            reference.putpalette(palette)
            tile = scene.picture(motion.at(i / n)).point(
                [round(v * 47 / 255) for v in range(256)]
            )
            reference.paste(tile, scene.position)
            assert (
                ImageChops.difference(
                    gif.convert("RGB"), reference.convert("RGB")
                ).getbbox()
                is None
            )
            if i == 0:
                header, _ = GifImagePlugin.getheader(reference, info={"loop": 0})
                full = sum(map(len, header)) + 1
            full += sum(
                map(
                    len,
                    GifImagePlugin.getdata(
                        reference,
                        duration=gif.info["duration"],
                        disposal=1,
                        transparency=255,
                    ),
                )
            )
    assert total == duration * 1000
    print(
        json.dumps(
            dict(
                effect=effect,
                width=width,
                height=height,
                frames=n,
                fps=fps,
                duration_ms=total,
                density=density,
                intensity=intensity,
                particles=len(scene.particles.x),
                levels=48,
                init_ms=1000 * (ready - start),
                matte_ms=1000 * (matte - ready),
                features_ms=1000 * times["features"],
                sample_ms=1000 * times["sample"],
                layout_ms=1000 * (layout - matte - times["features"] - times["sample"]),
                motion_ms=1000 * times["motion"] / n,
                raster_ms=1000 * times["raster"] / n,
                encode_ms=1000 * (end - layout - times["motion"] - times["raster"]),
                total_s=end - start,
                peak_mib=rss / (1048576 if sys.platform == "darwin" else 1024),
                full_bytes=full,
                gif_bytes=output.stat().st_size,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("effect", type=Effect)
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--duration", type=int, default=4)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--intensity", type=float, default=1.0)
    measure(**vars(parser.parse_args()))
