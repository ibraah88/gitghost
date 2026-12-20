"""Stream only the changed area of a banner after the first frame."""

from collections.abc import Iterable
from pathlib import Path

from PIL import GifImagePlugin, Image, ImageChops

from gitghost.banner import Banner
from gitghost.motion import AnimationOptions, Motion
from gitghost.rendering import light_palette

LEVELS = 48


def write_banner(
    banner: Banner, path: Path, animation: AnimationOptions | None
) -> None:
    motion = Motion(banner.particles, animation) if animation else None
    canvas = banner.canvas.copy()
    palette = canvas.getpalette()
    assert palette is not None
    colors = light_palette(banner.particles.options, LEVELS if animation else 256)
    if animation is None or motion is None:
        tile = banner.picture(banner.particles)
        tile.putpalette(colors)
        rgb = canvas.convert("RGB")
        rgb.paste(tile.convert("RGB"), banner.position)
        write_png(rgb, path)
        return
    palette[: LEVELS * 3] = list(colors)
    canvas.putpalette(palette)
    lut = [round(v * (LEVELS - 1) / 255) for v in range(256)]
    frames = (
        banner.picture(motion.at(i / animation.frames)).point(lut)
        for i in range(animation.frames)
    )
    write_tiles(path, canvas, banner.position, frames, animation.fps)


def write_png(image: Image.Image, path: Path) -> None:
    stream = path.open("xb")
    try:
        with stream:
            image.save(stream, "PNG")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_tiles(
    path: Path,
    canvas: Image.Image,
    position: tuple[int, int],
    frames: Iterable[Image.Image],
    fps: int,
) -> None:
    """Stream L tiles into a fixed palette. Reserve index 255 for unchanged pixels."""
    stream = path.open("xb")
    try:
        with stream:
            previous = None
            for i, current in enumerate(frames):
                if previous is None:
                    canvas.paste(current, position)
                    header, _ = GifImagePlugin.getheader(canvas, info={"loop": 0})
                    stream.writelines(header)
                    frame = canvas
                    offset = (0, 0)
                else:
                    diff = ImageChops.difference(current, previous)
                    rect = diff.getbbox() or (0, 0, 1, 1)
                    frame = current.crop(rect)
                    # Keep unchanged pixels. Index zero explicitly erases
                    # particles that moved away from their previous positions.
                    frame.paste(
                        255,
                        (0, 0, *frame.size),
                        diff.crop(rect).point([255] + [0] * 255),
                    )
                    offset = (
                        position[0] + rect[0],
                        position[1] + rect[1],
                    )
                ticks = round(100 * (i + 1) / fps) - round(100 * i / fps)
                stream.writelines(
                    GifImagePlugin.getdata(
                        frame, offset, duration=10 * ticks, disposal=1, transparency=255
                    )
                )
                previous = current
            stream.write(b";")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
