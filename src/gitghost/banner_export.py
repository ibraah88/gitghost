"""Stream only the changed area of a banner after the first frame."""

from pathlib import Path

from PIL import GifImagePlugin, ImageChops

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
    stream = path.open("xb")
    try:
        with stream:
            if animation is None or motion is None:
                tile = banner.picture(banner.particles)
                tile.putpalette(colors)
                rgb = canvas.convert("RGB")
                rgb.paste(tile.convert("RGB"), banner.position)
                rgb.save(stream, "PNG")
                return
            palette[: LEVELS * 3] = list(colors)
            canvas.putpalette(palette)
            lut = [round(v * (LEVELS - 1) / 255) for v in range(256)]
            previous = None
            for i in range(animation.frames):
                current = banner.picture(motion.at(i / animation.frames)).point(lut)
                if previous is None:
                    canvas.paste(current, banner.position)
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
                        banner.position[0] + rect[0],
                        banner.position[1] + rect[1],
                    )
                ticks = round(100 * (i + 1) / animation.fps) - round(
                    100 * i / animation.fps
                )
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
