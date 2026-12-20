"""One portrait, one layout and a reusable indexed banner canvas."""

from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from unicodedata import normalize

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gitghost.matting import PortraitMatte
from gitghost.motion import AnimationOptions, Effect
from gitghost.rendering import (
    FloatArray,
    Particles,
    RenderOptions,
    Style,
    extract_features,
    rasterize_indexed,
    sample,
)


class Layout(StrEnum):
    DEVELOPER = "developer"
    MINIMAL = "minimal"
    ARTWORK = "artwork"


@dataclass(frozen=True)
class BannerOptions:
    name: str = ""
    subtitle: str = ""
    tagline: str = ""
    layout: Layout = Layout.DEVELOPER
    width: int = 1200
    height: int = 400

    def __post_init__(self) -> None:
        if self.layout not in tuple(Layout):
            raise ValueError("Choose developer, minimal or artwork.")
        w, h = self.width, self.height
        if (
            type(w) is not int
            or type(h) is not int
            or not (720 <= w <= 1600 and 240 <= h <= 540 and 2.5 <= w / h <= 4)
        ):
            raise ValueError("Use 720–1600 × 240–540 pixels with a 2.5:1 to 4:1 ratio.")
        if self.layout == Layout.ARTWORK:
            if any((self.name, self.subtitle, self.tagline)):
                raise ValueError(
                    "Artwork has no text. Choose developer or minimal for text."
                )
        elif not self.name.strip():
            raise ValueError("Supply --name or choose --layout artwork.")


def banner_font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(
        str(Path(__file__).with_name("fonts") / "SpaceGrotesk.ttf"),
        size,
        layout_engine=ImageFont.Layout.BASIC,
    )
    font.set_variation_by_axes([weight])
    return font


def validated_text(value: str, label: str) -> str:
    probe = banner_font(48, 400)

    def glyph(char: str) -> bytes:
        mask = Image.new("L", (96, 96))
        ImageDraw.Draw(mask).text((8, 8), char, font=probe, fill=255)
        return mask.tobytes()

    missing = glyph(chr(0x10FFFF))
    if len(value) > 200 or not value.isprintable() or not value.strip():
        raise ValueError(f"Use one printable line of up to 200 characters for {label}.")
    value = normalize("NFC", value.strip())
    for char in set(value):
        if glyph(char) == missing:
            raise ValueError(f"Space Grotesk does not support {char!r} in {label}.")
    return value


def _text(canvas: Image.Image, opts: BannerOptions, left: int, right: int) -> None:
    h = opts.height
    lines = [
        ("name", opts.name, 0.22, 0.102, 700),
        ("subtitle", opts.subtitle, 0.092, 0.061, 500),
        ("tagline", opts.tagline, 0.058, 0.048, 400),
    ]
    fitted: list[tuple[str, ImageFont.FreeTypeFont, int, int, int, int, int]] = []
    for i, (label, value, scale, minimum, weight) in enumerate(lines):
        if not value:
            continue
        value = validated_text(value, label)
        for size in range(round(h * scale), round(h * minimum) - 1, -1):
            font = banner_font(size, weight)
            x, y, r, b = font.getbbox(value)
            if r - x <= right - left:
                fitted.append(
                    (
                        value,
                        font,
                        int(x),
                        int(y),
                        int(b - y),
                        i,
                        round(h * (0.059 if i == 1 else 0.045)) if i else 0,
                    )
                )
                break
        else:
            raise ValueError(f"Shorten the {label} or choose a wider banner.")
    mark = opts.layout == Layout.DEVELOPER
    top = (
        h
        - sum(line[4] + line[6] for line in fitted)
        - (round(h * 0.105) if mark else 0)
    ) // 2
    if top < h * 0.06:
        raise ValueError("Text is too tall. Shorten it or increase height.")
    if mark:
        draw = ImageDraw.Draw(canvas)
        step = round(h * 0.021)
        for i in range(3):
            start = left + step * i * 2
            draw.polygon(
                [
                    (start, top + 2 * step),
                    (start + step, top),
                    (start + 2 * step - 1, top),
                    (start + step - 1, top + 2 * step),
                ],
                fill=191 - 16 * i,
            )
        top += round(h * 0.105)
    for value, font, x, y, height, i, gap in fitted:
        top += gap
        mask = Image.new("L", (right - left, height))
        ImageDraw.Draw(mask).text((-x, -y), value, font=font, fill=255)
        start = 128 if i == 1 else 64
        strength = 44 if i == 2 else 63
        tile = mask.point(
            [start + round(v * strength / 255) if v else 0 for v in range(256)]
        )
        canvas.paste(tile, (left, top))
        top += height


@dataclass(frozen=True)
class Banner:
    canvas: Image.Image
    particles: Particles
    position: tuple[int, int]
    tile: tuple[int, int]

    def picture(self, particles: Particles) -> Image.Image:
        indexed = rasterize_indexed(particles)
        light = Image.frombytes("L", indexed.size, indexed.tobytes())
        return light.resize(self.tile, Image.Resampling.LANCZOS)


def compose(
    image: Image.Image,
    alpha: FloatArray,
    options: BannerOptions,
    render: RenderOptions,
    *,
    ghost: bool = False,
) -> Banner:
    w, h = options.width, options.height
    margin = round(w * 0.065)
    artwork = options.layout == Layout.ARTWORK
    box = w - 2 * margin if artwork else round(w * 0.39)
    # Reserve travel inside the portrait column before sampling. The
    # photograph itself always uses one scale for both axes.
    extra_x, extra_y = (0.23, 0.11) if ghost else (0.0, 0.0)
    scale = min(
        h * 0.94 / (image.height * (1 + extra_y)), box / (image.width * (1 + extra_x))
    )
    sw, sh = image.width * scale, image.height * scale
    size = round(sw * (1 + extra_x)), round(sh * (1 + extra_y))
    center = (
        w // 2
        if artwork
        else w // 4
        if options.layout == Layout.MINIMAL
        else 3 * w // 4
    )
    tx = center - size[0] // 2 + min(round(extra_x * sw / 2), (box - size[0]) // 2)
    ty = (h - size[1]) // 2
    edge = min(1280, max(256, round(max(sw, sh) * 2.8)))
    base = sample(extract_features(image, alpha, replace(render, size=edge)))
    if ghost:
        pw, ph = base.size
        lift = round(ph * extra_y)
        base = replace(
            base, size=(pw + round(pw * extra_x), ph + lift), y=base.y + lift
        )
    canvas = Image.new("L", (w, h))
    if not artwork:
        if options.layout == Layout.DEVELOPER:
            _text(canvas, options, margin, round(w * 0.53))
        else:
            _text(canvas, options, round(w * 0.47), w - margin)
    bg = np.array(list(bytes.fromhex(render.background[1:])))
    fg = np.array(list(bytes.fromhex(render.foreground[1:])))
    ink = (242, 247, 251) if bg @ [0.299, 0.587, 0.114] < 145 else (14, 20, 30)
    palette = np.zeros((256, 3), np.uint8)
    palette[0] = bg
    palette[64:128] = np.linspace(bg, ink, 64)
    palette[128:192] = np.linspace(bg, fg, 64)
    canvas.putpalette(palette.tobytes())
    return Banner(canvas, base, (tx, ty), size)


_DEFAULT_RENDER = RenderOptions()


def check_destination(output: Path) -> str:
    suffix = output.suffix.lower()
    if suffix not in (".gif", ".png") or not output.parent.is_dir():
        raise ValueError("Choose a .gif or .png in an existing folder.")
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}")
    return suffix


def generate(
    portrait: Path,
    output: Path,
    options: BannerOptions,
    render: RenderOptions = _DEFAULT_RENDER,
    animation: AnimationOptions | None = None,
) -> None:
    """Write a new PNG or animated GIF. The output suffix selects the format."""
    from gitghost.banner_export import write_banner

    suffix = check_destination(output)
    if suffix == ".png" and animation is not None:
        raise ValueError("Use .gif for motion or omit animation for PNG.")
    if suffix == ".gif" and animation is None:
        animation = AnimationOptions(
            Effect.PULSE if render.style == Style.POINTS else Effect.GHOST
        )
    image, alpha = PortraitMatte().matte(portrait)
    banner = compose(
        image,
        alpha,
        options,
        render,
        ghost=animation is not None and animation.effect == Effect.GHOST,
    )
    write_banner(banner, output, animation)
