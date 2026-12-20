"""Base64 portrait reconstruction in a bounded 552 × 360 design space."""

import base64
import os
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from gitghost.banner import (
    BannerOptions,
    Layout,
    banner_font,
    check_destination,
    validated_text,
)
from gitghost.banner_export import write_png, write_tiles
from gitghost.matting import FloatArray, PortraitMatte

GLYPHS = 6000
FPS = 15
FRAMES = 8 * FPS
MAX_BYTES = 64 * 1024 * 1024
type Vector = NDArray[np.float64]
type Indices = NDArray[np.intp]


def _smooth(
    start: float, end: float, values: FloatArray | Vector
) -> FloatArray | Vector:
    t = np.clip((values - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def _blur(values: FloatArray, radius: float) -> FloatArray:
    src = Image.fromarray((values * 255).astype(np.uint8))
    return np.asarray(
        src.filter(ImageFilter.GaussianBlur(radius)), np.float32
    ) / np.float32(255)


def _luma(rgb: FloatArray) -> FloatArray:
    return rgb @ np.array([0.242, 0.681, 0.077], np.float32)


def _portrait(image: Image.Image, alpha: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Frame the upper silhouette before applying key, rim and shoulder falloff."""
    h, w = alpha.shape
    mask = alpha > 0.55
    if not mask.any() or not np.isfinite(alpha).all():
        raise ValueError("No usable foreground in portrait.")
    top = int(np.argmax(mask.sum(1) > w * 0.03))

    def section(fraction: float) -> tuple[float, float]:
        rows = mask[top + int(w * (fraction - 0.03)) : top + int(w * (fraction + 0.03))]
        if rows.size:
            columns = np.flatnonzero(rows.mean(0) > 0.44)
            if columns.size:
                return float(columns[-1] - columns[0]), float(
                    columns[0] + columns[-1]
                ) / 2
        return w * 0.4, w * 0.5

    span, center = section(0.16)
    if span > 0.45 * w:
        span, center = section(0.29)
    height = min(h, w * 1.10, max(span * 1.99, w * 0.34))
    width = height * 400 / 360
    left, upper = center - width / 2, top - 0.048 * height
    box = (round(left), round(upper), round(left + width), round(upper + height))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Portrait too small to frame.")
    view = image.crop(box)
    # Round half up before premultiplied resampling, including half-step mattes.
    cropped = np.asarray(Image.fromarray(alpha).crop(box), np.float32)
    view.putalpha(Image.fromarray((cropped * 255 + 0.5).astype(np.uint8)))
    view = view.resize((400, 360), Image.Resampling.LANCZOS)
    rgb = np.asarray(view.convert("RGB"), np.float32) / np.float32(255)
    matte = np.asarray(view.getchannel("A"), np.float32) / np.float32(255)
    y, x = np.mgrid[:360, :400].astype(np.float32)
    source_x = left + x * width / 400
    matte *= _smooth(0, 0.09 * w, source_x) * _smooth(w, 0.91 * w, source_x)
    graded = _grade(rgb, matte, x, y)
    matte *= _smooth(0.04, 0.66, matte) ** 0.36
    matte *= _smooth(0, 34, x)
    matte *= _smooth(400, 360, x)
    matte *= 1 - 0.97 * _smooth(291, 365, y)
    return graded, matte


def _grade(
    rgb: FloatArray, matte: FloatArray, x: FloatArray, y: FloatArray
) -> FloatArray:
    light = _luma(rgb)
    mid = (matte > 0.9) & (y > 65) & (y < 226) & (x > 102) & (x < 298)
    level = np.percentile(light[mid], 68) if mid.any() else 0.5
    exposure = np.clip((0.51 / (level + 0.015)) ** 0.67, 0.67, 1.12)
    key = np.exp(-(((x - 150) / 148) ** 2) - ((y - 120) / 154) ** 2)
    neck = 1 - 0.58 * _smooth(222, 332, y)
    tone = (light * exposure) ** 1.035 * (0.57 + 0.54 * key) * neck + 0.22 * (
        light - _blur(light, 3)
    )
    face = np.exp(-(((x - 201) / 122) ** 2) - ((y - 161) / 116) ** 2)
    tone += face * (0.038 * np.sqrt(light) + 0.20 * (light - _blur(light, 13)))
    tone = np.clip(tone - 0.33 * np.maximum(tone - 0.66, 0), 0, 0.96)
    color = tone[..., None] + (rgb - light[..., None]) * (
        exposure * 0.87 * neck[..., None]
    )
    color = color * np.array([1.04, 1.01, 0.99]) + np.array([0.005, 0.014, 0.025])
    color += np.clip(1 - 2 * tone, 0, 1)[..., None] * [-0.01, 0.005, 0.014]
    hard = np.maximum(0, matte - np.pad(matte, ((0, 0), (3, 0)))[:, :400])
    soft = np.maximum(0, matte - np.pad(_blur(matte, 6), ((0, 0), (11, 0)))[:, :400])
    rim = (
        (0.38 * hard + 0.19 * soft)
        * np.exp(-(((x - 90) / 127) ** 2))
        * (0.6 + 0.4 * key)
    )
    side = _smooth(194, 64, x) * (0.022 + 0.077 * light) * key
    return np.clip(color + (rim + side)[..., None] * [-0.12, 0.69, 0.97], 0, 1).astype(
        np.float32
    )


def _indices(length: int, rng: np.random.Generator) -> NDArray[np.uint32]:
    """Stratify over the complete payload, cycling only for short files."""
    if length <= 0:
        raise ValueError("Empty image payload.")
    count = min(GLYPHS, length)
    edges = np.linspace(0, length, count + 1, dtype=np.int64)
    offsets = rng.integers(edges[:-1], edges[1:], dtype=np.uint32)
    offsets[-1] = length - 1
    result = np.resize(rng.permutation(offsets), GLYPHS)
    result.flags.writeable = False
    return result


def _stamp(char: int, size: int, font: ImageFont.FreeTypeFont) -> FloatArray:
    bearing, t, r, b = font.getbbox(chr(char))
    mask = Image.new("L", (48, 48))
    ImageDraw.Draw(mask).text(
        ((48 - r - bearing) // 2, (48 - t - b) // 2), chr(char), font=font, fill=255
    )
    ink = np.asarray(
        mask.resize((12, 12), Image.Resampling.BOX), np.float32
    ) / np.float32(255)
    gain = np.clip((0.19 * size**2 / ink.sum()) ** 0.55, 0.76, 1.65)
    return (ink**0.79 * gain).astype(np.float32)


def _sample(
    tone: FloatArray, edge: FloatArray, alpha: FloatArray, rng: np.random.Generator
) -> tuple[Indices, Indices, int]:
    weights = alpha * (0.20 + _blur(tone, 2) ** 0.7 + 0.42 * edge)
    if not np.isfinite(weights).all() or not np.any(weights > 0):
        raise ValueError("No finite sampling distribution.")
    # Exponential races prioritize well-lit regions without a regular grid.
    order = np.argsort(
        (rng.exponential(size=alpha.shape) / np.maximum(weights, 1e-10)).ravel()
    )
    occupied = np.zeros((380, 420), bool)
    large: list[int] = []
    for pixel in order:
        row, col = divmod(int(pixel), 400)
        if alpha[row, col] < 0.22 or occupied[row + 10, col + 10]:
            continue
        large.append(int(pixel))
        occupied[row + 3 : row + 18, col + 5 : col + 16] = True
        if len(large) == 960:
            break
    count = len(large)
    weights.ravel()[large] = 0
    weights *= 0.28 + tone + edge
    if np.count_nonzero(weights) < GLYPHS - count:
        raise ValueError("Too little foreground for Cinematic.")
    fine = rng.choice(
        alpha.size, GLYPHS - count, replace=False, p=(weights / weights.sum()).ravel()
    )
    y, x = np.unravel_index(
        np.concatenate((np.array(large, dtype=int), fine)), alpha.shape
    )
    # Position jitter is drawn before sizes to preserve the seeded composition.
    return y, x, count


class Cinematic:
    """Immutable glyph identities with absolute, seeded trajectories."""

    def __init__(self, rgb: FloatArray, alpha: FloatArray, payload: bytes, seed: int):
        rng = np.random.default_rng(seed)
        lum = _luma(rgb)
        tone = np.clip(
            lum + 0.65 * (lum - _blur(lum, 4)) + 0.32 * (lum - _blur(lum, 13)), 0, 1
        )
        core = tone[alpha > 0.65]
        if not core.size:
            raise ValueError("No opaque portrait region.")
        scale = max(0.16, np.percentile(core, 94))
        tone = np.clip(tone * (0.72 / scale) ** 0.78, 0, 1)
        edge = _blur(np.minimum(1, abs(lum - _blur(lum, 6)) * 9), 2)
        y, x, large = _sample(tone, edge, alpha, rng)
        self.x = x + 152 + rng.uniform(-0.16, 0.16, GLYPHS)
        self.y = y + rng.uniform(-0.16, 0.16, GLYPHS)
        self.sizes = np.concatenate(
            (
                rng.choice([8, 9, 10], large),
                rng.choice([4, 5, 6], GLYPHS - large, p=[0.4, 0.4, 0.2]),
            )
        )
        self.indices = _indices(len(payload), rng)
        self.chars = np.frombuffer(payload, np.uint8)[self.indices]
        self.chars.flags.writeable = False
        # Expand only nonempty strokes. Each stroke keeps its parent glyph ID.
        atlas = np.zeros((11, 128, 12, 12), np.float32)
        for size in np.unique(self.sizes):
            font = banner_font(int(size) * 4, 500)
            for char in np.unique(self.chars[self.sizes == size]):
                atlas[size, char] = _stamp(int(char), int(size), font)
        masks = atlas[self.sizes, self.chars]
        k, row, col = np.where(masks > 0.015)
        self.parent = k
        self.stroke = masks[k, row, col]
        self.dx, self.dy = col - 6, row - 6
        region = ((y[k] + self.dy).clip(0, 359), (x[k] + self.dx).clip(0, 399))
        depth = np.where(self.sizes >= 8, 0.89, 0.39 * 0.5**0.4)
        self.light = (0.14 + 1.24 * tone[region] ** 0.84) * alpha[region] * depth[k]
        self.heat = np.clip((rgb[:, :, 0] - rgb[:, :, 2]) * 3.7, 0, 1)[region]
        self.delay = 0.34 * x / 400 + 0.22 * y / 360 + 0.44 * rng.random(GLYPHS)
        self.phase = rng.random(GLYPHS) * 6.28
        self.wind = rng.normal(0, 23, GLYPHS) * (self.sizes / 7)
        self.column = rng.integers(3, 55, GLYPHS)
        self.speed = rng.uniform(6, 13, 55)[self.column]
        self.offset = rng.integers(0, 360, 55)[self.column]
        self.drop = np.zeros(GLYPHS, int)
        for column in np.unique(self.column):
            ids = np.flatnonzero(self.column == column)
            ids = ids[np.argsort(-self.sizes[ids])][: rng.integers(19, 35)]
            self.drop[ids] = np.arange(len(ids))
        tail = self.drop % 15
        self.rain = (0.26 + 1.1 * (tail / 14) ** 3) * (tail > 2)

    def motion(self, t: int) -> tuple[Vector, Vector, Vector]:
        local = t - 10 * self.delay
        drift = _smooth(32, 47, local) * (1 - _smooth(63, 80, local))
        bend = np.sin(np.pi * drift)
        x = (
            self.x
            + drift**1.65 * (10 * self.column - self.x)
            + bend * (self.wind + 17 * np.sin(0.18 * t + self.phase))
        )
        # Unwrap each trajectory outside the rain interval to avoid jumps.
        anchor = np.clip(t, 47 + 10 * self.delay, 63 + 10 * self.delay)
        fall = (
            self.drop * 9 + self.offset + self.speed * (anchor - 56)
        ) % 360 + self.speed * (t - anchor)
        y = (
            self.y
            + drift**1.5 * (fall - self.y)
            + bend * (27 * np.cos(self.phase + 0.15 * t) - 18)
        )
        falling = drift == 1
        y[falling] = fall[falling] % 360
        return x, y, np.asarray(drift, dtype=np.float64)

    def digital(self, t: int, background: Image.Image) -> Image.Image:
        x, y, drift = self.motion(t)
        k = self.parent
        fade = (1 - drift[k]) ** 1.35
        energy = self.stroke * (self.light * fade + (self.rain * drift**2)[k])
        q, heat = _splat(x[k] + self.dx, y[k] + self.dy, energy, self.heat * fade)
        glow = _blur(q.clip(0, 1), 1.6)
        q = 1.12 * (1 - np.exp(-1.32 * q))
        rgb = np.array(background, dtype=np.float32)
        highlights = q**3
        for j, (cyan, amber, white) in enumerate(
            [(83, 222, 107), (173, 169, 55), (212, 132, 25)]
        ):
            rgb[:, :, j] += (
                q * (cyan + heat * (amber - cyan))
                + highlights * white
                + glow * cyan * 0.28
            )
        return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def _splat(
    x: Vector, y: Vector, energy: Vector, warmth: Vector
) -> tuple[FloatArray, FloatArray]:
    """Bilinearly distribute glyph ink and its warm component."""
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - ix, y - iy
    q = np.zeros(360 * 552)
    warm = np.zeros_like(q)
    addr = iy.clip(0, 358) * 552 + ix.clip(0, 550)
    energy *= (ix >= 0) & (ix < 551) & (iy >= 0) & (iy < 359)
    for offset, weight in [
        (0, (1 - fx) * (1 - fy)),
        (1, fx * (1 - fy)),
        (552, (1 - fx) * fy),
        (553, fx * fy),
    ]:
        contribution = energy * weight
        q += np.bincount(addr + offset, contribution, minlength=q.size)
        warm += np.bincount(addr + offset, contribution * warmth, minlength=q.size)
    light = q.reshape(360, 552).astype(np.float32)
    return light, (warm.reshape(360, 552).astype(np.float32) / (light + 0.01)).astype(
        np.float32
    )


def _canvas(opts: BannerOptions, left: int) -> Image.Image:
    canvas = Image.new("RGB", (opts.width, opts.height), (5, 10, 16))
    draw = ImageDraw.Draw(canvas)
    scale = opts.height / 360
    margin = round(opts.width * 57 / 1080)
    for label, value, y, size, weight, color in [
        ("name", opts.name, 114, 68, 700, "#f1f6fa"),
        ("subtitle", opts.subtitle, 186, 20, 400, "#bacfda"),
        ("tagline", opts.tagline, 269, 13, 400, "#80c5d8"),
    ]:
        if not value:
            continue
        value = validated_text(value, label)
        available = left - margin * 1.35
        # Keep long subtitles legible by balancing two lines before shrinking.
        if label == "subtitle":
            font = banner_font(round(size * scale), weight)
            if font.getlength(value) > available and " " in value:
                split = min(
                    (i for i, char in enumerate(value) if char == " "),
                    key=lambda i: abs(i - len(value) / 2),
                )
                lines = (value[:split].rstrip(), value[split + 1 :].lstrip())
                if all(font.getlength(line) <= available for line in lines):
                    for line, top in zip(lines, (181, 207), strict=True):
                        bearing, ascent, *_ = font.getbbox(line)
                        draw.text(
                            (margin - bearing, round(top * scale) - ascent),
                            line,
                            font=font,
                            fill=color,
                        )
                    continue
        for px in range(round(size * scale), max(7, round(size * scale * 0.6)) - 1, -1):
            font = banner_font(px, weight)
            bearing, t, r, _ = font.getbbox(value)
            if r - bearing <= available:
                draw.text(
                    (margin - bearing, round(y * scale) - t),
                    value,
                    font=font,
                    fill=color,
                )
                break
        else:
            raise ValueError(f"Shorten the {label} or choose a wider banner.")
    if opts.tagline:
        y = round(250 * scale)
        draw.line((margin, y, margin + round(241 * scale), y), fill="#1d3947")
        draw.rounded_rectangle(
            (margin - 1, y - 2, margin + round(55 * scale), y + 2),
            radius=2,
            fill="#28a7c7",
        )
    return canvas


def _palette(canvas: Image.Image, left: int, photo: Image.Image) -> Image.Image:
    def colors(im: Image.Image, count: int) -> bytes:
        table = im.quantize(
            count, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        ).getpalette()
        assert table is not None
        return bytes(table[: 3 * count]).ljust(count * 3, b"\0")

    cold = np.linspace(0, 1, 44)[:, None]
    tones = np.clip(
        [7, 15, 23] + cold * [54, 172, 208] + cold**3 * [139, 54, 33], 0, 255
    )
    amber = np.linspace([7, 15, 23], [248, 205, 158], 19)
    palette = Image.new("P", (1, 1))
    palette.putpalette(
        colors(canvas.crop((0, 0, left - 2, canvas.height)), 31)
        + colors(photo.crop((158, 5, 540, 355)), 153)
        + tones.astype(np.uint8).tobytes()
        + amber.astype(np.uint8).tobytes()
        + bytes.fromhex(
            "050a10 f1f6fa bacfda 28a7c7 80c5d8 1d3947 071119 050a10 050a10"
        )
    )
    return palette


def _indexed(pic: Image.Image, palette: Image.Image) -> Image.Image:
    indexed = pic.quantize(palette=palette, dither=Image.Dither.NONE)
    return Image.frombytes("L", pic.size, indexed.tobytes()).point(
        list(range(255)) + [254]
    )


def _frame(
    scene: Cinematic, t: int, base: Image.Image, photo: Image.Image, still: Image.Image
) -> Image.Image:
    if t <= 7 or t >= 109:
        return photo
    # All drift is zero through frame 32 and from frame 90 onward.
    digital = scene.digital(t, base) if 32 < t < 90 else still
    if 23 <= t <= 93:
        return digital
    phase = (t - 7) / 16 if t < 23 else (109 - t) / 16
    return Image.blend(photo, digital, phase**2 * (3 - 2 * phase))


def generate_cinematic(
    portrait: Path, output: Path, options: BannerOptions, *, seed: int = 42
) -> None:
    """Render a developer banner from one bounded snapshot of the source file."""
    suffix = check_destination(output)
    if options.layout != Layout.DEVELOPER:
        raise ValueError("Cinematic requires the developer layout.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    w, h = options.width, options.height
    tile_width = min(round(h * 552 / 360), round(w * 0.56))
    left = w - tile_width
    canvas = _canvas(options, left)
    with portrait.open("rb") as stream:
        # A fixed 64 MiB read allocates the entire limit even for small files.
        size = os.fstat(stream.fileno()).st_size
        if not 0 < size <= MAX_BYTES:
            raise ValueError("Use a nonempty JPEG or PNG up to 64 MiB.")
        raw = stream.read(size + 1)
        if len(raw) != size:
            raise ValueError(
                "Image size changed while reading. Retry with a stable file."
            )
    image, alpha = PortraitMatte().matte(BytesIO(raw))
    rgb, mask = _portrait(image, alpha)
    del image, alpha
    scene = Cinematic(rgb, mask, base64.b64encode(raw), seed)
    del raw
    y, x = np.mgrid[:360, :552]
    haze = np.exp(-(((x - 347) / 164) ** 2) - ((y - 195) / 160) ** 2)
    base = Image.fromarray(
        np.uint8(np.array([5, 10, 16]) + haze[..., None] * [3, 15, 23])
    )
    photo = base.copy()
    photo.paste(
        Image.fromarray(np.uint8(rgb * 255 + 0.5)),
        (152, 0),
        Image.fromarray(np.uint8(mask * 255 + 0.5)),
    )

    still = scene.digital(26, base)

    def tile(t: int) -> Image.Image:
        pic = _frame(scene, t, base, photo, still)
        width = round(h * 552 / 360)
        if pic.size != (width, h):
            pic = pic.resize((width, h), Image.Resampling.LANCZOS)
        return (
            pic.crop((width - tile_width, 0, width, h)) if width != tile_width else pic
        )

    if suffix == ".png":
        canvas.paste(tile(26), (left, 0))
        write_png(canvas, output)
        return
    palette = _palette(canvas, left, photo)
    indexed = _indexed(canvas, palette)
    assert palette.palette is not None
    indexed.putpalette(palette.palette)
    frames = (_indexed(tile(i), palette) for i in range(FRAMES))
    write_tiles(output, indexed, (left, 0), frames, FPS)
