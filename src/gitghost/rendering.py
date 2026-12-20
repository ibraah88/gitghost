"""Static portraits reconstructed from seeded particles."""

import re
from dataclasses import dataclass
from enum import StrEnum
from math import sqrt

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageChops, ImageDraw, ImageFilter

type FloatArray = NDArray[np.float32]
type ByteArray = NDArray[np.uint8]


class Style(StrEnum):
    MATRIX = "matrix"
    POINTS = "points"


@dataclass(frozen=True)
class RenderOptions:
    style: Style = Style.MATRIX
    seed: int = 42
    size: int = 1600
    density: float = 1.0
    foreground: str = "#22ff94"
    background: str = "#020811"

    def __post_init__(self) -> None:
        if self.style not in tuple(Style):
            raise ValueError("Choose matrix or points.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer.")
        if type(self.size) is not int or not 256 <= self.size <= 2048:
            raise ValueError("Long edge must be 256 to 2048 pixels.")
        if not 0.25 <= self.density <= 2:
            raise ValueError("Density must be between 0.25 and 2.")
        for color in (self.foreground, self.background):
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
                raise ValueError("Use #RRGGBB colors.")
        if self.foreground.lower() == self.background.lower():
            raise ValueError("Choose different foreground and background colors.")


@dataclass(frozen=True)
class Features:
    size: tuple[int, int]
    tone: FloatArray
    coverage: FloatArray
    options: RenderOptions


@dataclass(frozen=True)
class Particles:
    size: tuple[int, int]
    options: RenderOptions
    x: NDArray[np.int32]
    y: NDArray[np.int32]
    opacity: FloatArray
    sprite: ByteArray


def _pitch(options: RenderOptions) -> tuple[int, int]:
    scale = 1 / sqrt(options.density)
    if options.style == Style.MATRIX:
        return max(5, round(6 * scale)), max(7, round(8 * scale))
    step = round(4 * scale)
    return step, step


def extract_features(
    image: Image.Image, alpha: FloatArray, options: RenderOptions
) -> Features:
    """Reduce premultiplied light and coverage to one sample per cell."""
    w, h = image.size
    if min(w, h) < 1 or max(w, h) > 4 * min(w, h) or w * h > 16_000_000:
        raise ValueError("Expected a portrait up to 16 MP and 4:1 aspect ratio.")
    if (
        alpha.dtype != np.float32
        or alpha.shape != (h, w)
        or not np.isfinite(alpha).all()
        or alpha.min() < 0
        or alpha.max() > 1
    ):
        raise ValueError("Expected finite alpha in [0, 1] matching the portrait.")
    scale = options.size / max(w, h)
    size = round(w * scale), round(h * scale)
    dx, dy = _pitch(options)
    grid = size[0] // dx, size[1] // dy
    coverage = np.asarray(
        Image.fromarray(alpha).resize(grid, Image.Resampling.BILINEAR), np.float32
    )
    light = np.asarray(image.convert("L"), np.float32) / np.float32(255)
    light *= alpha
    luma = np.asarray(
        Image.fromarray(light).resize(grid, Image.Resampling.BILINEAR), np.float32
    )
    luma = np.divide(luma, np.maximum(coverage, 1e-5), dtype=np.float32)
    blur = ImageFilter.GaussianBlur(3)

    def smooth(a: FloatArray) -> FloatArray:
        return np.asarray(
            Image.fromarray(np.rint(a * 255).astype(np.uint8)).filter(blur),
            np.float32,
        ) / np.float32(255)

    local = smooth(luma)
    rim = np.maximum(coverage - smooth(coverage), 0)
    # Local contrast keeps dark features distinct at reduced display sizes.
    tone = np.clip(
        0.05 + 0.92 * luma**1.18 + 1.18 * (luma - local) + 0.68 * rim, 0.025, 1
    )
    return Features(size, tone.astype(np.float32), coverage, options)


def sample(features: Features) -> Particles:
    """Drop cells by coverage and tone. Keep aligned columns for digits."""
    options = features.options
    rng = np.random.default_rng(options.seed)
    w, h = features.size
    dx, dy = _pitch(options)
    rows, cols = features.tone.shape
    if (cols, rows) != (w // dx, h // dy) or max(w, h) > 2048:
        raise ValueError("Unexpected sample grid.")
    probability = np.sqrt(features.coverage) * (0.96 + 0.04 * features.tone)
    row, col = np.nonzero(rng.random((rows, cols)) < probability)
    count = len(row)
    x = col * dx + (w - cols * dx + dx) // 2
    y = row * dy + (h - rows * dy + dy) // 2
    value = features.tone[row, col]
    if options.style == Style.POINTS:
        jitter = max(1, dx // 4)
        x += rng.integers(-jitter, jitter + 1, count)
        y += rng.integers(-jitter, jitter + 1, count)
        sprite = np.clip(value * 3 + rng.uniform(-0.4, 0.7, count), 0, 3).astype(
            np.uint8
        )
    else:
        value = value * rng.uniform(0.92, 1.08, cols)[col]
        sprite = rng.integers(0, 2, count, dtype=np.uint8)
    gain = rng.uniform(0.91, 1.09, count)
    opacity = np.clip(value * gain * np.sqrt(features.coverage[row, col]), 0, 1)
    return Particles(
        (w, h),
        options,
        x.astype(np.int32),
        y.astype(np.int32),
        opacity.astype(np.float32),
        sprite,
    )


def _sprites(options: RenderOptions) -> ByteArray:
    dx, dy = _pitch(options)
    if options.style == Style.POINTS:
        y, x = np.mgrid[:dy, :dx]
        r = np.hypot(y - dy // 2, x - dx // 2)
        return np.stack(
            [
                np.clip(dx * factor + 0.5 - r, 0, 1) * 255
                for factor in (0.20, 0.28, 0.35, 0.42)
            ]
        ).astype(np.uint8)
    # Original binary strokes at 4x resolution. No font files required.
    digits: list[ByteArray] = []
    for bit in (0, 1):
        tile = Image.new("L", (dx * 4, dy * 4))
        draw = ImageDraw.Draw(tile)
        right, bottom = dx * 4 - 4, dy * 4 - 7
        stroke = max(4, round(dx * 0.69))
        if bit:
            draw.line([(4, dy + 2), (dx * 2, 3), (dx * 2, bottom)], 255, stroke)
            draw.line([(4, bottom), (right, bottom)], 255, stroke)
        else:
            draw.rounded_rectangle(
                (3, 2, right, bottom), radius=dx, outline=255, width=stroke
            )
        digits.append(np.asarray(tile.resize((dx, dy), Image.Resampling.LANCZOS)))
    return np.stack(digits)


def rasterize_indexed(particles: Particles) -> Image.Image:
    """Stamp light sprites and colorize a two-scale bloom."""
    options = particles.options
    w, h = particles.size
    sprites = _sprites(options)
    _, dy, dx = sprites.shape
    canvas = np.zeros((h + dy, w + dx), dtype=np.uint8)
    for j in range(dy):
        for i in range(dx):
            light = (sprites[particles.sprite, j, i] * particles.opacity).astype(
                np.uint8
            )
            np.maximum.at(canvas, (particles.y + j, particles.x + i), light)
    base = Image.fromarray(canvas[dy // 2 : dy // 2 + h, dx // 2 : dx // 2 + w])
    near = base.filter(ImageFilter.GaussianBlur(dx * 0.38))
    far = base.filter(ImageFilter.GaussianBlur(dx * 1.6))
    bloom = ImageChops.add(near, far, scale=0.93)
    result = ImageChops.add(base, bloom, scale=1.1)

    result.putpalette(light_palette(options))
    return result


def light_palette(options: RenderOptions, levels: int = 256) -> bytes:
    """Map light to a fixed background, foreground and highlight ramp."""
    bg = np.array(list(bytes.fromhex(options.background[1:])))
    fg = np.array(list(bytes.fromhex(options.foreground[1:])))
    ramp = np.linspace(0, 1, levels)[:, None]
    colors = bg + (fg - bg) * np.minimum(ramp * 1.45, 1)
    colors += (255 - fg) * np.maximum(0, (ramp - 0.7) / 0.3) ** 1.5
    return colors.clip(0, 255).astype(np.uint8).tobytes()


def rasterize(particles: Particles) -> Image.Image:
    """Return the static RGB artwork."""
    return rasterize_indexed(particles).convert("RGB")


def render(
    image: Image.Image, alpha: FloatArray, options: RenderOptions = RenderOptions()
) -> Image.Image:
    """Reconstruct a portrait from the in-memory result of PortraitMatte.matte."""
    return rasterize(sample(extract_features(image, alpha, options)))
