"""Periodic particle motion and single-frame-at-a-time GIF output."""

from dataclasses import dataclass, replace
from enum import StrEnum
from math import cos, isfinite, tau
from pathlib import Path

import numpy as np
from PIL import GifImagePlugin

from gitghost.rendering import Particles, Style, rasterize_indexed


class Effect(StrEnum):
    PULSE = "pulse"
    FLOW = "flow"
    GHOST = "ghost"


@dataclass(frozen=True)
class AnimationOptions:
    effect: Effect = Effect.FLOW
    duration: int = 4
    fps: int = 15
    intensity: float = 1.0

    @property
    def frames(self) -> int:
        return self.duration * self.fps

    def __post_init__(self) -> None:
        if self.effect not in tuple(Effect):
            raise ValueError("Choose pulse, flow or ghost.")
        if type(self.duration) is not int or not 1 <= self.duration <= 6:
            raise ValueError("Duration must be 1–6 whole seconds.")
        if type(self.fps) is not int or not 5 <= self.fps <= 24 or self.frames > 120:
            raise ValueError("Use 5–24 fps and at most 120 frames.")
        if not 0 < self.intensity <= 1:
            raise ValueError("Intensity must be greater than zero and at most one.")


class Motion:
    """Evaluate absolute phases against a single sampled portrait."""

    def __init__(self, base: Particles, options: AnimationOptions) -> None:
        # Frames can share unchanged arrays without exposing writable aliases
        # or changing the caller's array flags.
        self.base = replace(
            base,
            x=base.x.view(),
            y=base.y.view(),
            opacity=base.opacity.view(),
            sprite=base.sprite.view(),
        )
        for array in (self.base.x, self.base.y, self.base.opacity, self.base.sprite):
            array.flags.writeable = False
        self.options = options
        w, h = base.size
        if max(w, h) > 1600:
            raise ValueError("Animation supports a long edge up to 1600 pixels.")
        rng = np.random.default_rng(base.options.seed)
        x = base.x.astype(np.float32) / w
        y = base.y.astype(np.float32) / h
        self.noise = rng.random(len(x), dtype=np.float32)
        if options.effect == Effect.PULSE:
            self.phase = np.hypot(x - 0.5, (y - 0.36) * h / w) * 1.5
        elif options.effect == Effect.FLOW:
            self.speed = rng.integers(1, 4, w).astype(np.float32)[base.x]
            self.phase = y + rng.random(w, dtype=np.float32)[base.x]
            self.strength = 0.45 + 0.55 * rng.random(w, dtype=np.float32)[base.x]
        else:
            # A slanted front releases the right edge first. Retain a core
            # of stationary particles even at maximum dispersion.
            self.phase = x + 0.16 * (y - 0.5) + 0.14 * np.sin(y * 10)
            self.dx = np.minimum(
                w * (0.12 + 0.05 * np.sin(y * 18) + 0.08 * self.noise),
                (w - 1 - base.x).astype(np.float32) * 0.95,
            )
            self.dy = h * (
                -0.065
                + 0.045 * np.sin(12 * y)
                + 0.09 * (rng.random(len(x), dtype=np.float32) - 0.5)
            )
            self.dy = np.maximum(self.dy, -0.95 * base.y.astype(np.float32))
            self.strength = rng.random(len(x), dtype=np.float32) + 0.58 * np.exp(
                -14 * ((x - 0.5) ** 2 + (y - 0.34) ** 2)
            )

    def at(self, phase: float) -> Particles:
        """Evaluate one cycle at normalized time, wrapping at one."""
        if not isfinite(phase):
            raise ValueError("Expected a finite phase.")
        t = phase % 1
        p = self.base
        amount = self.options.intensity
        if self.options.effect == Effect.PULSE:
            wave = np.cos(tau * (self.phase - 2 * t))
            glint = np.sin(tau * (self.noise + 3 * t))
            gain = 1 + amount * (0.24 * wave + 0.07 * glint)
        elif self.options.effect == Effect.FLOW:
            cascade = (0.5 + 0.5 * np.cos(tau * (self.phase - self.speed * t))) ** 9
            gain = 1 + amount * (1.25 * cascade * self.strength - 0.19)
            if p.options.style == Style.MATRIX:
                flip = self.noise < amount * cascade
                p = replace(p, sprite=p.sprite ^ flip.astype(np.uint8))
        else:
            envelope = (1 - cos(tau * t)) / 2
            front = np.clip((self.phase + 0.49 * envelope - 0.76) * 3, 0, 1)
            release = np.clip((front - self.strength) * 1.65, 0, 1)
            drift = amount * envelope * release**2 * (3 - 2 * release)
            x = p.x + np.rint(drift * self.dx).astype(np.int32)
            y = p.y + np.rint(drift * self.dy).astype(np.int32)
            p = replace(p, x=x, y=y.clip(0, p.size[1] - 1))
            gain = 1 - drift * (0.25 + 0.55 * self.noise)
        return replace(p, opacity=np.clip(p.opacity * gain, 0, 1).astype(np.float32))


def save_gif(motion: Motion, path: Path) -> None:
    """Stream Pillow's GIF blocks using the renderer's fixed global palette."""
    if path.suffix.lower() != ".gif":
        raise ValueError("Choose a .gif file.")
    stream = path.open("xb")
    try:
        with stream:
            fps = motion.options.fps
            count = motion.options.frames
            for i in range(count):
                frame = rasterize_indexed(motion.at(i / count))
                if i == 0:
                    header, _ = GifImagePlugin.getheader(frame, info={"loop": 0})
                    stream.writelines(header)
                # Round cumulative boundaries to GIF centiseconds.
                ticks = round(100 * (i + 1) / fps) - round(100 * i / fps)
                stream.writelines(GifImagePlugin.getdata(frame, duration=10 * ticks))
            stream.write(b";")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
