from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import GifImagePlugin, Image
from typer.testing import CliRunner

from gitghost.cli import app
from gitghost.motion import AnimationOptions, Effect, Motion, save_gif
from gitghost.rendering import (
    Particles,
    RenderOptions,
    Style,
    extract_features,
    rasterize,
    sample,
)


def portrait(style: Style = Style.MATRIX, alpha: int = 1) -> Particles:
    return sample(
        extract_features(
            Image.new("RGB", (48, 64), "gray"),
            np.full((64, 48), alpha, np.float32),
            RenderOptions(style=style, size=256),
        )
    )


@pytest.mark.parametrize("effect", Effect)
@pytest.mark.parametrize("style", Style)
def test_periodic_motion(effect: Effect, style: Style) -> None:
    base = portrait(style)
    for array in (base.x, base.y, base.opacity, base.sprite):
        array.flags.writeable = False
    options = AnimationOptions(effect)
    motion = Motion(base, options)
    other = Motion(portrait(style), options)
    for t in (0, 0.125, 0.5, 0.875):
        p = motion.at(t)
        for q in (motion.at(t + 1), other.at(t)):
            np.testing.assert_array_equal(p.x, q.x)
            np.testing.assert_array_equal(p.y, q.y)
            np.testing.assert_array_equal(p.sprite, q.sprite)
            np.testing.assert_array_equal(p.opacity, q.opacity)
        assert np.all((p.opacity >= 0) & (p.opacity <= 1))
        assert np.all((p.x >= 0) & (p.x < p.size[0]))
        assert np.all((p.y >= 0) & (p.y < p.size[1]))
        assert np.max(abs(p.x - base.x)) <= p.size[0] * 0.25 + 0.5
        assert np.max(abs(p.y - base.y)) <= p.size[1] * 0.16 + 0.5
    assert not np.array_equal(motion.at(0).opacity, motion.at(0.375).opacity)
    if effect == Effect.GHOST:
        np.testing.assert_array_equal(motion.at(0).x, base.x)
        assert np.any(motion.at(0.5).x != base.x)
    if effect == Effect.FLOW and style == Style.MATRIX:
        assert np.any(motion.at(0).sprite != base.sprite)
    np.testing.assert_allclose(
        motion.at(-1e-7).opacity, motion.at(0).opacity, atol=1e-5
    )


@pytest.mark.parametrize("fps", [15, 24])
def test_gif_timing_and_pixels(tmp_path: Path, fps: int) -> None:
    motion = Motion(portrait(), AnimationOptions(duration=1, fps=fps))
    path = tmp_path / "loop.gif"
    save_gif(motion, path)
    elapsed = 0
    with Image.open(path) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.format == "GIF" and gif.info["loop"] == 0 and gif.n_frames == fps
        for i in range(fps):
            gif.seek(i)
            elapsed += gif.info["duration"]
            assert abs(elapsed - 1000 * (i + 1) / fps) <= 5
            expected = rasterize(motion.at(i / fps))
            assert gif.convert("RGB").tobytes() == expected.tobytes()
        assert elapsed == 1000


@pytest.mark.parametrize("effect", Effect)
def test_empty_portrait(effect: Effect, tmp_path: Path) -> None:
    path = tmp_path / "empty.gif"
    save_gif(Motion(portrait(alpha=0), AnimationOptions(effect, 1, 5)), path)
    with Image.open(path) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.n_frames == 5
        gif.seek(4)
        assert gif.convert("RGB").getcolors() == [(192 * 256, (2, 8, 17))]


def test_export_safety(tmp_path: Path) -> None:
    path = tmp_path / "loop.gif"
    motion = Motion(portrait(), AnimationOptions(duration=1, fps=5))
    with (
        patch(
            "gitghost.motion.GifImagePlugin.getdata", side_effect=OSError("disk full")
        ),
        pytest.raises(OSError),
    ):
        save_gif(motion, path)
    assert not path.exists()
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        save_gif(motion, path)
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--fps", "25"),
        ("--fps", "4"),
        ("--duration", "0"),
        ("--duration", "7"),
        ("--intensity", "nan"),
        ("--intensity", "0"),
        ("--intensity", "1.1"),
        ("--size", "1601"),
        ("--motion", "invalid"),
        ("--seed", "-1"),
    ],
)
def test_invalid_cli(tmp_path: Path, flag: str, value: str) -> None:
    with patch("gitghost.matting.PortraitMatte") as engine:
        result = CliRunner().invoke(
            app, ["animate", "x.jpg", "-o", str(tmp_path / "x.gif"), flag, value]
        )
        assert result.exit_code in (1, 2)
        engine.assert_not_called()


def test_limits() -> None:
    assert AnimationOptions(duration=6, fps=20).frames == 120
    with pytest.raises(ValueError):
        AnimationOptions(duration=6, fps=24)


def test_animate_prepares_once(tmp_path: Path) -> None:
    path = tmp_path / "loop.gif"
    with (
        patch("gitghost.matting.PortraitMatte") as engine,
        patch("gitghost.cli.extract_features", wraps=extract_features) as features,
        patch("gitghost.cli.sample", wraps=sample) as sampled,
    ):
        engine.return_value.matte.return_value = (
            Image.new("RGBA", (24, 32), "gray"),
            np.ones((32, 24), np.float32),
        )
        result = CliRunner().invoke(
            app,
            [
                "animate",
                "photo.jpg",
                "--style",
                "points",
                "--motion",
                "pulse",
                "--duration",
                "1",
                "--fps",
                "5",
                "--size",
                "256",
                "-o",
                str(path),
            ],
        )
        assert result.exit_code == 0, result.output
        engine.return_value.matte.assert_called_once_with(Path("photo.jpg"))
        features.assert_called_once()
        sampled.assert_called_once()


def test_shared_frame_data_is_read_only() -> None:
    base = portrait()
    frame = Motion(base, AnimationOptions(Effect.PULSE)).at(0.25)
    for original, shared in (
        (base.x, frame.x),
        (base.y, frame.y),
        (base.sprite, frame.sprite),
    ):
        assert original.flags.writeable and np.shares_memory(original, shared)
        with pytest.raises(ValueError):
            shared[0] = 0


def test_interrupted_export(tmp_path: Path) -> None:
    path = tmp_path / "interrupted.gif"
    motion = Motion(portrait(), AnimationOptions(duration=1, fps=5))
    with (
        patch.object(motion, "at", side_effect=[motion.base, KeyboardInterrupt()]),
        pytest.raises(KeyboardInterrupt),
    ):
        save_gif(motion, path)
    assert not path.exists()
