"""Cinematic contract independent of model downloads."""

import base64
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import GifImagePlugin, Image
from typer.testing import CliRunner

from gitghost.banner import BannerOptions
from gitghost.cinematic import GLYPHS, MAX_BYTES, Cinematic, generate_cinematic
from gitghost.cli import app


def test_glyph_provenance() -> None:
    rgb = np.full((360, 400, 3), 0.4, np.float32)
    alpha = np.ones((360, 400), np.float32)
    bg = Image.new("RGB", (552, 360))
    for raw in [b"x", bytes(range(256)) * 32]:
        code = base64.b64encode(raw)
        scene = Cinematic(rgb, alpha, code, 42)
        assert base64.b64decode(code, validate=True) == raw
        assert not scene.indices.flags.writeable and not scene.chars.flags.writeable
        assert len(np.unique(scene.indices)) == min(GLYPHS, len(code))
        expected = bytes(code[int(i)] for i in scene.indices)
        assert scene.chars.tobytes() == expected
        assert len(np.unique(scene.parent)) == GLYPHS
        for t in (26, 44, 60, 78, 91):
            x, y, d = scene.motion(t)
            assert np.isfinite(x + y + d).all()
            assert scene.chars.tobytes() == expected
        assert scene.digital(26, bg).tobytes() == scene.digital(91, bg).tobytes()
        rain = scene.digital(60, bg).tobytes()
        assert rain != bg.tobytes()
        scene.stroke[scene.rain[scene.parent] == 0] = 0
        assert scene.digital(60, bg).tobytes() == rain
        scene.stroke.fill(0)
        assert all(
            scene.digital(t, bg).tobytes() == bg.tobytes() for t in (26, 44, 60, 78)
        )
        again = Cinematic(rgb, alpha, code, 42)
        np.testing.assert_array_equal(again.indices, scene.indices)
        assert again.digital(60, bg).tobytes() == rain


@pytest.mark.parametrize("kind", ["JPEG", "PNG"])
def test_original_bytes(tmp_path: Path, kind: str) -> None:
    src = tmp_path / "in"
    image = Image.new("RGB", (90, 120), "orange")
    image.save(src, kind)
    dest = tmp_path / "art.png"
    opts = BannerOptions("GitGhost", width=720, height=240)
    with (
        patch("gitghost.cinematic.PortraitMatte") as engine,
        patch("gitghost.cinematic.Cinematic", wraps=Cinematic) as sample,
    ):
        engine.return_value.matte.return_value = (
            image.convert("RGBA"),
            np.ones((120, 90), np.float32),
        )
        generate_cinematic(src, dest, opts)
        snapshot = engine.return_value.matte.call_args.args[0]
        assert isinstance(snapshot, BytesIO) and snapshot.getvalue() == src.read_bytes()
        assert (
            base64.b64decode(sample.call_args.args[2], validate=True)
            == src.read_bytes()
        )
        with Image.open(dest) as result:
            assert result.size == (720, 240)
        with pytest.raises(ValueError, match="already exists"):
            generate_cinematic(src, dest, opts)
        engine.return_value.matte.assert_called_once()
        with (
            patch.object(GifImagePlugin, "getdata", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            generate_cinematic(src, tmp_path / "abort.gif", opts)
        assert not (tmp_path / "abort.gif").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--motion", "flow"],
        ["--layout", "minimal"],
        ["--background", "#aaaaaa"],
        ["--foreground", "#123456"],
        ["--seed", "-1"],
        ["--width", "0"],
        ["--height", "541"],
    ],
)
def test_bad_options(args: list[str], tmp_path: Path) -> None:
    with patch("gitghost.cinematic.PortraitMatte") as engine:
        result = CliRunner().invoke(
            app,
            [
                "generate",
                "x.jpg",
                "--style",
                "cinematic",
                "--name",
                "Ghost",
                "-o",
                str(tmp_path / "out.gif"),
                *args,
            ],
        )
        assert result.exit_code == 1
        engine.assert_not_called()


def test_bounds(tmp_path: Path) -> None:
    opts = BannerOptions("Demo")
    src = tmp_path / "in.png"
    out = tmp_path / "out.gif"
    with src.open("wb") as stream:
        stream.truncate(MAX_BYTES + 1)
    with pytest.raises(ValueError, match="64 MiB"):
        generate_cinematic(src, out, opts)
    src.write_bytes(b"input")
    with patch("gitghost.cinematic.PortraitMatte") as engine:
        engine.return_value.matte.return_value = (
            Image.new("RGBA", (20, 20)),
            np.zeros((20, 20), np.float32),
        )
        with pytest.raises(ValueError, match="foreground"):
            generate_cinematic(src, out, opts)
    for value in (0.0, float("nan")):
        with pytest.raises(ValueError):
            Cinematic(
                np.ones((360, 400, 3), np.float32),
                np.full((360, 400), value, np.float32),
                b"YWJj",
                42,
            )
    assert not out.exists()


def test_indexed_export_matches_tiles(tmp_path: Path) -> None:
    from gitghost.banner_export import write_tiles

    canvas = Image.new("P", (20, 14))
    canvas.putpalette(bytes(i for i in range(256) for _ in range(3)))
    tiles = [Image.new("L", (10, 10), value) for value in (0, 254, 254, 0)]
    tiles[2].putpixel((3, 4), 2)
    output = tmp_path / "tiles.gif"
    write_tiles(output, canvas, (5, 2), tiles, 15)
    with Image.open(output) as gif:
        for i, tile in enumerate(tiles):
            gif.seek(i)
            expected = Image.new("L", canvas.size)
            expected.paste(tile, (5, 2))
            assert gif.convert("RGB").tobytes() == expected.convert("RGB").tobytes()


def test_still_matches_stationary_phases() -> None:
    rgb = np.full((360, 400, 3), 0.4, np.float32)
    alpha = np.ones((360, 400), np.float32)
    scene = Cinematic(rgb, alpha, b"YWJj", 42)
    for t in (*range(8, 33), *range(90, 109)):
        x, y, drift = scene.motion(t)
        np.testing.assert_array_equal(x, scene.x)
        np.testing.assert_array_equal(y, scene.y)
        assert not drift.any()


def test_source_size_change(tmp_path: Path) -> None:
    src = tmp_path / "input.jpg"
    src.write_bytes(b"partial")
    with (
        patch("gitghost.cinematic.os.fstat") as stat,
        patch("gitghost.cinematic.PortraitMatte") as engine,
    ):
        stat.return_value.st_size = 8
        with pytest.raises(ValueError, match="size changed"):
            generate_cinematic(src, tmp_path / "out.gif", BannerOptions("Test"))
        engine.assert_not_called()


def test_missing_input(tmp_path: Path) -> None:
    with patch("gitghost.cinematic.PortraitMatte") as engine:
        result = CliRunner().invoke(
            app,
            [
                "generate",
                str(tmp_path / "missing.png"),
                "--style",
                "cinematic",
                "--name",
                "Demo",
                "-o",
                str(tmp_path / "result.gif"),
            ],
        )
        assert result.exit_code == 1 and "missing.png" in result.output
        engine.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_disk_full_during_export(tmp_path: Path) -> None:
    import errno

    from gitghost.banner_export import write_tiles

    canvas = Image.new("P", (20, 14))
    canvas.putpalette(bytes(768))
    output = tmp_path / "render.gif"
    tiles = [Image.new("L", canvas.size, i) for i in range(2)]
    with (
        patch.object(
            GifImagePlugin,
            "getdata",
            side_effect=[[b"partial"], OSError(errno.ENOSPC, "No space left")],
        ),
        pytest.raises(OSError, match="No space"),
    ):
        write_tiles(output, canvas, (0, 0), tiles, 15)
    assert not output.exists()
    with (
        patch.object(Path, "open", side_effect=PermissionError("Permission denied")),
        pytest.raises(PermissionError),
    ):
        write_tiles(output, canvas, (0, 0), tiles, 15)
    assert not output.exists()
