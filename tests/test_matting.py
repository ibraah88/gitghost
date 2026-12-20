from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from gitghost.matting import PortraitMatte, load_image, prepare, restore


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_input_modes(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "image.png"
    Image.new(mode, (12, 20)).save(path)
    image = load_image(path)
    assert image.mode == "RGBA"
    assert image.size == (12, 20)


def test_orientation(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "image.jpg"
    Image.new("RGB", (24, 32)).save(path, exif=exif)
    image = load_image(path)
    assert image.size == (32, 24)
    assert "exif" not in image.info


@pytest.mark.parametrize("case", ["broken", "gif", "wide", "large"])
def test_invalid_input(tmp_path: Path, case: str) -> None:
    path = tmp_path / "image.png"
    if case == "broken":
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
    elif case == "gif":
        Image.new("RGB", (10, 10)).save(path, "GIF")
    else:
        Image.new("1", (401, 100) if case == "wide" else (4001, 4000)).save(path)
    with pytest.raises(ValueError):
        load_image(path)


@pytest.mark.parametrize("size", [(100, 157), (157, 100), (400, 100)])
def test_tensor(size: tuple[int, int]) -> None:
    tensor, (w, h) = prepare(Image.new("RGBA", size, (0, 255, 128, 255)))
    assert w / h == pytest.approx(size[0] / size[1], abs=0.005)
    assert tensor.dtype == np.float32
    assert tensor.shape[:2] == (1, 3)
    assert all(n % 32 == 0 and n <= 1024 for n in tensor.shape[2:])
    assert tensor[0, :, 0, 0].tolist() == pytest.approx([-1, 1, 1 / 255], abs=1e-6)


def test_alpha_combination() -> None:
    image = Image.new("RGBA", (4, 1), (255, 0, 0, 128))
    image.putpixel((3, 0), (0, 0, 0, 0))
    y = np.array([[[[-1, 0.3234, 2, 1, 1]]]], dtype=np.float32)
    result = restore(y, image.size, image)
    np.testing.assert_allclose(
        result, [[0, 0.3234 * 128 / 255, 128 / 255, 0]], rtol=1e-6
    )
    y.fill(np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        restore(y, image.size, image)


def test_missing_model_never_downloads(tmp_path: Path) -> None:
    with (
        patch("gitghost.model.urlopen") as request,
        pytest.raises(ValueError, match="models download"),
    ):
        PortraitMatte(tmp_path / "missing")
    request.assert_not_called()


def test_grayscale_16bit(tmp_path: Path) -> None:
    path = tmp_path / "gray.png"
    Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)).save(path)
    assert load_image(path).getchannel("R").tobytes() == bytes([0, 128, 255])


def test_16bit_transparency_key(tmp_path: Path) -> None:
    path = tmp_path / "key.png"
    Image.fromarray(np.array([[0, 32768, 32769]], dtype=np.uint16)).save(
        path, transparency=32768
    )
    assert load_image(path).getchannel("A").tobytes() == bytes([255, 0, 255])


@pytest.mark.parametrize("kind", ["JPEG", "PNG"])
def test_truncated_image(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "damaged"
    Image.new("RGB", (64, 64), "orange").save(path, kind)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="Cannot read image"):
        load_image(path)


def test_invalid_exif(tmp_path: Path) -> None:
    path = tmp_path / "metadata.png"
    Image.new("RGB", (16, 16)).save(path, exif=b"Exif\0\0garbage")
    with pytest.raises(ValueError, match="Cannot read image"):
        load_image(path)
