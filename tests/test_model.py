import hashlib
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch

import pytest

from gitghost import model


def test_download_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cache" / "model"
    data = b"fixture"
    monkeypatch.setattr(model, "SIZE", len(data))
    monkeypatch.setattr(model, "SHA256", hashlib.sha256(data).hexdigest())
    with (
        patch.object(model, "model_path", return_value=path),
        patch.object(model, "urlopen") as request,
    ):
        request.return_value.geturl.return_value = model.URL
        request.return_value.read.return_value = data
        assert model.download_model().read_bytes() == data
        assert model.download_model() == path
        request.assert_called_once_with(model.URL, timeout=60)
        path.write_bytes(b"corrupt")
        assert model.download_model().read_bytes() == data


@pytest.mark.parametrize("interrupted", [True, False])
def test_bad_download(tmp_path: Path, interrupted: bool) -> None:
    path = tmp_path / "model"
    with (
        patch.object(model, "model_path", return_value=path),
        patch.object(model, "urlopen") as request,
    ):
        request.return_value.geturl.return_value = model.URL
        if interrupted:
            request.return_value.read.side_effect = IncompleteRead(b"partial")
        else:
            request.return_value.read.return_value = b"damaged"
        with pytest.raises(OSError if interrupted else ValueError):
            model.download_model()
    assert not list(tmp_path.iterdir())


def test_concurrent_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / "model"
    data = b"valid data"
    monkeypatch.setattr(model, "SIZE", len(data))
    monkeypatch.setattr(model, "SHA256", hashlib.sha256(data).hexdigest())
    barrier = Barrier(2)

    def read(size: int) -> bytes:
        barrier.wait(timeout=10)
        return data[:size]

    with (
        patch.object(model, "model_path", return_value=path),
        patch.object(model, "urlopen") as request,
    ):
        request.return_value.geturl.return_value = model.URL
        request.return_value.read.side_effect = read
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(model.download_model) for _ in range(2)]
            assert [job.result() for job in jobs] == [path, path]
    assert list(tmp_path.iterdir()) == [path]
    assert model.verified_model(path) == data
