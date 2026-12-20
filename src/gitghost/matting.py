"""Single-portrait local matting with a reusable MODNet session."""

import os
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from gitghost.model import model_path, verified_model

type FloatArray = NDArray[np.float32]


def load_image(path: Path | BytesIO) -> Image.Image:
    try:
        with Image.open(path, formats=("JPEG", "PNG")) as source:
            w, h = source.size
            if w * h > 16_000_000 or max(w, h) > 8192 or max(w, h) > 4 * min(w, h):
                raise ValueError(
                    "Image exceeds 16 MP, 8192 pixels per side or 4:1 aspect ratio."
                )
            if getattr(source, "is_animated", False):
                raise ValueError("Use a single-frame JPEG or PNG.")
            oriented = ImageOps.exif_transpose(source)
            if oriented.mode == "I;16":
                # Compare the transparency key before reducing precision.
                gray = np.asarray(oriented)
                image = Image.fromarray((gray >> 8).astype(np.uint8)).convert("RGBA")
                key = oriented.info.get("transparency")
                if isinstance(key, int):
                    image.putalpha(
                        Image.fromarray((gray != key).astype(np.uint8) * 255)
                    )
            else:
                image = oriented.convert("RGBA")
            # Do not propagate embedded source metadata such as GPS tags.
            image.info.clear()
            return image
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(
            "Cannot read image. Use a valid, accessible JPEG or PNG."
        ) from exc


def prepare(image: Image.Image) -> tuple[FloatArray, tuple[int, int]]:
    w, h = image.size
    scale = min(512 / min(w, h), 1024 / max(w, h))
    width, height = round(w * scale), round(h * scale)
    # Neutralize hidden RGB before resampling. Pad the bottom and right only.
    rgb = Image.new("RGB", image.size, (128, 128, 128))
    rgb.paste(image, mask=image.getchannel("A"))
    pixels = np.asarray(rgb.resize((width, height), Image.Resampling.BILINEAR))
    padded = np.pad(pixels, ((0, -height % 32), (0, -width % 32), (0, 0)), mode="edge")
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 127.5
    tensor -= 1
    return tensor, (width, height)


def restore(
    prediction: FloatArray, size: tuple[int, int], image: Image.Image
) -> FloatArray:
    width, height = size
    if not np.isfinite(prediction).all():
        raise ValueError("MODNet returned non-finite alpha values.")
    cropped = Image.fromarray(prediction[0, 0, :height, :width])
    alpha = np.array(
        cropped.resize(image.size, Image.Resampling.BILINEAR), dtype=np.float32
    )
    np.clip(alpha, 0, 1, out=alpha)
    alpha *= np.asarray(image.getchannel("A"), dtype=np.float32) / 255
    return alpha


class PortraitMatte:
    """Reuse a CPU session across portraits. Input files are never downloaded."""

    def __init__(self, path: Path | None = None) -> None:
        data = verified_model(path or model_path())
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        import onnxruntime as ort
        from onnxruntime.capi.onnxruntime_pybind11_state import (
            Fail,
            InvalidArgument,
            RuntimeException,
        )

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        try:
            self._session = ort.InferenceSession(
                data, options, providers=["CPUExecutionProvider"]
            )
        except (RuntimeError, Fail, RuntimeException, InvalidArgument) as exc:
            raise RuntimeError("Cannot initialize MODNet on CPU.") from exc
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if (
            len(inputs) != 1
            or len(outputs) != 1
            or inputs[0].type != "tensor(float)"
            or outputs[0].type != "tensor(float)"
            or len(inputs[0].shape) != 4
            or inputs[0].shape[1] != 3
            or len(outputs[0].shape) != 4
            or outputs[0].shape[1] != 1
        ):
            raise ValueError("Unexpected MODNet input or output signature.")
        self._key = inputs[0].name

    def _infer(self, tensor: FloatArray) -> FloatArray:
        from onnxruntime.capi.onnxruntime_pybind11_state import (
            Fail,
            InvalidArgument,
            RuntimeException,
        )

        try:
            prediction = self._session.run(None, {self._key: tensor})[0]
        except (Fail, InvalidArgument, RuntimeException, RuntimeError) as exc:
            raise RuntimeError("MODNet CPU inference failed.") from exc
        if (
            prediction.shape != (1, 1, *tensor.shape[2:])
            or prediction.dtype != np.float32
        ):
            raise ValueError("Unexpected MODNet prediction shape or dtype.")
        return prediction

    def matte(self, path: Path | BytesIO) -> tuple[Image.Image, FloatArray]:
        """Return oriented RGBA and continuous float32 alpha in [0, 1]."""
        image = load_image(path)
        tensor, size = prepare(image)
        alpha = restore(self._infer(tensor), size, image)
        image.putalpha(Image.fromarray(np.rint(alpha * 255).astype(np.uint8)))
        return image, alpha
