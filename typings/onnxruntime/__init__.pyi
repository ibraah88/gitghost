"""Subset of ONNX Runtime 1.32 used by the CPU model (untyped wheel)."""

import numpy as np
from numpy.typing import NDArray

def disable_telemetry_events() -> None: ...

class SessionOptions:
    intra_op_num_threads: int

class NodeArg:
    name: str
    type: str
    shape: list[str | int | None]

class InferenceSession:
    def __init__(
        self, path_or_bytes: bytes, sess_options: SessionOptions, providers: list[str]
    ) -> None: ...
    def get_inputs(self) -> list[NodeArg]: ...
    def get_outputs(self) -> list[NodeArg]: ...
    def run(
        self, output_names: None, input_feed: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]: ...
