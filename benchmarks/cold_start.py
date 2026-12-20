"""Measure fresh CLI processes on macOS/Linux. Use the active GitGhost environment."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

BANNER = [
    "generate",
    "--style",
    "cinematic",
    "--name",
    "GitGhost",
    "--subtitle",
    "Bring your GitHub banner to life with computer vision and local AI.",
    "--tagline",
    "COMPUTER VISION · BASE64 · PROCEDURAL GRAPHICS",
]


def run(path: Path) -> None:
    jobs = {
        "version": ["--version"],
        "matte": ["matte"],
        "matrix": ["render", "--style", "matrix"],
        "points": ["render", "--style", "points"],
        "ghost": ["animate", "--motion", "ghost"],
        "flow": ["animate", "--motion", "flow"],
        "pulse": ["animate", "--motion", "pulse", "--style", "points"],
        "still": BANNER,
        "hero": BANNER,
    }
    for name, args in jobs.items():
        digest = None
        with TemporaryDirectory() as folder:
            for i in range(5 if name == "hero" else 3):
                suffix = (
                    ".gif" if name in {"ghost", "flow", "pulse", "hero"} else ".png"
                )
                target = Path(folder) / f"{i}{suffix}"
                command = ["gitghost", *args]
                if name != "version":
                    command.extend([str(path), "-o", str(target)])
                start = perf_counter()
                with subprocess.Popen(command, stdout=subprocess.DEVNULL) as child:
                    _, status, usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(status)
                    if child.returncode:
                        raise RuntimeError(f"{name} exited with {child.returncode}")
                elapsed = perf_counter() - start
                size = 0
                if name != "version":
                    size = target.stat().st_size
                    with target.open("rb") as stream:
                        current = hashlib.file_digest(stream, "sha256").digest()
                    if digest is not None and current != digest:
                        raise RuntimeError(f"{name} output changed between runs")
                    digest = current
                    target.unlink()
                print(
                    json.dumps(
                        dict(
                            job=name,
                            run=i + 1,
                            ms=round(elapsed * 1000, 1),
                            peak_mib=round(
                                usage.ru_maxrss
                                / (1048576 if sys.platform == "darwin" else 1024),
                                1,
                            ),
                            file_bytes=size,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
