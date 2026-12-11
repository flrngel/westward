"""Identify the OpenCV binary actually operating the vehicle cameras."""

import base64
import hashlib
import os
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import cv2

HEADLESS = "opencv-python-headless"
VERSION = "4.14.0.94"


def fast_camera():
    backend = os.environ.get("WESTWARD_CAMERA_ENGINE", "opencv")
    if backend == "opencv":
        return False
    if backend != "mlx-fp32" or any(os.getenv(k) != "0" for k in ("MLX_ENABLE_TF32", "MLX_CONV_WINOGRAD")):
        raise ValueError("Use mlx-fp32 with MLX_ENABLE_TF32=0 and MLX_CONV_WINOGRAD=0 before launch")
    return True


@lru_cache(maxsize=1)
def camera_runtime():
    # opencv-python and opencv-python-headless both install cv2. Querying
    # either distribution's version alone does not identify the loaded binary.
    dist = metadata.distribution(HEADLESS)
    if not getattr(cv2, "__file__", None):
        raise RuntimeError(
            "OpenCV has no native module. Repair the recorder environment with --exact --reinstall-package opencv-python-headless."
        )
    root = Path(cv2.__file__).resolve().parent
    entries = [
        f
        for f in dist.files or ()
        if str(f).replace("\\", "/").startswith("cv2/cv2.")
        and str(f).endswith((".so", ".pyd"))
        and f.hash
        and f.hash.mode == "sha256"
    ]
    if len(entries) != 1 or dist.version != VERSION:
        raise RuntimeError(f"Install the recorder's {HEADLESS}=={VERSION} camera wheel")
    f = entries[0]
    with (root / Path(f).name).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
    actual = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    if actual != f.hash.value or cv2.__version__ != VERSION.rsplit(".", 1)[0]:
        raise RuntimeError(
            f"The installed cv2 binary is OpenCV {cv2.__version__}, inconsistent with the expected headless wheel. Use the recorder's uv script environment."
        )
    result = dict(
        distribution=HEADLESS,
        version=dist.version,
        loadedVersion=cv2.__version__,
        extensionSHA256=digest.hex(),
    )
    if fast_camera():
        from .mlx_detector import SOURCE
        result.update(detector="mlx-fp32", graphSHA256=SOURCE, mlx=metadata.version("mlx"),
                      onnx=metadata.version("onnx"), ort=metadata.version("onnxruntime"),
                      surfaceWorkers=8, tf32=False, winograd=False)
    return result
