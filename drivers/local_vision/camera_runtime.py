"""Identify the OpenCV binary actually operating the vehicle cameras."""

import base64
import hashlib
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import cv2

HEADLESS = "opencv-python-headless"
VERSION = "4.14.0.94"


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
    return dict(
        distribution=HEADLESS,
        version=dist.version,
        loadedVersion=cv2.__version__,
        extensionSHA256=digest.hex(),
    )
