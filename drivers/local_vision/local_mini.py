"""Own one local Mini process and release its Metal allocations at the end of a run."""

from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.request import urlopen

from .memory_pressure import footprint, pressure_reason, require_headroom


@contextmanager
def local_mini(directory, adapter=None):
    directory = Path(directory).expanduser()
    server = directory / "llama-b12973" / "llama-server"
    models = list(directory.glob("*/Inkling-2-Mini-IQ4_NL.gguf"))
    if len(models) != 1:
        raise ValueError(f"Expected one Inkling-2-Mini-IQ4_NL.gguf under {directory}")
    [projector] = models[0].parent.glob("mmproj*.gguf")
    require_headroom()
    with socket.socket() as address:
        address.bind(("127.0.0.1", 0))
        port = address.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        server,
        "-m",
        models[0],
        "--mmproj",
        projector,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "4096",
        "-np",
        "1",
        "--jinja",
    ]
    if adapter is not None:
        command.extend(["--lora", Path(adapter).expanduser().resolve(strict=True)])
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=sys.stderr)
    done = threading.Event()

    def guard():
        while not done.wait(0.5) and proc.poll() is None:
            if (
                pressure_reason()
                or sys.platform == "darwin"
                and footprint(proc.pid) > 23.5 * 1024**3
            ):
                print("Local model stopped at the memory limit.", file=sys.stderr)
                proc.terminate()
                return

    watcher = threading.Thread(target=guard)
    watcher.start()
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Local model exited during startup ({proc.returncode})"
                )
            try:
                with urlopen(url + "/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError("Local model did not start")
        if adapter is not None:
            with urlopen(url + "/lora-adapters", timeout=3) as response:
                loaded = json.load(response)
            expected = Path(adapter).expanduser().resolve()
            if not any(
                Path(item["path"]).resolve() == expected and item["scale"] == 1
                for item in loaded
            ):
                raise RuntimeError(
                    "The local server did not activate the requested adapter"
                )
        yield url
    finally:
        done.set()
        watcher.join()
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
