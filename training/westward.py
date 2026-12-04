"""Blocking trainer client. Uses Python 3.10+ and the standard library."""
import base64
import binascii
import http.client
import json
import math
import socket
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Worker:
    url: str
    token: str = field(repr=False)


def load_workers(path):
    """Read the private manifest written by npm run workers."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get("version") != 1:
        raise ValueError("Unsupported worker manifest version")
    workers = [Worker(entry["url"].rstrip("/"), entry["token"]) for entry in manifest["workers"]]
    if not workers or len({worker.url for worker in workers}) != len(workers):
        raise ValueError("Supply at least one worker and a distinct operator URL per worker")
    return workers


@dataclass(frozen=True)
class Transition:
    observation: dict[str, bytes] = field(repr=False)
    episode_id: str
    frame: int
    time: float
    reward: float
    terminated: bool
    truncated: bool
    info: dict
    instruments: list | None = field(default=None, repr=False)
    itinerary: dict | None = field(default=None, repr=False)
    navigation: dict | None = field(default=None, repr=False)


class Experiment:
    """Give one instance exclusive control of one renderer. Never share it between threads."""

    def __init__(self, worker, timeout=60):
        self.worker = worker
        self.timeout = timeout
        self.episode_id = None
        self.frame = 0
        self.done = True
        self._pending = None
        self._outcome_unknown = False
        self._cameras = ()

    def reset(self, *, seed=0, cameras=("front-main",), **scenario):
        """Start a new episode. seed, scenario, and requested views go to the trainer endpoint."""
        if self._outcome_unknown:
            raise RuntimeError("Recover the outstanding request with retry_pending()")
        cameras = list(cameras)
        if not cameras or not all(isinstance(name, str) for name in cameras) or len(set(cameras)) != len(cameras):
            raise ValueError("Choose distinct camera names")
        return self._begin("reset", dict(scenario, seed=seed, cameras=cameras))

    def step(self, action, ticks=6, *, intents=None):
        """Hold one action for the requested number of 1/60 s ticks and collect the result."""
        if self._outcome_unknown:
            raise RuntimeError("Recover the outstanding request with retry_pending()")
        if self.done:
            raise RuntimeError("Call reset() before stepping a new or finished episode")
        payload = dict(episodeId=self.episode_id, expectedFrame=self.frame, ticks=ticks, action=action)
        if intents is not None:
            payload["intents"] = intents
        return self._begin("step", payload)

    def _begin(self, method, payload):
        payload["requestId"] = str(uuid.uuid4())
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        self._pending = method, body
        return self.retry_pending()

    def retry_pending(self):
        """Resend the identical request ID and body after a transport failure."""
        if self._pending is None:
            raise RuntimeError("No outstanding request")
        method, body = self._pending
        url = self.worker.url + "/operator/experiment/" + method
        headers = {"Authorization": "Bearer " + self.worker.token, "Content-Type": "application/json"}
        request = urllib.request.Request(url, data=body, headers=headers)
        self._outcome_unknown = True
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            # Retain the exact request for a retry even on an HTTP error. A
            # renderer can finish physics before the camera response fails.
            self._outcome_unknown = exc.code >= 500
            raise RuntimeError(f"{method} returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, socket.timeout, http.client.HTTPException, ConnectionError) as exc:
            raise ConnectionError(f"{method} outcome unknown. Restore the connection and call retry_pending().") from exc

        payload = json.loads(body)
        expected = tuple(payload["cameras"]) if method == "reset" else self._cameras
        if set(result["cameras"]) != set(expected):
            raise ValueError("Simulator returned a different camera set")
        images = {}
        for camera in expected:
            prefix, _, data = result["cameras"][camera].partition(",")
            if prefix != "data:image/jpeg;base64":
                raise ValueError(f"Unexpected image type in {camera}")
            try:
                images[camera] = base64.b64decode(data, validate=True)
            except binascii.Error as exc:
                raise ValueError(f"Invalid JPEG payload in {camera}") from exc
        row = Transition(images, result["episodeId"], result["frame"], result["time"], result["reward"],
                         result["terminated"], result["truncated"], result["info"],
                         result.get("instruments"), result.get("itinerary"), result.get("navigation"))
        if row.instruments is not None and len(row.instruments) != max(1, result["info"]["ticks"]):
            raise ValueError("Incomplete onboard sampling interval")
        if method == "reset":
            if row.frame != 0:
                raise ValueError("Reset returned a nonzero physics frame")
        else:
            delta = row.frame - self.frame
            if (row.episode_id != self.episode_id or not 1 <= delta <= payload["ticks"]
                    or (delta != payload["ticks"] and not (row.terminated or row.truncated))):
                raise ValueError("Step returned an inconsistent episode or physics frame")
        if not math.isfinite(row.reward):
            raise ValueError("Simulator returned a non-finite reward")
        self._pending = None
        self._outcome_unknown = False
        self._cameras = expected
        self.episode_id, self.frame = row.episode_id, row.frame
        self.done = row.terminated or row.truncated
        return row
