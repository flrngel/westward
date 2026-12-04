# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pillow>=11","opencv-python-headless>=4.8,<5","onnxruntime>=1.20,<2","huggingface_hub","numpy"]
# ///
"""Run the navigation-only policy via local llama.cpp, or compare the local D1 baseline."""

import argparse
import base64
from contextlib import nullcontext
import io
from functools import lru_cache
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.navigation_policy import ACTIONS, NavigationObservation
from drivers.local_vision.inkling_control import APPROACH_SPEED_DROP, WHEEL, actuate, joint_prompt
from drivers.local_vision.local_mini import local_mini
from drivers.local_vision.memory_pressure import require_headroom
from drivers.local_vision.sensor_harness import pack_cameras, CAMERA_TILES
from training.westward import Experiment, load_workers


@lru_cache(maxsize=2)
def media_marker(url):
    if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Expected a local inference server")
    with urllib.request.urlopen(url.rstrip("/") + "/props", timeout=5) as response:
        properties = json.load(response)
    return properties["media_marker"]


def mini_choice(url, media, prompt, recognition=False):
    marker = media_marker(url)
    # Match the answer boundary used by the training collator. Apply the grammar
    # only after the assistant text marker, where the first scored letter belongs.
    rendered = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|>"
        + marker
        + "<|end_message|><|message_user|><|content_text|>"
        + prompt
        + "<|end_message|><|message_model|><|content_text|>"
    )
    payload = {
        "prompt": {
            "prompt_string": rendered,
            "multimodal_data": [base64.b64encode(media).decode()],
        },
        "temperature": 0,
        "n_predict": 1 if recognition else 3,
        "grammar": "root ::= [A-E]" if recognition else "root ::= [A-H] [a-m]",
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.load(response)["content"].strip()


def d1_model(checkpoint=None):
    from drivers.local_vision.drive import MODEL, REVISION
    from huggingface_hub import snapshot_download
    import mlx.core as mx
    from mlx_vlm import load

    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(128 * 1024**2)
    model = load(
        str(checkpoint) if checkpoint else snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
            local_files_only=True,
        )
    )[0]
    if checkpoint:
        from drivers.local_vision import forward_motion
        marker = Path(checkpoint) / forward_motion.MARKER
        if marker.exists():
            from drivers.local_vision import camera_context
            proof = json.loads(marker.read_text())
            contract = proof.get("contract")
            if contract == camera_context.CONTRACT:
                motion_hash = hashlib.sha256(Path(forward_motion.__file__).read_bytes()).hexdigest()
                if (
                    proof.get("contextSourceSha256") != camera_context.source_hashes()
                    or proof.get("transformSourceSha256") != motion_hash
                ):
                    raise ValueError("Installed context estimator differs from the trained sensor contract")
                model._westward_context_input = True
            elif contract != forward_motion.CONTRACT:
                raise ValueError("Unknown D1 camera-input contract")
            model._westward_motion_input = True
    return model


def d1_input(model, media, prompt):
    if getattr(model, "_westward_motion_input", False):
        from drivers.local_vision.forward_motion import model_input
        media, prompt = model_input(media, prompt)
    if getattr(model, "_westward_context_input", False):
        from drivers.local_vision.camera_context import add_context
        media, prompt = add_context(media, prompt)
    return media, prompt


def d1_choice(model, media, prompt):
    media, prompt = d1_input(model, media, prompt)
    return d1_prepared_choice(model, media, prompt)


def d1_prepared_choice(model, media, prompt):
    from PIL import Image

    query = {
        "maneuver": {
            "type": "choice",
            "instructions": "Select the maneuver.",
            "criteria": ACTIONS,
        },
        "rack": {
            "type": "choice",
            "instructions": "Select the requested rack target.",
            "criteria": {k: str(v) for k, v in WHEEL.items()},
        },
    }
    with Image.open(io.BytesIO(media)) as pic:
        answer = model.system_one({"task": prompt}, query, media=[pic.convert("RGB")])[
            "answers"
        ]
    return answer["maneuver"]["choice"] + answer["rack"]["choice"]


def d1_control_choice(model, media, prompt):
    from PIL import Image

    query = {
        "control": {
            "type": "choice",
            "instructions": prompt,
            "criteria": {
                "A": "facing STOP",
                "B": "no facing control",
                "C": "red",
                "D": "amber",
                "E": "green",
            },
        }
    }
    with Image.open(io.BytesIO(media)) as pic:
        return model.system_one({"task": prompt}, query, media=[pic.convert("RGB")])[
            "answers"
        ]["control"]["choice"]


def model_endpoint(args):
    if args.d1_dir and args.model != 'd1':
        raise ValueError('--d1-dir requires --model d1')
    if args.adapter and not args.local_dir:
        raise ValueError("--adapter requires --local-dir")
    if args.local_dir and args.model != "mini":
        raise ValueError("--local-dir starts an Inkling server")
    return (
        local_mini(args.local_dir, args.adapter)
        if args.local_dir
        else nullcontext(args.url)
    )


def model_arguments(parser):
    parser.add_argument("--model", choices=("mini", "d1"), default="mini")
    parser.add_argument("--d1-dir", type=Path, help="A trained local D1 MLX checkpoint")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--url", default="http://127.0.0.1:8080")
    group.add_argument(
        "--local-dir",
        type=Path,
        help="Start the pinned local GGUF and projector under this directory",
    )
    parser.add_argument(
        "--adapter", type=Path, help="Quantized-runtime LoRA for the owned local model"
    )


def run(args, url):
    import cv2

    cv2.setNumThreads(3)
    require_headroom()
    policy = NavigationObservation()
    model = d1_model(args.d1_dir) if args.model == "d1" else None
    worker = Experiment(load_workers(args.manifest)[0])
    row = worker.reset(
        onboard="navigation",
        seed=args.seed,
        origin="burnside",
        destination="nike",
        routeIndex=2,
        density="moderate",
        quality="studio",
        cameras=list(CAMERA_TILES),
        width=640,
        maxTicks=args.ticks,
    )
    progress = best_progress = last_gain = 0.0
    while not (row.terminated or row.truncated):
        require_headroom()
        if row.itinerary is not None or row.navigation is None:
            raise ValueError("Unexpected map payload")
        image, prompt, state = policy.update(
            pack_cameras(row.observation), row.instruments, row.navigation
        )
        prompt = joint_prompt(prompt)
        inference_start = time.monotonic()
        if model is None:
            decision = mini_choice(url, image, prompt)
        else:
            image, prompt = d1_input(model, image, prompt)
            decision = d1_prepared_choice(model, image, prompt)
        inference_seconds = time.monotonic() - inference_start
        command, guard = actuate(decision, state, actuator=args.actuator)
        # Record the JSON actually supplied to inference, after all checkpoint transforms.
        observation = {
            "state": json.loads(prompt.rsplit("\n", 1)[1]),
            "imageSha256": hashlib.sha256(image).hexdigest(),
            "promptSha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "sourceCameras": {
                name: hashlib.sha256(pixels).hexdigest() for name, pixels in row.observation.items()
            },
        }
        start = row.frame
        row = worker.step(command, ticks=12)
        info = row.info
        progress += info["progressM"]
        if progress >= best_progress + 2:
            best_progress, last_gain = progress, row.time
        reason = info["reason"]
        if args.stop_on_contact and (info["collisions"] or info["peopleHit"]):
            reason = "contact"
        if (
            not reason
            and args.stall_seconds
            and row.time - last_gain >= args.stall_seconds
        ):
            reason = "no_route_progress"
        print(
            json.dumps(
                {
                    "frame": start,
                    "modelObservation": observation,
                    "decision": decision,
                    "command": command,
                    **({"actuator": args.actuator} if args.actuator != "legacy" else {}),
                    "intervention": guard,
                    "evaluator": {
                        "endFrame": row.frame,
                        "progressM": row.info["progressM"],
                        "routeProgressM": progress,
                        "timeS": row.time,
                        "speedMps": info["speedMps"],
                        "remainingM": info["remainingM"],
                        "collisions": info["collisions"],
                        "peopleHit": info["peopleHit"],
                        "cyclistsHit": info["cyclistsHit"],
                        "inferenceSeconds": inference_seconds,
                        "reason": reason,
                    },
                }
            ),
            flush=True,
        )
        if reason:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--seed", type=int, default=8421)
    model_arguments(p)
    p.add_argument(
        "--actuator", choices=tuple(APPROACH_SPEED_DROP), default="legacy",
        help="Approach-stop calibration, independent of the selected checkpoint",
    )
    p.add_argument("--ticks", type=int, default=36000)
    p.add_argument(
        "--stop-on-contact",
        action="store_true",
        help="End evaluation at the first contact",
    )
    p.add_argument(
        "--stall-seconds",
        type=float,
        default=0,
        help="End evaluation after this many simulated seconds without 2 m of additional route progress",
    )
    args = p.parse_args()
    with model_endpoint(args) as url:
        run(args, url)
