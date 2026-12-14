"""Read one synchronized camera bundle and park the simulated vehicle. Standard library only."""
import argparse
import base64
import json
import os
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:4174")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    token = os.environ["WESTWARD_AGENT_TOKEN"]

    def request(endpoint, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        req = urllib.request.Request(args.url + endpoint, body, headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            return json.load(response)

    observation = request("/v1/observation")
    args.output.mkdir(parents=True, exist_ok=True)
    for camera, image in observation["cameras"].items():
        data = base64.b64decode(image.split(",", 1)[1], validate=True)
        (args.output / f"{observation['frame']}-{camera}.jpg").write_bytes(data)
    result = request("/v1/control", {"steer": 0, "throttle": 0, "brake": 1})
    print(f"Frame {observation['frame']}, {len(observation['cameras'])} cameras, brake accepted: {result['accepted']}")


if __name__ == "__main__":
    main()
