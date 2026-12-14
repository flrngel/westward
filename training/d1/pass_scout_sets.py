"""Fixed traffic registries for independent driver-in-the-loop training branches."""
import json
from collect_early_lane_sites import SETTINGS

FRESH=tuple(419003+58*j for j in range(24))


def seeds(root):
    if not (root/"traffic.json").is_file():return SETTINGS["train"]
    r=json.loads((root/"traffic.json").read_text())
    if r!={"group":"extended-bridge","seeds":list(FRESH)}:raise ValueError("Unregistered traffic selection")
    return FRESH
