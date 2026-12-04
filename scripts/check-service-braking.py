# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["opencv-python-headless>=4.8,<5", "huggingface_hub", "numpy"]
# ///
"""The optional service brake should change only B and preserve a stronger guard."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivers.local_vision.inkling_control import actuate

v = 6.8
state = {
    "instruments": {"wheelSpeedMps": v, "pitchDeg": 1.05, "gear": "D"},
    "navigation": {"limitMph": 35},
    "stopSign": {"state": "unobserved"},
    "roadUsers": [],
}
base, _ = actuate("Bi", state)
tuned, _ = actuate("Bi", state, actuator="service-1.6")
assert base == actuate("Bi", state, actuator="legacy")[0]
assert math.isclose(tuned["brake"] - base["brake"], (1.6 - 1.05) / 8.5)
assert tuned["steer"] == base["steer"] and tuned["throttle"] == base["throttle"] == 0
for code in "ACDEFGH":
    assert actuate(code + "g", state) == actuate(code + "g", state, actuator="service-1.6")
state["roadUsers"] = [{"xzM": [0, 4]}]
assert actuate("Bi", state) == actuate("Bi", state, actuator="service-1.6")
assert actuate("Bi", state)[1] == "visual_road_user_envelope"
print("Approach-stop calibration, legacy parity and close-road-user priority passed.")
