"""Build georeferenced Oregon Statewide Imagery Program textures from the 2024 RGB mosaic."""
import argparse
import math
import pathlib
import subprocess
import tempfile
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
SERVER = "https://imagery.oregonexplorer.info/arcgis/rest/services/OSIP_2024/OSIP_2024_SL/ImageServer/exportImage"
LAYERS = [
    ("metro", -11920, -2960, 14320, 8560, 4096, 2448),
    ("center", -1850, -2180, 4200, 4200, 3072, 3072),
    ("murray", -11800, -280, 2048, 2048, 2048, 2048),
]


def render(layer, scratch):
    name, x, z, width, depth, pixels_x, pixels_z = layer
    lon_scale = 111320 * math.cos(math.radians(45.52))
    bbox = (-122.68 + x / lon_scale, 45.52 - (z + depth) / 111320,
            -122.68 + (x + width) / lon_scale, 45.52 - z / 111320)
    # Small explicit tiles keep the state image service below its export size cap.
    rows = []
    for row in range(2):
        names = []
        for col in range(2):
            left, south, right, north = bbox
            dx, dy = (right-left)/2, (north-south)/2
            part = (left + col*dx, north-(row+1)*dy, left+(col+1)*dx, north-row*dy)
            query = urllib.parse.urlencode(dict(bbox=",".join(map(str,part)), bboxSR=4326, imageSR=4326,
                                                size=f"{pixels_x//2},{pixels_z//2}", adjustAspectRatio="false",
                                                format="jpg", bandIds="0,1,2", interpolation="RSP_BilinearInterpolation", f="image"))
            target = scratch / f"{name}-{row}-{col}.jpg"
            data = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "90", f"{SERVER}?{query}"])
            if not data.startswith(b"\xff\xd8"):
                raise ValueError(data[:400])
            target.write_bytes(data)
            names.append(target)
        strip = scratch / f"{name}-{row}.png"
        subprocess.run(["magick", *names, "+append", strip], check=True)
        rows.append(strip)
    out = ROOT / "public" / "data" / f"ortho-{name}.webp"
    subprocess.run(["magick", *rows, "-append", "-quality", "82", out], check=True)
    print(out.name, out.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=[layer[0] for layer in LAYERS])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for layer in LAYERS:
            if args.layer in (None, layer[0]):
                render(layer, pathlib.Path(tmp))
