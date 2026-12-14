# /// script
# requires-python = ">=3.11"
# dependencies = ["rasterio>=1.4,<2"]
# ///
"""Sample the USGS Portland Metro 1 m DEM at 4 m spacing under the two Burnside road crossings."""
import argparse
import json
import math
from pathlib import Path

import rasterio
from rasterio.warp import transform


def sample(source, x, z, w, h):
    step = 4
    scale = 111320 * math.cos(math.radians(45.52))
    lon = [-122.68 + (x + (k % w) * step) / scale for k in range(w * h)]
    lat = [45.52 - (z + (k // w) * step) / 111320 for k in range(w * h)]
    with rasterio.open(source) as dem:
        east, north = transform("EPSG:4326", dem.crs, lon, lat)
        values = [float(p[0]) for p in dem.sample(zip(east, north), masked=True)]
    if not all(math.isfinite(v) and -20 < v < 100 for v in values):
        raise ValueError("The DEM does not cover the bridge approach")
    return dict(x=x, z=z, step=step, w=w, h=h, values=[round(v, 2) for v in values])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiff", type=Path)
    args = parser.parse_args()
    for name, geometry in [("burnside-ground", (480, -480, 81, 61)),
                           ("burnside-i405-ground", (-640, -400, 81, 41))]:
        output = Path(__file__).with_name(name + ".json")
        output.write_text(json.dumps(sample(args.tiff, *geometry), separators=(",", ":")) + "\n")
