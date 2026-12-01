# /// script
# requires-python = ">=3.11"
# dependencies = ["rasterio>=1.4,<2"]
# ///
"""Sample the USGS Portland Metro 1 m DEM at 4 m spacing around NW 1st Avenue."""
import argparse
import json
import math
from pathlib import Path

import rasterio
from rasterio.warp import transform


def sample(source):
    x, z, step, w, h = 480, -480, 4, 81, 61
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
    output = Path(__file__).with_name("burnside-ground.json")
    output.write_text(json.dumps(sample(args.tiff), separators=(",", ":")) + "\n")
