"""Public ready-aligned arrays. No account credentials are used."""

from __future__ import annotations

import hashlib
from pathlib import Path

import requests

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
SCANS = {
    "PHerc0139": "20250728140407-9.362um-1.2m-113keV-masked",
    "PHerc0211": "20250821151803-9.362um-1.2m-113keV-masked",
    "PHerc0343": "20250521140437-8.640um-1.2m-116keV-masked",
    "PHerc0841": "20250821151531-9.366um-1.2m-113keV-masked",
    "PHerc1447": "20250521151220-8.640um-1.2m-116keV-masked",
}


def m7_url(scroll):
    scan = SCANS[scroll].split("-")[0]
    return f"{BUCKET}/{scroll}/representations/predictions/surfaces/{scan}-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"


def ct_url(scroll):
    return f"{BUCKET}/{scroll}/volumes/{SCANS[scroll]}.zarr/0"


def from_ct(url):
    for scroll in SCANS:
        if url == ct_url(scroll):
            return m7_url(scroll)
    raise ValueError("Supply an aligned surface array for this scan")


# This example is published by nestorvfx. Fetch the incomplete sheet only.
# The held-back coordinates and evaluation normals are never downloaded here.
EXAMPLE = "https://raw.githubusercontent.com/nestorvfx/RectoLocalScrollSolvers/54435f432b755469c4214105037507f667dd18f9/examples/hole_1.9mm/sheet.tifxyz"
FILES = {
    "meta.json": "eb7f88fd5ef97a24eba2a1ff6e733dee954ef00d1fbb473f36c08cbf982f0a5d",
    "x.tif": "0ca1bba130f2bd50d07d930044b68d7e9cf975a8e09bd0a6cb0a64be543bfd40",
    "y.tif": "d05bf52effe87227b385654b6fb0ae0bdbc0754c0afde993bb6f30988dbd8f8b",
    "z.tif": "99141a0d386bc8d90d3f38e307a3ea3c6865f6501517511ed9e261ace5956520",
}


def demo_mesh(cache):
    folder = Path(cache) / "examples" / "0139_w059_1.9mm.tifxyz"
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists():
            res = requests.get(f"{EXAMPLE}/{name}", timeout=40)
            res.raise_for_status()
            if hashlib.sha256(res.content).hexdigest() != digest:
                raise ValueError(f"Unexpected example file {name}")
            path.write_bytes(res.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Corrupt demo file at {path}")
    return folder
