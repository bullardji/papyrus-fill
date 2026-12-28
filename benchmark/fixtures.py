"""Recreate the enclosed-hole subset of RectoLocalScrollSolvers from its own definitions.

Only builds reference fixtures. Inference receives the approved XYZ samples, the
two masks, and a CT source. Geometry of the target is reserved for scoring.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import yaml

BENCHMARK_REV = "54435f432b755469c4214105037507f667dd18f9"
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
V139 = BUCKET + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0"
V211 = BUCKET + "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"


def mesh(prefix, directory):
    directory.mkdir(parents=True, exist_ok=True)
    def download(name):
        p = directory / name
        if not p.exists():
            r = requests.get(BUCKET + prefix + "/" + name, timeout=50)
            r.raise_for_status()
            p.write_bytes(r.content)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, ("x.tif", "y.tif", "z.tif", "meta.json")))


def reference(repo, data, *, only=None, kinds=("fill",)):
    sys.path.insert(0, str(repo))
    import torch
    from surfnet.common import tifxyz
    from surfnet.data.sheet import CELL_UM
    from surfnet.eval.cases import layout
    from surfnet.infer.correct import _to_model_grid
    from surfnet.infer.surface import normals
    cfg = yaml.safe_load((repo / "benchmark/cases.yaml").read_text())
    records = [json.loads(line)["case"] for line in (repo / "docs/results/scores.jsonl").read_text().splitlines()]
    for sf in cfg["surfaces"]:
        cases = [c for c in records if c["surface"] == sf["name"] and c["kind"] in kinds and (only is None or only in c["name"])]
        if not cases:
            continue
        cache = data / "mesh" / sf["name"]
        mesh(sf["mesh"], cache)
        pos,valid,_=tifxyz.read(cache)
        p,v,_,_ = _to_model_grid(pos,valid,{},CELL_UM/sf["pitch_um"])
        n = normals(torch.as_tensor(p), torch.as_tensor(v), None).numpy()
        for idx, c in enumerate(cases):
            row,col = c["origin"]
            w = c["extent"]
            sl = np.s_[row:row+w,col:col+w]
            seed = 261228 + idx if c["case"]["layout"] == "patches" else 0
            k,s = layout(w, c["case"], np.random.default_rng(seed))
            k &= v[sl]
            s &= v[sl]
            if int(s.sum()) != c["target_cells"] or (
                c["case"]["layout"] != "patches" and int(k.sum()) != c["known_cells"]
            ):
                raise ValueError("Mesh no longer matches " + c["name"])
            z = dict(P=p[sl].astype("f4"), V=v[sl], N=n[sl].astype("f4"), K=k, S=s)
            yield c,z,V139
    for d in sorted((repo/"benchmark/finetune_pherc0211/cases").iterdir()):
        c = json.loads((d/"case.json").read_text())
        if c["kind"] not in kinds or (only and only not in c["name"]):
            continue
        with np.load(d/"arrays.npz") as a:
            yield c,{k:a[k] for k in ("P","V","N","K","S")},V211


def store(d, c, z, url):
    d.mkdir(parents=True,exist_ok=True)
    name=c["name"]
    np.savez_compressed(d/(name+".npz"),**z)
    (d/(name+".json")).write_text(json.dumps({**c,"url":url},indent=2)+"\n")
    print(name, int(z["S"].sum()),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--only")
    parser.add_argument("--kinds", nargs="+", default=["fill"])
    args=parser.parse_args()
    for record in reference(args.repo,args.data,only=args.only,kinds=tuple(args.kinds)):
        store(args.data/"cases",*record)
