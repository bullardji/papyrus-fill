"""Optional held-out experiment using one correction by base SurfNet.

The base CPU tool is independent of this file. A shared HTTP chunk cache
keeps the experiment from fetching entire volumes. Model code is upstream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from predict import inputs

from papyrus_fill.volume import Volume

DIGEST = "eb46929fd0c478637d169e9eaa4ecd5f6e4926e44756787fb07b94dd5900ddb0"


def engine(url, cache, model, spec, jobs):
    from surfnet.infer.engine import Inference
    from surfnet.infer.engine import Volume as Streams
    from surfnet.volume import ChunkSource

    class Source(ChunkSource):
        def __init__(self):
            self.volumes = [
                Volume(url.rsplit("/", 1)[0] + "/" + str(k), cache, jobs)
                for k in range(2)
            ]
            if any(not (v.size == 128).all() for v in self.volumes):
                raise ValueError("These cases require 128³ chunks")

        def shape(self, level):
            return tuple(self.volumes[level].shape[::-1])

        def fetch(self, level, keys):
            v = self.volumes[level]
            need = [tuple(map(int, k[::-1])) for k in keys]
            with ThreadPoolExecutor(jobs) as pool:
                list(pool.map(v._ensure, need))

        def read(self, level, key):
            return self.volumes[level].tile(tuple(key[::-1])).transpose(2, 1, 0).copy()

    class DemandStreams(Streams):
        def prefetch(self, *args, **kwargs):
            # The upstream sampler requests its exact working set when needed.
            return 0

    return Inference(
        model, spec, DemandStreams(Source(), "cuda", 520, 200), None, "cuda", tta=1
    )


def model_from_file(weights):
    import torch
    from surfnet.model import NetSpec, TwoStream

    if hashlib.sha256(weights.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Use the pinned surfnet_base.pt")
    state = torch.load(weights, weights_only=True, map_location="cpu")
    spec = NetSpec.from_dict(state["spec"])
    model = TwoStream(spec)
    model.load_state_dict(state["ema"])
    return model.eval().to("cuda"), spec


def correction(inference, known, selected, draft):
    from surfnet.infer.correct import Settings, apply

    cfg = Settings(
        runs=1,
        tta=1,
        passes=1,
        confidence=False,
        bp_compiled=False,
        dmin=0,
        dmax=0,
        clip=0,
        seed=21,
    )
    result = apply(
        inference,
        inference.sp,
        None,
        known | selected,
        draft.copy(),
        known,
        selected,
        cfg,
        keep=False,
    )
    q = draft.copy()
    q[selected] = result["P_out"][selected]
    return q


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--only", default="")
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    import torch

    torch.set_num_threads(3)
    model, spec = model_from_file(args.weights)
    active = None
    base = args.data / "predictions"
    for method in ("corrected", "blend"):
        (base / method).mkdir(parents=True, exist_ok=True)
    for ref in sorted((args.data / "cases").glob("*.npz")):
        if args.only not in ref.stem or (
            args.resume and (base / "blend" / ref.name).exists()
        ):
            continue
        print("start", ref.stem, flush=True)
        url = json.loads(ref.with_suffix(".json").read_text())["url"]
        if active != url:
            inf = engine(url, args.data / "cache", model, spec, args.jobs)
            active = url
        _, k, t = inputs(ref)
        with np.load(base / "papyrus" / ref.name) as a:
            draft = a["Q"].astype("f8")
            seconds = float(a["seconds"])
        start = perf_counter()
        q = correction(inf, k, t, draft)
        elapsed = seconds + perf_counter() - start
        for tag, a in [("corrected", q), ("blend", 0.5 * (draft + q))]:
            np.savez_compressed(
                base / tag / ref.name, Q=a.astype("f4"), seconds=elapsed
            )
        print("done", ref.stem, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    main()
