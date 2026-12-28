"""Blind inference. Strip reference coordinates before calling the CPU implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from papyrus_fill.data import from_ct
from papyrus_fill.geometry import is_enclosed, prepare
from papyrus_fill.solver import repair, sample, solve
from papyrus_fill.volume import Volume


def inputs(ref):
    with np.load(ref) as z:
        known, target = z["K"], z["S"]
        points = np.full((*known.shape, 3), -1, dtype=np.float32)
        points[known] = z["P"][known]
    return points, known, target


def predict(ref, data, *, prefetch=False, jobs=6):
    url = from_ct(json.loads(ref.with_suffix(".json").read_text())["url"])
    volume = Volume(url, data / "cache", jobs=jobs)
    points, known, target = inputs(ref)
    enclosed = is_enclosed(known, target)
    if prefetch and enclosed:
        patch = prepare(points, known, target)
        count = volume.prefetch(volume.plans(patch.p, patch.n, [-120, 120], 24, 4))
        print("prefetch", ref.stem, count, volume.count, flush=True)
        return
    start = perf_counter()
    phases = {}
    if enclosed:
        patch = prepare(points, known, target)
        prepared = perf_counter()
        profiles = sample(patch, volume)
        sampled = perf_counter()
        res = solve(patch, profiles)
        phases = {
            "prepare_s": prepared - start,
            "profile_s": sampled - prepared,
            "fit_s": perf_counter() - sampled,
        }
    else:
        # The next slab depends on the previous one. Warming this cache
        # therefore requires a real walk, too.
        res = repair(points, known, target, volume)
        patch = res.patch
        if prefetch:
            print("prefetch", ref.stem, volume.count, flush=True)
            return
    q = res.apply(points)
    stop = perf_counter()
    if not np.isfinite(q[target]).all() or not np.array_equal(points[~target], q[~target]):
        raise RuntimeError(f"Invalid proposal for {ref.stem}")
    (data / "predictions/papyrus").mkdir(parents=True, exist_ok=True)
    if enclosed:
        (data / "predictions/plate").mkdir(parents=True, exist_ok=True)
        plate = patch.apply(points, np.zeros_like(res.height))
        np.savez_compressed(
            data / "predictions/plate" / ref.name, Q=plate, seconds=prepared - start
        )
    attention = np.zeros(known.shape, "f4")
    attention[patch.box] = res.attention[patch.source]
    record = {
        "seconds": stop - start,
        **phases,
        "chunks_downloaded": volume.count,
        "omitted_chunks": len(volume.missing),
        "flagged": res.export_issues(),
        "stats": res.stats(),
    }
    out = data / "predictions/papyrus" / ref.name
    np.savez_compressed(
        out, Q=q, seconds=record["seconds"], attention=attention, height=res.height
    )
    out.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(ref.stem, round(stop - start, 3), volume.count, record["flagged"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--only", default="")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    for ref in sorted((args.data / "cases").glob("*.npz")):
        if args.only in ref.stem:
            predict(ref, args.data, prefetch=args.prefetch, jobs=args.jobs)
