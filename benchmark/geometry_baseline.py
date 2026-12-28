"""Run the pinned Volume Cartographer Ceres filler, with its default arguments."""
import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np


def run(ref, binary, out):
    with np.load(ref) as z:
        known, target = z["K"], z["S"]
        p = np.where(known[..., None], z["P"], -1).astype("f4")
    start = perf_counter()
    res = subprocess.run([str(binary.resolve()), *map(str, known.shape)],
                         input=p.tobytes(), capture_output=True, check=True)
    seconds = perf_counter() - start
    q = np.frombuffer(res.stdout, dtype="f4").reshape(p.shape)
    if not np.all(np.isfinite(q[target])) or np.any(q[target, 0] == -1):
        raise RuntimeError(f"unfilled cells for {ref.stem}: {res.stderr[-400:]!r}")
    if not np.array_equal(p[known], q[known]):
        raise ValueError("Upstream filler changed an anchor")
    np.savez_compressed(out, Q=q, seconds=seconds)
    print(ref.stem, int(target.sum()), round(seconds, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    folder=args.data/"predictions"/"vc"
    folder.mkdir(parents=True, exist_ok=True)
    cases = sorted((args.data/"cases").glob("*.npz"),key=lambda p:(json.loads(p.with_suffix(".json").read_text())["target_cells"],p.name))
    for ref in cases:
        out = folder/ref.name
        if args.only in ref.stem and not out.exists():
            run(ref,args.binary,out)
