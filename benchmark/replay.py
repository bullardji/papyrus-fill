"""Run and score the 85 public local tasks on CPU or with GPU scoring.

Inference is always CPU. Upstream comparators are published values. The
upstream point-to-triangle metric is run afresh on every Papyrus proposal.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fixtures
import numpy as np
from predict import predict
from report import compile_rows, intervals, published, summarize
from score import evaluate


def replay(repo, data, out, *, device="cpu", workers=1, build=True):
    if out.exists():
        raise FileExistsError(f"Choose a new report path: {out}")
    sys.path.insert(0, str(repo.resolve()))
    if build:
        for item in fixtures.reference(repo, data, kinds=("fill", "extend", "context")):
            fixtures.store(data / "cases", *item)
    upstream = published(repo, all_layouts=True)
    refs = [data / "cases" / (label + ".npz") for label in sorted(upstream)]
    measured = data / "measured/papyrus"
    measured.mkdir(parents=True, exist_ok=True)
    for ref in refs:
        meta = json.loads(ref.with_suffix(".json").read_text())
        if "legacy_seed" in meta:
            raise ValueError("Use the regenerated upstream masks for the paired report")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for ref, _ in zip(refs, pool.map(predict, refs, [data] * len(refs)), strict=True):
            result = evaluate(ref, data, "papyrus", device)
            result["export_score"] = 0.0 if result["run"]["flagged"] else result["score"]
            (measured / ref.with_suffix(".json").name).write_text(
                json.dumps(result, allow_nan=False) + "\n"
            )
    rows = list(compile_rows(data, repo, ["papyrus"], all_layouts=True))
    a = [r for r in rows if r["scroll"] == "PHerc0139"]
    b = [r for r in rows if r["scroll"] == "PHerc0211"]
    if len(a) != 80 or len(b) != 5:
        raise ValueError("Incomplete local benchmark")
    summary = {
        "reference_commit": fixtures.BENCHMARK_REV,
        "PHerc0139": summarize(a),
        "PHerc0211": summarize(b),
        "paired_PHerc0139": intervals(a)["papyrus"],
        "tasks": {},
    }
    for task in ("fill", "extend", "context"):
        ss = [r for r in a if r["kind"] == task]
        delta = np.array(
            [r["methods"]["papyrus"]["score"] - r["methods"]["G"]["score"] for r in ss]
        )
        summary["tasks"][task] = {
            "methods": summarize(ss),
            "vs_growpatch": {
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "losses": int((delta < 0).sum()),
            },
        }
    summary["cases"] = rows
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    for key in ["PHerc0139", "PHerc0211"]:
        print(key, summary[key]["papyrus"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "repo", type=Path, help="RectoLocalScrollSolvers at " + fixtures.BENCHMARK_REV
    )
    p.add_argument(
        "data", type=Path, help="Scratch folder for meshes, cases, predictions, and cached data"
    )
    p.add_argument("out", type=Path, help="New report path")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu", help="Scoring device only"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--reuse-fixtures",
        action="store_true",
        help="Inputs were already built with fixtures.py at the pinned revision",
    )
    a = p.parse_args()
    replay(
        a.repo, a.data, a.out, device=a.device, workers=a.workers, build=not a.reuse_fixtures
    )
