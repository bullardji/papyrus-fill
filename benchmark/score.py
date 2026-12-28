"""Score locally generated XYZ surfaces with the unmodified upstream metric."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def evaluate(ref, data, method, device):
    from surfnet.eval.score import summary
    from surfnet.eval.score_gpu import score_surface

    case = json.loads(ref.with_suffix(".json").read_text())
    path = data / "predictions" / method / ref.name
    with np.load(ref) as z, np.load(path) as pred:
        gt, n, valid = z["P"].astype("f8"), z["N"].astype("f8"), z["V"]
        known, s = z["K"], z["S"]
        q = pred["Q"].astype("f8")
        if not np.array_equal(q[known], gt[known]):
            raise ValueError(f"{path} changed known cells")
        if not np.isfinite(q[s]).all() or (q[s] < 0).any():
            raise ValueError(f"{path} has invalid predictions")
        res = score_surface(gt, n, valid, known | s, s, q, known | s, device=device)
        metrics = summary(res, s, case["spacing_vox"])
        metrics["seconds"] = round(float(pred["seconds"]), 5)
        metrics["selected_xyz_sha256"] = hashlib.sha256(
            q[s].astype("<f4").tobytes()
        ).hexdigest()
        if method == "papyrus":
            record = json.loads(path.with_suffix(".json").read_text())
            metrics["run"] = record
            metrics["export_score"] = 0.0 if record["flagged"] else metrics["score"]
            bad = ~res["covered"][s] | (
                np.abs(res["error"][s]) >= case["spacing_vox"] / 2
            )
            order = np.argsort(-pred["attention"][s], kind="stable")
            first = int(np.ceil(0.1 * len(order)))
            metrics["priority"] = {
                "high_n": first,
                "high_bad": int(bad[order[:first]].sum()),
                "rest_n": len(order) - first,
                "rest_bad": int(bad[order[first:]].sum()),
            }
        return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "methods", nargs="+", choices=("papyrus", "plate", "vc", "corrected", "blend")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    for method in args.methods:
        folder = args.data / "measured" / method
        folder.mkdir(parents=True, exist_ok=True)
        for ref in sorted((args.data / "cases").glob("*.npz")):
            if args.only not in ref.stem:
                continue
            s = evaluate(ref, args.data, method, device)
            (folder / ref.with_suffix(".json").name).write_text(
                json.dumps(s, indent=2) + "\n"
            )
            print(method, ref.stem, s["score"], s["wrong_sheet"], flush=True)


if __name__ == "__main__":
    main()
