"""Join measured and published rows by case ID. Missing comparisons are never dropped."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASIC = ("score", "wrong_sheet", "p50", "p90", "coverage", "within_1vox", "seconds")


def published(repo, *, all_layouts=False):
    src = repo / "docs/results"
    out = defaultdict(dict)
    for home, files in [
        (src, ["scores", "scores_recto"]),
        (src / "finetune_pherc0211", ["scores_base", "scores_recto", "scores_ft"]),
    ]:
        for name in files:
            for line in (home / (name + ".jsonl")).read_text().splitlines():
                rec = json.loads(line)
                case = rec["case"]
                if not all_layouts and case["kind"] != "fill":
                    continue
                for tag, row in rec["methods"].items():
                    key = tag + ("_ft" if name == "scores_ft" else "")
                    out[case["name"]][key] = {k: row.get(k) for k in BASIC}
    if len(out) != (85 if all_layouts else 30):
        raise ValueError("Missing cases. Check the upstream commit and case selection")
    return out


def compile_rows(data, repo, methods, *, all_layouts=False):
    pub = published(repo, all_layouts=all_layouts)
    for case_id, baselines in sorted(pub.items()):
        c = json.loads((data / "cases" / (case_id + ".json")).read_text())
        record = {
            "name": case_id,
            "kind": c["kind"],
            "layout": c["case"]["layout"],
            "scroll": "PHerc0139" if case_id.startswith("0139") else "PHerc0211",
            "site": f"{c['surface']}_{c['location']}",
            "known": c["case"]["known"],
            "size": c["case"]["size"],
            "cells": c["target_cells"],
            "mm2": c["target_mm2"],
            "spacing": c["spacing_vox"],
            "methods": {},
        }
        for tag in methods:
            path = data / "measured" / tag / (case_id + ".json")
            r = json.loads(path.read_text())
            if r["cells"] != record["cells"]:
                raise ValueError(f"Unexpected cell count for {case_id}")
            record["methods"][tag] = r
        record["methods"].update(baselines)
        yield record


def summarize(rows):
    tags = set.intersection(*(set(c["methods"]) for c in rows))
    out = {}
    for tag in sorted(tags):
        vals = [c["methods"][tag] for c in rows]
        scores = np.array([q["score"] for q in vals])
        wrong = np.array([q["wrong_sheet"] for q in vals])
        t = [r["seconds"] for r in vals if r["seconds"] is not None]
        out[tag] = {
            "score": round(float(scores.mean() * 100), 4),
            "half_spacing_pct": round(float(wrong.mean() * 100), 4),
            "failed": int((wrong > 0.1).sum()),
            "n": len(vals),
            "median_seconds": round(float(np.median(t)), 4) if len(t) == len(vals) else None,
        }
        if tag == "papyrus":
            out[tag].update(
                held=int(sum(bool(r["run"]["flagged"]) for r in vals)),
                export_score=round(float(100 * np.mean([r["export_score"] for r in vals])), 4),
            )
            for name in ("high", "rest"):
                bad = sum(r["priority"][name + "_bad"] for r in vals)
                n = sum(r["priority"][name + "_n"] for r in vals)
                out[tag][name + "_bad_pct"] = round(100 * bad / n, 4)
    return out


def intervals(rows):
    # Repeated mask sizes at one site move together. The estimand is a case mean.
    sites = sorted({c["site"] for c in rows})
    idx = np.array([sites.index(c["site"]) for c in rows])
    assert len(sites) == 12
    draws = np.random.default_rng(261228).integers(0, len(sites), size=(10000, len(sites)))
    counts = np.bincount(idx)[draws].sum(1)
    comparisons = {}
    for ours in ("papyrus", "blend"):
        if ours not in rows[0]["methods"]:
            continue
        pairs = {}
        for other in sorted(rows[0]["methods"]):
            if other == ours:
                continue
            delta = np.array(
                [
                    (c["methods"][ours]["score"] - c["methods"][other]["score"]) * 100
                    for c in rows
                ]
            )
            d = np.bincount(idx, weights=delta)[draws].sum(1) / counts
            pairs[other] = {
                "mean": round(float(delta.mean()), 4),
                "interval": np.round(np.quantile(d, [0.025, 0.975]), 4).tolist(),
                "wins": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
            }
        comparisons[ours] = pairs
    return comparisons


def report(rows):
    a = [c for c in rows if c["scroll"] == "PHerc0139"]
    b = [c for c in rows if c["scroll"] == "PHerc0211"]
    if len(a) != 28 or len(b) != 2:
        raise ValueError("Missing cases")
    sizes = {
        str(k): summarize([c for c in a if c["size"] == k])
        for k in sorted({c["size"] for c in a})
    }
    return {
        "PHerc0139": summarize(a),
        "PHerc0211": summarize(b),
        "all": summarize(rows),
        "PHerc0139_by_size": sizes,
        "PHerc0139_paired": intervals(a),
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--methods", nargs="+", default=["papyrus", "plate", "vc", "corrected", "blend"]
    )
    a = parser.parse_args()
    rows = list(compile_rows(a.data, a.repo, a.methods))
    results = report(rows)
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    with (a.out / "cases.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["case", "site", "size_cells", "method", "source", *BASIC])
        for c in rows:
            for key, row in c["methods"].items():
                writer.writerow(
                    [
                        c["name"],
                        c["site"],
                        c["size"],
                        key,
                        "measured" if key in a.methods else "published",
                        *(row[q] for q in BASIC),
                    ]
                )
    for group in ("PHerc0139", "PHerc0211"):
        print(group, [(k, v["score"]) for k, v in results[group].items()])
