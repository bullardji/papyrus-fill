"""Propose, inspect and revise one enclosed gap in a registered tifxyz mesh."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from . import __version__
from .data import SCANS, ct_url, demo_mesh, m7_url
from .geometry import adjust_with_pins, is_enclosed, overhang, prepare, prepare_open
from .imaging import views
from .mesh import Mesh, holes, select
from .review import extract_ct, read_pins, write_review
from .solver import DEPTH, GROW_DEPTH, grow, sample, solve
from .volume import Volume


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    cmd = p.add_subparsers(dest="action", required=True)
    h = cmd.add_parser("holes", help="List enclosed gaps in a mesh")
    h.add_argument("mesh", type=Path)
    h.add_argument("--json", action="store_true")
    r = cmd.add_parser("repair", help="Propose an enclosed repair")
    r.add_argument("mesh", type=Path, help="Input tifxyz folder, read only")
    r.add_argument(
        "--m7",
        required=True,
        help="M7 surface score Zarr array at level 0 or " + ", ".join(SCANS),
    )
    where = r.add_mutually_exclusive_group()
    where.add_argument("--hole", type=int, help="One-based ID from the holes command")
    where.add_argument(
        "--mask",
        type=Path,
        help="Single-channel image on the mesh grid. Nonzero selects one region",
    )
    r.add_argument(
        "--replace",
        action="store_true",
        help="Allow a mask to redraw existing vertices",
    )
    r.add_argument(
        "--ct",
        help="Optional 8-bit CT array at level 0, or the matching scan name, for review only",
    )
    demo = cmd.add_parser(
        "demo", help="Download a small public PHerc0139 example and propose a repair"
    )
    demo.add_argument(
        "--ct",
        action="store_const",
        const="PHerc0139",
        help="Include raw CT profiles in the review",
    )
    demo.set_defaults(hole=1, mask=None, m7="PHerc0139", replace=False)
    for a in (r, demo):
        a.add_argument(
            "--out",
            type=Path,
            required=True,
            help="New output directory. An existing directory is never reused",
        )
        a.add_argument(
            "--cache", type=Path, default=Path.home() / ".cache" / "papyrus-fill"
        )
        a.add_argument(
            "--jobs",
            type=int,
            default=6,
            help="Parallel HTTPS chunk downloads (default 6)",
        )
        a.add_argument(
            "--pins", type=Path, help="Apply a pins JSON file saved from review.html"
        )
        a.add_argument(
            "--no-review", action="store_true", help="Skip the embedded review page"
        )
        a.add_argument(
            "--export-flagged",
            action="store_true",
            help="Also write a flagged mesh when automatic checks trigger a hold",
        )
    return p


def solve_one(args):
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(
            f"Output already exists. Choose a new path for this attempt: {out}"
        )
    if args.ct and args.no_review:
        raise ValueError("--ct supplies the review. Remove --no-review or --ct")
    if args.ct in SCANS and args.m7 in SCANS and args.ct != args.m7:
        raise ValueError("Use the same scan for M7 and CT")
    if args.replace and not args.mask:
        raise ValueError("--replace requires an explicit --mask")
    mesh_dir = demo_mesh(args.cache) if args.action == "demo" else args.mesh
    if mesh_dir.resolve() in out.parents or mesh_dir.resolve() == out:
        raise ValueError("Put the new output outside the original tifxyz folder")
    if (
        mesh_dir.resolve() in args.cache.resolve().parents
        or mesh_dir.resolve() == args.cache.resolve()
    ):
        raise ValueError("Place the cache outside the original tifxyz folder")
    mesh = Mesh.read(mesh_dir)
    target = select(mesh.valid, hole=args.hole, mask=args.mask, replace=args.replace)
    known = mesh.valid & ~target
    points = mesh.points.copy()
    points[~known] = -1
    label = args.m7 if args.m7 in SCANS else "Custom array"
    start = perf_counter()
    evidence = Volume(
        m7_url(args.m7) if args.m7 in SCANS else args.m7, args.cache, args.jobs
    )
    review_depth = DEPTH
    if is_enclosed(known, target):
        patch = prepare(points, known, target)
        pins = read_pins(args.pins, patch)
        print(f"Sampling {patch.target.sum():,} work cells on {label}", flush=True)
        profiles = sample(patch, evidence)
        evidence.clear()
        result = solve(patch, profiles, pins=pins)
    elif overhang(known, target) <= 24:
        patch = prepare_open(points, known, target)
        pins = read_pins(args.pins, patch)
        print(f"Sampling {patch.target.sum():,} work cells on {label}", flush=True)
        profiles = sample(patch, evidence)
        evidence.clear()
        result = solve(patch, profiles, pins=pins)
    else:
        print(f"Extending {int(target.sum()):,} open-boundary cells on {label}", flush=True)
        result = grow(points, known, target, evidence)
        patch = result.patch
        pins = read_pins(args.pins, patch)
        if pins:
            result.height = adjust_with_pins(patch, result.height, pins)
        review_depth = GROW_DEPTH
        profiles = None if args.no_review else sample(patch, evidence, depth=review_depth)
        evidence.clear()
    q = result.apply(mesh.points)
    elapsed = perf_counter() - start
    issues = result.export_issues()
    if np.any(q[target] >= evidence.shape) or np.any(q[target] < 0):
        raise ValueError("Proposed surface leaves the volume")
    ct = None
    panels = None
    ct_missing = 0
    if args.ct:
        vol = Volume(
            ct_url(args.ct) if args.ct in SCANS else args.ct, args.cache, args.jobs
        )
        if not np.array_equal(vol.shape, evidence.shape):
            raise ValueError(
                "CT and M7 arrays must have matching shapes in the same level-0 voxel frame"
            )
        print("Sampling raw CT for inspection", flush=True)
        ct = extract_ct(result, vol)
        panels = views(vol, q, patch)
        ct_missing = len(vol.missing)
        vol.clear()
    written = not issues or args.export_flagged
    name = ("flagged" if issues else "draft") + ".tifxyz"
    report = {
        "version": __version__,
        "source": label,
        "scan": SCANS.get(label),
        "mesh_shape": list(known.shape),
        "candidate": name if written else None,
        "review_required": True,
        "holds": issues,
        "kept_vertices": int(known.sum()),
        "replaced_vertices": int((target & mesh.valid).sum()),
        "patch": patch.fingerprint,
        "pins": pins,
        "seconds_including_m7_io": round(elapsed, 4),
        "downloaded_objects": evidence.count,
        "m7_fill_chunks": len(evidence.missing),
        "ct_profiles": ct is not None,
        "ct_fill_chunks": ct_missing,
        **result.stats(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".papyrus-") as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        if written:
            mesh.write_copy(staging / name, q, target)
        if not args.no_review:
            write_review(
                staging / "review.html",
                result,
                profiles,
                ct=ct,
                views=panels,
                pins=pins,
                title=label,
                issues=issues,
                depth=review_depth,
            )
        (staging / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        if out.exists():
            raise FileExistsError("Output appeared during the run")
        staging.rename(out)
    for issue in issues:
        print("HOLD:", issue, file=sys.stderr)
    if written:
        print(f"Unverified proposal in {out / name}")
    if not args.no_review:
        print(f"Review {out / 'review.html'}")
    print(f"Run record {out / 'report.json'}")
    return 0 if written else 3


def run(args):
    if args.action == "holes":
        records = list(holes(Mesh.read(args.mesh).valid))
        if args.json:
            print(json.dumps(records, indent=2))
        else:
            print("hole   row   col   rows   cols   vertices    two-cell rim")
            for it in records:
                print(
                    "{hole:>4} {row:>5} {column:>5} {rows:>6} {columns:>6} {vertices:>10}    {two_cell_rim}".format(
                        **it
                    )
                )
        return 0
    return solve_one(args)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"papyrus-fill: {exc}", file=sys.stderr)
        return 2
