"""Propose, inspect and revise local gaps, open edges, and sparse-guide surfaces in tifxyz meshes."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from . import __version__
from .checkpoints import axes, correct, fingerprint, read_corrections, suggest
from .data import SCANS, ct_url, demo_mesh, m7_url
from .geometry import adjust_with_pins, is_enclosed, overhang, prepare, prepare_open
from .imaging import views, views_grid
from .mesh import Mesh, holes, select
from .reconstruct import reconstruct
from .review import extract_ct, read_pins, write_reconstruct_review, write_review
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
        help="8-bit CT array at level 0, or matching scan name (enables review + optional raw-CT solving)",
    )
    r.add_argument(
        "--use-ct",
        action="store_true",
        help="Fuse raw-CT multi-layer NCC slopes with M7 during solving (automatic when --m7 is omitted)",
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
    demo.set_defaults(hole=1, mask=None, m7="PHerc0139", replace=False, use_ct=False)
    rec = cmd.add_parser(
        "reconstruct",
        help="Reconstruct a surface from sparse registered guide vertices on a tifxyz grid",
    )
    rec.add_argument("mesh", type=Path, help="Input sparse tifxyz folder, read only")
    rec.add_argument(
        "--m7",
        help="M7 surface score Zarr array at level 0 or " + ", ".join(SCANS),
    )
    rec.add_argument(
        "--max-span",
        type=int,
        default=18,
        help="Maximum Delaunay triangle edge in grid cells (default 18)",
    )
    rec.add_argument(
        "--ct",
        help="8-bit CT array at level 0, or matching scan name (enables review + optional raw-CT solving)",
    )
    rec.add_argument(
        "--use-ct",
        action="store_true",
        help="Fuse raw-CT multi-layer NCC slopes with M7 during solving (automatic when --m7 is omitted)",
    )
    rec.add_argument(
        "--corrections",
        type=Path,
        help="Apply a depth-guides JSON file saved from review.html",
    )
    rec.add_argument(
        "--suggest",
        type=int,
        default=25,
        help="Number of risk-ranked review checkpoints to suggest (default 25)",
    )
    ext = cmd.add_parser(
        "extend",
        help="Extend open edges of a tifxyz mesh outward into unmapped scroll volume",
    )
    ext.add_argument("mesh", type=Path, help="Input tifxyz folder, read only")
    ext.add_argument(
        "--m7",
        help="M7 surface score Zarr array at level 0 or " + ", ".join(SCANS),
    )
    ext.add_argument("--up", type=int, default=0, help="Grid rows to grow above row 0")
    ext.add_argument("--down", type=int, default=0, help="Grid rows to grow below last row")
    ext.add_argument("--left", type=int, default=0, help="Grid cols to grow left of col 0")
    ext.add_argument("--right", type=int, default=0, help="Grid cols to grow right of last col")
    ext.add_argument(
        "--ct",
        help="8-bit CT array at level 0, or matching scan name (enables review + optional raw-CT solving)",
    )
    ext.add_argument(
        "--use-ct",
        action="store_true",
        help="Fuse raw-CT multi-layer NCC slopes with M7 during solving (automatic when --m7 is omitted)",
    )
    ext.set_defaults(hole=None, mask=None, replace=False)
    for a in (r, demo, rec, ext):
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
            "--no-review", action="store_true", help="Skip the embedded review page"
        )
        a.add_argument(
            "--export-flagged",
            action="store_true",
            help="Also write a flagged mesh when automatic checks trigger a hold",
        )
    for a in (r, demo, ext):
        a.add_argument(
            "--pins", type=Path, help="Apply a pins JSON file saved from review.html"
        )
    return p


def solve_one(args):
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(
            f"Output already exists. Choose a new path for this attempt: {out}"
        )
    if not args.m7 and not args.ct:
        raise ValueError("Provide --m7, --ct, or both")
    if args.use_ct and not args.ct:
        raise ValueError("--use-ct requires --ct")
    if args.ct and args.no_review and args.m7 and not args.use_ct:
        raise ValueError("--ct supplies the review unless --use-ct is set or --m7 is omitted")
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
    if args.action == "extend":
        mesh, target = mesh.pad(
            up=args.up, down=args.down, left=args.left, right=args.right
        )
    else:
        target = select(mesh.valid, hole=args.hole, mask=args.mask, replace=args.replace)
    known = mesh.valid & ~target
    points = mesh.points.copy()
    points[~known] = -1
    src_name = args.m7 or args.ct
    label = src_name if src_name in SCANS else "Custom array"
    start = perf_counter()
    evidence = (
        Volume(m7_url(args.m7) if args.m7 in SCANS else args.m7, args.cache, args.jobs)
        if args.m7
        else None
    )
    solve_ct = (
        Volume(ct_url(args.ct) if args.ct in SCANS else args.ct, args.cache, args.jobs)
        if args.ct and (args.use_ct or evidence is None)
        else None
    )
    ref_vol = evidence if evidence is not None else solve_ct
    if evidence is not None and solve_ct is not None and not np.array_equal(
        evidence.shape, solve_ct.shape
    ):
        raise ValueError(
            "CT and M7 arrays must have matching shapes in the same level-0 voxel frame"
        )
    review_depth = DEPTH
    if args.action != "extend" and is_enclosed(known, target):
        patch = prepare(points, known, target)
        pins = read_pins(args.pins, patch)
        print(f"Sampling {patch.target.sum():,} work cells on {label}", flush=True)
        profiles = sample(patch, evidence) if evidence is not None else None
        ct_prof = sample(patch, solve_ct) if solve_ct is not None else None
        if evidence is not None:
            evidence.clear()
        result = solve(patch, profiles, ct_profiles=ct_prof, pins=pins)
    elif args.action != "extend" and overhang(known, target) <= 24:
        patch = prepare_open(points, known, target)
        pins = read_pins(args.pins, patch)
        print(f"Sampling {patch.target.sum():,} work cells on {label}", flush=True)
        profiles = sample(patch, evidence) if evidence is not None else None
        ct_prof = sample(patch, solve_ct) if solve_ct is not None else None
        if evidence is not None:
            evidence.clear()
        result = solve(patch, profiles, ct_profiles=ct_prof, pins=pins)
    else:
        print(f"Extending {int(target.sum()):,} open-boundary cells on {label}", flush=True)
        result = grow(points, known, target, evidence, ct=solve_ct)
        patch = result.patch
        pins = read_pins(args.pins, patch)
        if pins:
            result.height = adjust_with_pins(patch, result.height, pins)
        review_depth = GROW_DEPTH
        profiles = (
            None
            if args.no_review
            else sample(patch, ref_vol, depth=review_depth)
        )
        if evidence is not None:
            evidence.clear()
    q = result.apply(mesh.points)
    elapsed = perf_counter() - start
    issues = result.export_issues()
    if np.any(q[target] >= ref_vol.shape) or np.any(q[target] < 0):
        raise ValueError("Proposed surface leaves the volume")
    ct = None
    panels = None
    ct_missing = 0
    if args.ct and not args.no_review:
        vol = solve_ct or Volume(
            ct_url(args.ct) if args.ct in SCANS else args.ct, args.cache, args.jobs
        )
        if not np.array_equal(vol.shape, ref_vol.shape):
            raise ValueError(
                "CT and M7 arrays must have matching shapes in the same level-0 voxel frame"
            )
        print("Sampling raw CT for inspection", flush=True)
        ct = extract_ct(result, vol)
        panels = views(vol, q, patch)
        ct_missing = len(vol.missing)
        vol.clear()
    elif solve_ct is not None:
        solve_ct.clear()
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
        "downloaded_objects": evidence.count if evidence is not None else 0,
        "m7_fill_chunks": len(evidence.missing) if evidence is not None else 0,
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
            if profiles is None:
                profiles = ct_prof if ct_prof is not None else sample(patch, ref_vol, depth=review_depth)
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


def reconstruct_one(args):
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(
            f"Output already exists. Choose a new path for this attempt: {out}"
        )
    if not args.m7 and not args.ct:
        raise ValueError("Provide --m7, --ct, or both")
    if args.use_ct and not args.ct:
        raise ValueError("--use-ct requires --ct")
    if args.ct and args.no_review and args.m7 and not args.use_ct:
        raise ValueError("--ct supplies the review unless --use-ct is set or --m7 is omitted")
    if args.ct in SCANS and args.m7 in SCANS and args.ct != args.m7:
        raise ValueError("Use the same scan for M7 and CT")
    mesh_dir = args.mesh
    if mesh_dir.resolve() in out.parents or mesh_dir.resolve() == out:
        raise ValueError("Put the new output outside the original tifxyz folder")
    if (
        mesh_dir.resolve() in args.cache.resolve().parents
        or mesh_dir.resolve() == args.cache.resolve()
    ):
        raise ValueError("Place the cache outside the original tifxyz folder")
    mesh = Mesh.read(mesh_dir)
    known = mesh.valid
    src_name = args.m7 or args.ct
    label = src_name if src_name in SCANS else "Custom array"
    start = perf_counter()
    evidence = (
        Volume(m7_url(args.m7) if args.m7 in SCANS else args.m7, args.cache, args.jobs)
        if args.m7
        else None
    )
    solve_ct = (
        Volume(ct_url(args.ct) if args.ct in SCANS else args.ct, args.cache, args.jobs)
        if args.ct and (args.use_ct or evidence is None)
        else None
    )
    ref_vol = evidence if evidence is not None else solve_ct
    if evidence is not None and solve_ct is not None and not np.array_equal(
        evidence.shape, solve_ct.shape
    ):
        raise ValueError(
            "CT and M7 arrays must have matching shapes in the same level-0 voxel frame"
        )
    pitch = 1.0 / float(mesh.scale[0])
    print(f"Reconstructing from {int(known.sum()):,} sparse guides on {label}", flush=True)
    res = reconstruct(
        mesh.points, known, evidence, ct=solve_ct, pitch=pitch, max_span=args.max_span
    )
    key = fingerprint(res.points, known, res.solved)
    pins = read_corrections(args.corrections, key)
    q = correct(res.points, known, res.solved, pins) if pins else res.points
    if np.any(q[res.solved] >= ref_vol.shape) or np.any(q[res.solved] < 0):
        raise ValueError("Proposed surface leaves the volume")
    spots = suggest(known, res.solved, res.risk, args.suggest)
    elapsed = perf_counter() - start
    issues = []
    if res.missing.any():
        issues.append(f"{int(res.missing.sum())} supported vertices had no usable M7 ridges")
    if res.folded.any():
        issues.append(f"{int(res.folded.sum())} local normals reversed orientation")
    weak = float(np.mean(res.support[res.solved] < 0.25)) if res.solved.any() else 1.0
    if weak > 0.70:
        issues.append("More than 70% of the proposal has weak surface support")
    valid = known | res.solved
    profiles = None
    normal = None
    ct = None
    panels = None
    ct_missing = 0
    if not args.no_review:
        normal, _, _ = axes(q, valid)
        profiles = ref_vol.stack(
            q, normal, np.arange(-32, 33), mask=valid, out_dtype=np.uint8
        )
    if evidence is not None:
        evidence.clear()
    if args.ct and not args.no_review:
        vol = solve_ct or Volume(
            ct_url(args.ct) if args.ct in SCANS else args.ct, args.cache, args.jobs
        )
        if not np.array_equal(vol.shape, ref_vol.shape):
            raise ValueError(
                "CT and M7 arrays must have matching shapes in the same level-0 voxel frame"
            )
        print("Sampling raw CT for inspection", flush=True)
        ct = vol.stack(q, normal, np.arange(-32, 33), mask=valid, out_dtype=np.uint8)
        panels = views_grid(vol, q, known, res.solved)
        ct_missing = len(vol.missing)
        vol.clear()
    elif solve_ct is not None:
        solve_ct.clear()
    written = not issues or args.export_flagged
    name = ("flagged" if issues else "draft") + ".tifxyz"
    report = {
        "version": __version__,
        "mode": "reconstruct",
        "source": label,
        "scan": SCANS.get(label),
        "mesh_shape": list(known.shape),
        "candidate": name if written else None,
        "review_required": True,
        "holds": issues,
        "guides": int(known.sum()),
        "target_vertices": int(res.target.sum()),
        "solved_vertices": int(res.solved.sum()),
        "missing_vertices": int(res.missing.sum()),
        "folded_vertices": int(res.folded.sum()),
        "weak_support_fraction": round(weak, 5),
        "tiles": res.tiles,
        "draft": key,
        "applied_corrections": len(pins),
        "suggested_checkpoints": [[int(r), int(c)] for r, c in spots],
        "seconds_including_m7_io": round(elapsed, 4),
        "downloaded_objects": evidence.count if evidence is not None else 0,
        "m7_fill_chunks": len(evidence.missing) if evidence is not None else 0,
        "ct_profiles": ct is not None,
        "ct_fill_chunks": ct_missing,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".papyrus-") as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        if written:
            mesh.write_copy(staging / name, q, res.solved)
        if not args.no_review:
            write_reconstruct_review(
                staging / "review.html",
                q,
                known,
                res,
                normal,
                profiles,
                ct=ct,
                views=panels,
                pins=pins,
                spots=spots,
                key=key,
                title=label,
                issues=issues,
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
    if args.action == "reconstruct":
        return reconstruct_one(args)
    return solve_one(args)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"papyrus-fill: {exc}", file=sys.stderr)
        return 2
