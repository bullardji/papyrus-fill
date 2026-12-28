"""Sparse-guide evaluation on native public surface grids.

Make a sparse input first. Solvers never receive the reference coordinates,
the full validity mask or reference normals. Use the unmodified upstream
metric at the native mesh resolution and a common 6.5 voxel error proxy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from fixtures import BUCKET, mesh
from scipy import ndimage as ndi

from papyrus_fill.checkpoints import LIMIT, axes, correct, suggest
from papyrus_fill.mesh import Mesh
from papyrus_fill.reconstruct import domain, reconstruct
from papyrus_fill.volume import Volume

MANIFEST = json.loads(Path(__file__).with_name("surfaces.json").read_text())
STEP = 12
SPAN = 18


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def reference(item, data):
    folder = data / "meshes" / item["id"]
    mesh(item["mesh"], folder)
    m = Mesh.read(folder)
    if (
        sha(m.points.astype("<f4")) != item["xyz_sha256"]
        or list(m.valid.shape) != item["mesh_shape"]
    ):
        raise ValueError(f"Source changed: {item['id']}")
    return m


def guides(m, step=STEP):
    mask = np.zeros_like(m.valid)
    mask[step // 2 :: step, step // 2 :: step] = True
    mask &= m.valid
    return Mesh(np.where(mask[..., None], m.points, -1.0).astype("f4"), m.scale, mask)


def baseline(sparse):
    from surfnet.infer.surface import thin_plate_fill

    k = sparse.valid
    t = domain(k, SPAN) & ~k
    return thin_plate_fill(sparse.points, k, t).astype("f4"), t


def area_weights(p, v, pitch):
    """mm² per vertex. Each triangle contributes one third to each corner."""
    a = np.zeros(v.shape)
    t = p.astype(float)
    for lr in (False, True):
        x = t[:-1, :-1]
        y = t[1:, 1:]
        z = t[1:, :-1] if lr else t[:-1, 1:]
        valid = v[:-1, :-1] & v[1:, 1:] & (v[1:, :-1] if lr else v[:-1, 1:])
        q = np.linalg.norm(np.cross(y - x, z - x), axis=-1)
        w = np.where(valid, q * (pitch / 1000) ** 2 / 6, 0.0)
        a[:-1, :-1] += w
        a[1:, 1:] += w
        if lr:
            a[1:, :-1] += w
        else:
            a[:-1, 1:] += w
    return a


def assess(item, m, k, t, p, valid, device):
    import torch
    from surfnet.eval.score import summary
    from surfnet.eval.score_gpu import score_surface
    from surfnet.infer.surface import normals

    if not np.array_equal(p[k], m.points[k]) or not valid[k].all():
        raise ValueError("A method changed a guide")
    if not np.isfinite(p[valid]).all() or (p[valid] < 0).any():
        raise ValueError("Nonfinite or negative prediction")
    ref = m.points.astype("f8")
    n = normals(torch.as_tensor(ref), torch.as_tensor(m.valid), None).numpy()
    s = t & m.valid
    geom = score_surface(ref, n, m.valid, k | s, s, p.astype("f8"), valid, device=device)
    obs = summary(geom, s, 13.0)
    err = np.abs(geom["error"])
    covered = geom["covered"]
    bad = s & (~covered | (err >= 6.5))
    ok2 = s & covered & (err <= 2.0)
    area = area_weights(ref, m.valid & (k | t), item["pitch_um"])
    labels, count = ndi.label(bad)
    obs.update(
        traced_mm2=round(float(area[s].sum()), 4),
        within_2vox_mm2=round(float(area[ok2].sum()), 4),
        within_2vox=int(ok2.sum()),
        bad=int(bad.sum()),
        bad_mm2=round(float(area[bad].sum()), 4),
        largest_bad_component=int(np.bincount(labels[bad]).max()) if count else 0,
    )
    return obs, bad, err


def save_plate(data, item):
    sparse = guides(reference(item, data))
    start = perf_counter()
    q, t = baseline(sparse)
    elapsed = perf_counter() - start
    path = data / "plate" / (item["id"] + ".npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, points=q, known=sparse.valid, target=t, seconds=elapsed)
    print(item["id"], "plate", round(elapsed, 2), int(t.sum()), flush=True)


def solve_one(args):
    item, data, cache, out_dir = args
    m = reference(item, data)
    sparse = guides(m)
    vol = Volume(BUCKET.rstrip("/") + "/" + item["m7_level0"], cache, jobs=4)
    start = perf_counter()
    res = reconstruct(sparse.points, sparse.valid, vol, pitch=1.0 / m.scale[0], max_span=SPAN)
    elapsed = perf_counter() - start
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    vol.clear()
    path = out_dir / (item["id"] + ".npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path,
        points=res.points,
        initial=res.initial,
        known=sparse.valid,
        target=res.target,
        solved=res.solved,
        risk=res.risk,
        support=res.support,
        disagreement=res.disagreement,
        folded=res.folded,
        tiles=res.tiles,
        seconds=elapsed,
        peak_mb=peak_mb,
        chunks=vol.count,
    )
    print(
        f"{item['id']:20s} solved {elapsed:6.1f}s  tiles={res.tiles:3d}  "
        f"guides={int(sparse.valid.sum()):4d}  target={int(res.target.sum()):6d}  "
        f"missing={int(res.missing.sum())}  folded={int(res.folded.sum())}  "
        f"rss={peak_mb:.0f}MB",
        flush=True,
    )
    return item["id"]


def score_one(item, data, out_dir, device):
    m = reference(item, data)
    d = np.load(out_dir / (item["id"] + ".npz"))
    pl_path = data / "plate" / (item["id"] + ".npz")
    if not pl_path.exists():
        save_plate(data, item)
    pl = np.load(pl_path)
    k = d["known"]
    t = d["target"]
    solved = d["solved"]
    if not (np.array_equal(k, pl["known"]) and np.array_equal(t, pl["target"])):
        raise ValueError(f"Mask mismatch with plate baseline on {item['id']}")
    upstream_obs, _, _ = assess(item, m, k, t, pl["points"], k | t, device)
    initial_obs, _, _ = assess(item, m, k, t, d["initial"], k | t, device)
    pap_obs, bad, _ = assess(item, m, k, t, d["points"], k | solved, device)
    s = t & m.valid
    risk = d["risk"]
    order = np.argsort(-risk[s].astype(float))
    top10 = max(1, int(0.10 * s.sum()))
    top20 = max(1, int(0.20 * s.sum()))
    bad_n = max(1, int(bad.sum()))
    capture = {
        "top10_bad_share": round(float(bad[s][order[:top10]].sum() / bad_n), 4),
        "top20_bad_share": round(float(bad[s][order[:top20]].sum() / bad_n), 4),
        "top10_bad_rate": round(float(bad[s][order[:top10]].mean()), 4),
        "rest90_bad_rate": round(float(bad[s][order[top10:]].mean()), 4),
    }
    # Risk-directed vs uniform random depth checkpoints (+0.125% and +0.35% of target)
    p = d["points"].astype(float)
    nrm, _, _ = axes(p, k | solved)
    proj = np.sum((m.points.astype(float) - p) * nrm, axis=-1)
    checkpoints = {}
    for tag, denom in (("low", 800), ("med", 288)):
        budget = max(5, round(int(s.sum()) / denom))
        pts_risk = suggest(k, solved, risk, budget)
        pins_r = [
            (r, c, float(np.clip(proj[r, c], -LIMIT, LIMIT)))
            for r, c in pts_risk
            if m.valid[r, c]
        ]
        q_r = correct(p, k, solved, pins_r)
        obs_r, _, _ = assess(item, m, k, t, q_r, k | solved, device)

        rng = np.random.default_rng(261228)
        pts_rand = suggest(k, solved, risk, budget, rng=rng)
        pins_u = [
            (r, c, float(np.clip(proj[r, c], -LIMIT, LIMIT)))
            for r, c in pts_rand
            if m.valid[r, c]
        ]
        q_u = correct(p, k, solved, pins_u)
        obs_u, _, _ = assess(item, m, k, t, q_u, k | solved, device)
        checkpoints[tag] = {
            "budget": budget,
            "applied_risk": len(pins_r),
            "applied_random": len(pins_u),
            "risk": obs_r,
            "random": obs_u,
        }
    record = {
        "id": item["id"],
        "scroll": item["scroll"],
        "role": item["role"],
        "source": item["source"],
        "mesh_shape": item["mesh_shape"],
        "pitch_um": item["pitch_um"],
        "guides": int(k.sum()),
        "guide_pct": round(100.0 * float(k.sum()) / max(1, int((k | s).sum())), 4),
        "target_cells": int(t.sum()),
        "missing_cells": int((t & ~solved).sum()),
        "folded_cells": int(d["folded"].sum()),
        "tiles": int(d["tiles"]),
        "seconds": round(float(d["seconds"]), 2),
        "plate_seconds": round(float(pl["seconds"]), 2),
        "peak_mb": round(float(d["peak_mb"]), 1),
        "upstream": upstream_obs,
        "initial": initial_obs,
        "papyrus": pap_obs,
        "risk_capture": capture,
        "checkpoints": checkpoints,
    }
    print(
        f"{item['id']:20s} [{item['role']:11s}] TPS={100*upstream_obs['score']:5.2f} "
        f"Pap={100*pap_obs['score']:5.2f} (bad {100*pap_obs['wrong_sheet']:5.2f}% "
        f"big {upstream_obs['largest_bad_component']:4d}->{pap_obs['largest_bad_component']:4d}) "
        f"+med risk={100*checkpoints['med']['risk']['score']:5.2f} "
        f"vs rand={100*checkpoints['med']['random']['score']:5.2f} "
        f"({record['seconds']:.1f}s)",
        flush=True,
    )
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--role", choices=["development", "eval", "all"], default="all")
    ap.add_argument("--stage", choices=["plate", "run", "score"], default="plate")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    items = []
    for item in MANIFEST:
        if args.only and item["id"] not in args.only:
            continue
        if args.role == "development" and item["role"] != "development":
            continue
        if args.role == "eval" and item["role"] == "development":
            continue
        items.append(item)
    if args.stage == "plate":
        for item in items:
            save_plate(args.data, item)
        return
    cache = args.cache or (args.data / "cache")
    pred_dir = args.data / "reconstruct"
    if args.stage == "run":
        work = [(it, args.data, cache, pred_dir) for it in items]
        if args.workers > 1:
            with ProcessPoolExecutor(
                args.workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                list(pool.map(solve_one, work))
        else:
            for w in work:
                solve_one(w)
    records = [score_one(it, args.data, pred_dir, args.device) for it in items]
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps({"surfaces": records}, indent=2, allow_nan=False) + "\n")
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
