"""Render inspection panels and benchmark summary charts for docs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fixtures import mesh as fetch_mesh
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw
from predict import inputs
from scipy import ndimage as ndi

from papyrus_fill.data import ct_url
from papyrus_fill.geometry import prepare
from papyrus_fill.imaging import axial_ct, axial_window, contrast, cuts, texture
from papyrus_fill.mesh import Mesh, select
from papyrus_fill.volume import Volume


def outline_mask(image, target_mask, color=(75, 245, 200)):
    """Draw a crisp 2px outline of the filled region onto a flattened CT image."""
    rgb = np.array(image.convert("RGB"))
    zoom = (rgb.shape[0] / target_mask.shape[0], rgb.shape[1] / target_mask.shape[1])
    up = ndi.zoom(target_mask.astype("f4"), zoom, order=0) > 0.5
    edge = up & ~ndi.binary_erosion(up, iterations=2)
    rgb[edge] = color
    return Image.fromarray(rgb)


def multi_overlay(xy_img, origin, overlays, factor=2):
    """Overlay multiple surfaces onto an axial XY CT slice in painter order."""
    out = xy_img.convert("RGB").resize(
        (xy_img.width * factor, xy_img.height * factor), Image.Resampling.BILINEAR
    )
    draw = ImageDraw.Draw(out)
    for lines, selected, color, width, show_context in overlays:
        if show_context:
            paths = (
                np.rint((lines[~selected] - origin + 0.5) * factor - 0.5)
                .astype("i4")
                .reshape(-1, 4)
            )
            for line in paths:
                draw.line(tuple(map(int, line)), fill="#9bb8d3", width=max(1, width - 1))
        paths = (
            np.rint((lines[selected] - origin + 0.5) * factor - 0.5)
            .astype("i4")
            .reshape(-1, 4)
        )
        for line in paths:
            draw.line(tuple(map(int, line)), fill=color, width=width)
    return out


def render_masked_walkthrough(cases_spec, data, results_json, out_path, title):
    res_map = {c["name"]: c for c in json.loads(results_json.read_text())["cases"]}
    n_rows = len(cases_spec)
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(15.5, 4.9 * n_rows), gridspec_kw={"wspace": 0.08, "hspace": 0.28}
    )
    if n_rows == 1:
        axes = axes[None, :]
    fig.patch.set_facecolor("#0f1419")
    fig.suptitle(title, color="#eef4f8", fontsize=15, fontweight="bold", y=0.985)

    for row_idx, (case_id, label) in enumerate(cases_spec):
        rec = res_map[case_id]
        ref_path = data / "cases" / f"{case_id}.npz"
        with np.load(ref_path) as z:
            gt = z["P"].astype("f8")
        pts, known, target = inputs(ref_path)
        patch = prepare(pts, known, target)
        with np.load(data / "predictions/papyrus" / f"{case_id}.npz") as a:
            pap = a["Q"].astype("f8")
        with np.load(data / "predictions/plate" / f"{case_id}.npz") as a:
            plt_surf = a["Q"].astype("f8")
        blend_path = data / "predictions/blend" / f"{case_id}.npz"
        blend_surf = np.load(blend_path)["Q"].astype("f8") if blend_path.exists() else None

        vol = Volume(ct_url(rec["scroll"]), data / "cache", jobs=6)
        sl = patch.box
        t_sub = target[sl]
        v_sub = known[sl] | t_sub

        # Flattened CT for Papyrus Fill and Reference using shared contrast bounds
        tex_pap = texture(vol, pap[sl], v_sub)
        tex_gt = texture(vol, gt[sl], v_sub)
        lo, hi = np.nanpercentile(np.concatenate([tex_pap[np.isfinite(tex_pap)], tex_gt[np.isfinite(tex_gt)]]), [1.0, 99.0])
        img_pap = outline_mask(contrast(tex_pap, lo, hi), t_sub, (75, 245, 200))
        img_gt = outline_mask(contrast(tex_gt, lo, hi), t_sub, (255, 192, 77))

        # Axial XY CT slice through median target Z of reference
        z_slice, low, size = axial_window(gt[sl], v_sub, t_sub, margin=48)
        size = np.maximum(size, 220)
        xy_img, origin = axial_ct(vol, z_slice, low, size)
        overlays = [
            (*cuts(plt_surf[sl], v_sub, t_sub, z_slice), "#ff6b6b", 3, True),
            (*cuts(gt[sl], v_sub, t_sub, z_slice), "#ffc04d", 4, False),
            (*cuts(pap[sl], v_sub, t_sub, z_slice), "#4bf5c8", 3, False),
        ]
        if blend_surf is not None:
            overlays.append((*cuts(blend_surf[sl], v_sub, t_sub, z_slice), "#c084fc", 3, False))
        img_xy = multi_overlay(xy_img, origin, overlays, factor=2)

        m = rec["methods"]
        p_sc = m["papyrus"]["score"] * 100
        pl_sc = m["plate"]["score"] * 100
        g_sc = m["G"]["score"] * 100
        p_t = m["papyrus"]["seconds"]
        b_txt = f" | Blend {m['blend']['score']*100:.1f}" if "blend" in m else ""
        hdr = f"{label}: {case_id} ({rec['cells']:,} cells) — Papyrus {p_sc:.1f} ({p_t:.1f}s CPU) vs Plate {pl_sc:.1f}, GrowPatch {g_sc:.1f}{b_txt}"

        titles = [
            "Flattened CT — Papyrus Fill (mint outline)",
            "Flattened CT — Reference surface (amber outline)",
            f"Axial XY CT (Z={z_slice})",
        ]
        for col_idx, (im, sub) in enumerate(zip([img_pap, img_gt, img_xy], titles)):
            ax = axes[row_idx, col_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#2c3a47")
            ax.set_title(sub, color="#c8d6e5", fontsize=10, pad=5)
        axes[row_idx, 1].text(
            0.5,
            1.13,
            hdr,
            transform=axes[row_idx, 1].transAxes,
            ha="center",
            va="bottom",
            color="#eef4f8",
            fontsize=11,
            fontweight="bold",
        )

    legend_handles = [
        Line2D([0], [0], color="#ffc04d", lw=3, label="Reference"),
        Line2D([0], [0], color="#4bf5c8", lw=2.5, label="Papyrus Fill (CPU)"),
        Line2D([0], [0], color="#ff6b6b", lw=2, label="Initial plate"),
        Line2D([0], [0], color="#9bb8d3", lw=2, label="Known anchors"),
    ]
    if any("blend" in res_map[cid]["methods"] for cid, _ in cases_spec):
        legend_handles.append(
            Line2D([0], [0], color="#c084fc", lw=2.5, label="CPU + 1-pass SurfNet blend")
        )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        frameon=False,
        labelcolor="#eef4f8",
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.008),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out_path, flush=True)


def render_natural_gaps(data, nat_runs, out_path):
    natural = json.loads(Path(__file__).with_name("natural.json").read_text())[:2]
    vol = Volume(ct_url("PHerc1447"), data / "cache", jobs=6)
    fig, axes = plt.subplots(
        2, 2, figsize=(13.5, 10.5), gridspec_kw={"wspace": 0.08, "hspace": 0.25}
    )
    fig.patch.set_facecolor("#0f1419")
    fig.suptitle(
        "PHerc1447 Existing Enclosed Gaps — Unverified Qualitative Proposals (No Reference Ground Truth)",
        color="#eef4f8",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    for idx, (meta, run_dir) in enumerate(zip(natural, nat_runs)):
        prefix = meta["mesh"]
        name = prefix.split("/")[0] + "_" + prefix.rsplit("/", 1)[-1]
        mesh_dir = data.parent / "outlines/transfer_mesh" / name
        if not (mesh_dir / "meta.json").exists():
            fetch_mesh(prefix, mesh_dir)
        orig = Mesh.read(mesh_dir)
        draft = Mesh.read(run_dir / "draft.tifxyz")
        target = select(orig.valid, hole=meta["hole"])
        known = orig.valid & ~target
        pts = orig.points.copy()
        pts[~known] = -1
        patch = prepare(pts, known, target)
        plate_q = patch.apply(orig.points, np.zeros_like(patch.target, dtype=float))
        sl = patch.box
        t_sub = target[sl]
        v_sub = known[sl] | t_sub

        tex_pap = texture(vol, draft.points[sl], v_sub)
        img_flat = outline_mask(contrast(tex_pap), t_sub, (75, 245, 200))
        z_slice, low, size = axial_window(draft.points[sl], v_sub, t_sub, margin=48)
        size = np.maximum(size, 220)
        xy_img, origin = axial_ct(vol, z_slice, low, size)
        img_xy = multi_overlay(
            xy_img,
            origin,
            [
                (*cuts(plate_q[sl], v_sub, t_sub, z_slice), "#ff6b6b", 3, True),
                (*cuts(draft.points[sl], v_sub, t_sub, z_slice), "#4bf5c8", 4, False),
            ],
            factor=2,
        )
        rep = json.loads((run_dir / "report.json").read_text())
        seg_name = prefix.split("/")[2]
        row_hdr = (
            f"PHerc1447 {seg_name} — Hole #{meta['hole']} ({meta['cells']:,} missing vertices, "
            f"{rep['seconds_including_m7_io']:.1f}s CPU, weak support {rep['weak_support_fraction']*100:.1f}%, holds: {len(rep['holds'])})"
        )
        for c_idx, (im, sub) in enumerate(
            [
                (img_flat, "Flattened CT across proposed fill (mint outline)"),
                (img_xy, f"Axial XY CT (Z={z_slice}) — Papyrus Fill vs Initial Plate"),
            ]
        ):
            ax = axes[idx, c_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#2c3a47")
            ax.set_title(sub, color="#c8d6e5", fontsize=10, pad=5)
        y_top = max(axes[idx, 0].get_position().y1, axes[idx, 1].get_position().y1)
        fig.text(
            0.5,
            y_top + 0.032,
            row_hdr,
            ha="center",
            va="bottom",
            color="#eef4f8",
            fontsize=10.5,
            fontweight="bold",
        )

    handles = [
        Line2D([0], [0], color="#4bf5c8", lw=2.5, label="Papyrus Fill proposal (unverified)"),
        Line2D([0], [0], color="#ff6b6b", lw=2, label="Initial plate"),
        Line2D([0], [0], color="#9bb8d3", lw=2, label="Existing mesh anchors"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        labelcolor="#eef4f8",
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out_path, flush=True)


def render_summary_chart(primary_json, outlines_json, out_path):
    prim = json.loads(primary_json.read_text())["PHerc0139"]
    outl = json.loads(outlines_json.read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"wspace": 0.24})
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: PHerc0139 Score vs Median Runtime (log scale), zoomed to 81-96
    pts = [
        ("G", "GrowPatch (CPU)", "#f59e0b", "s", (10, -4)),
        ("RFS", "Recto+Surf (GPU)", "#fb923c", "^", (-110, -8)),
        ("RF", "Recto Local (GPU)", "#f97316", "^", (-118, -6)),
        ("S5", "SurfNet S5 (GPU)", "#a855f7", "D", (10, -2)),
        ("GF4Cmed", "Grow+SurfNet (GPU)", "#6366f1", "D", (-122, -6)),
        ("GF4Cmedx1T", "Grow+SurfNet TTA\n(best pub. GPU)", "#4f46e5", "D", (12, -32)),
        ("papyrus", "Papyrus Fill\n(CPU only)", "#0d9488", "*", (-36, 18)),
    ]
    if "blend" in prim and prim["blend"].get("median_seconds"):
        pts.append(("blend", "Papyrus + 1-pass SurfNet\n50/50 blend (GPU*)", "#7c3aed", "P", (12, 8)))

    for key, label, color, marker, offset in pts:
        if key not in prim or prim[key]["median_seconds"] is None:
            continue
        x = prim[key]["median_seconds"]
        y = prim[key]["score"]
        sz = 300 if key == "papyrus" else (170 if key == "blend" else 105)
        ax1.scatter(x, y, s=sz, c=color, marker=marker, edgecolors="#0f172a", linewidths=0.8, zorder=5)
        ax1.annotate(
            f"{label}\n{y:.2f} ({x:.1f}s)",
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if key in ("papyrus", "blend", "GF4Cmedx1T") else "normal",
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.75, "shrinkA": 2, "shrinkB": 5},
        )
    ax1.set_xscale("log")
    ax1.set_xlim(1.5, 420)
    ax1.set_ylim(81.5, 96.5)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.text(
        0.02,
        0.03,
        f"Off-scale geometry baselines: Plate init {prim['plate']['score']:.2f} ({prim['plate']['median_seconds']:.2f}s), Thin-plate E {prim['E']['score']:.2f}",
        transform=ax1.transAxes,
        fontsize=8,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax1.set_xlabel("Median runtime per hole (seconds, log scale; *includes remote CT fetch)", fontsize=9.8)
    ax1.set_ylabel("Normal-error score on PHerc0139 (n = 28, 0–100)", fontsize=10.5)
    ax1.set_title("PHerc0139 Locked Benchmark: Accuracy vs. Speed", fontsize=11.5, fontweight="bold")

    # Panel 2: 3-scroll irregular outlines
    scrolls = ["PHerc0139", "PHerc0211", "PHerc1447"]
    methods = [("plate", "Plate init", "#94a3b8"), ("vc", "VC3D Ceres inpaint", "#f59e0b"), ("papyrus", "Papyrus Fill (CPU)", "#0d9488")]
    present = [m for m in methods if all(m[0] in outl[s] for s in scrolls)]
    x = np.arange(len(scrolls))
    width = 0.25
    for idx, (key, label, color) in enumerate(present):
        vals = [outl[s][key]["score"] for s in scrolls]
        bars = ax2.bar(x + (idx - (len(present) - 1) / 2) * width, vals, width, label=label, color=color, edgecolor="#0f172a", linewidth=0.7)
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.8,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold" if key == "papyrus" else "normal",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s}\n(n=10)" for s in scrolls], fontsize=10)
    ax2.set_ylim(50, 102)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.set_ylabel("Normal-error score (0–100)", fontsize=10.5)
    ax2.set_title("Real Gap Outlines Across Three Scrolls (n = 30)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, fontsize=9.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("primary_json", type=Path)
    parser.add_argument("outlines_json", type=Path)
    parser.add_argument("nat1", type=Path)
    parser.add_argument("nat2", type=Path)
    parser.add_argument("docs", type=Path)
    args = parser.parse_args()

    render_masked_walkthrough(
        [
            ("0139_w059__02_fill_ring_k20_s160__L0", "Median PHerc0139"),
            ("0139_w059__02_fill_ring_k64_s250__L0", "Largest PHerc0139 (250×250)"),
            ("0139_w056__00_fill_ring_k64_s80__L1", "Lowest-scoring PHerc0139"),
        ],
        args.data,
        args.primary_json,
        args.docs / "pherc0139-walkthrough.png",
        "PHerc0139 Held-Out Inspection Cases (Protocol Selection)",
    )
    render_masked_walkthrough(
        [
            ("pherc0211__4_hole_2.3mm", "PHerc0211 Case 1 (2.3 mm)"),
            ("pherc0211__5_hole_1.8mm", "PHerc0211 Case 2 (1.8 mm)"),
        ],
        args.data,
        args.primary_json,
        args.docs / "pherc0211-walkthrough.png",
        "PHerc0211 Held-Out Inspection Cases (Weak-M7 Failure Analysis)",
    )
    render_natural_gaps(
        args.data,
        [args.nat1, args.nat2],
        args.docs / "pherc1447-natural-gaps.png",
    )
    render_summary_chart(
        args.primary_json,
        args.outlines_json,
        args.docs / "benchmark-summary.png",
    )


if __name__ == "__main__":
    main()
