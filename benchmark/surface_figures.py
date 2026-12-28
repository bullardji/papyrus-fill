"""Render multi-scroll sparse-guide reconstruction figures for docs/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from figures import multi_overlay
from matplotlib.lines import Line2D

from papyrus_fill.data import ct_url
from papyrus_fill.imaging import axial_ct, axial_window, contrast, cuts, texture
from papyrus_fill.mesh import Mesh
from papyrus_fill.volume import Volume


def render_summary(results_json: Path, out_path: Path):
    doc = json.loads(results_json.read_text())
    ev = [r for r in doc["surfaces"] if r["role"] != "development"]
    # Order by scroll then score descending for clean visual grouping
    scroll_order = ["PHerc0139", "PHerc0211", "PHerc1447", "PHerc0841", "PHerc0343"]
    ev.sort(key=lambda r: (scroll_order.index(r["scroll"]), -r["papyrus"]["score"]))

    fig = plt.figure(figsize=(15.5, 8.2), facecolor="#0f1419")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], wspace=0.22, hspace=0.34)
    ax_bar = fig.add_subplot(gs[:, 0])
    ax_area = fig.add_subplot(gs[0, 1])
    ax_chk = fig.add_subplot(gs[1, 1])

    for ax in (ax_bar, ax_area, ax_chk):
        ax.set_facecolor("#151c24")
        ax.tick_params(colors="#d0dce6", labelsize=9.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#334150")

    # Left: All 12 held-out surfaces across 5 scrolls
    y = np.arange(len(ev))
    tps = [r["upstream"]["score"] * 100 for r in ev]
    pap = [r["papyrus"]["score"] * 100 for r in ev]
    chk = [r["checkpoints"]["med"]["risk"]["score"] * 100 for r in ev]
    labels = [f"{r['id']}  ({r['guides']}g)" for r in ev]

    h = 0.27
    ax_bar.barh(y + h, tps, height=h, color="#ff6b6b", alpha=0.88, label="Upstream TPS (same guides)")
    ax_bar.barh(y, pap, height=h, color="#4bf5c8", alpha=0.95, label="Papyrus Fill v0.3 (CPU)")
    ax_bar.barh(
        y - h, chk, height=h, color="#60a5fa", alpha=0.92, label="+0.35% Risk Checkpoints"
    )
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels, fontsize=9.2, color="#eef4f8")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 108)
    ax_bar.set_xlabel("Upstream surface score (0–100)", color="#d0dce6", fontsize=10)
    ax_bar.set_title(
        "Held-out 12-surface benchmark across 5 scrolls (0.75% sparse guides, 1.06M vertices)",
        color="#eef4f8",
        fontsize=11,
        fontweight="bold",
        pad=26,
    )
    ax_bar.grid(axis="x", color="#273340", linestyle="--", alpha=0.6)
    for i, (t_v, p_v, c_v) in enumerate(zip(tps, pap, chk)):
        ax_bar.text(
            c_v + 1.0, i - h, f"{c_v:.1f}", va="center", color="#93c5fd", fontsize=8.3, fontweight="bold"
        )
        ax_bar.text(
            p_v + 1.0, i, f"{p_v:.1f} (+{p_v - t_v:.0f})", va="center", color="#6ee7b7", fontsize=8.3
        )
    ax_bar.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.055),
        ncol=3,
        frameon=False,
        labelcolor="#eef4f8",
        fontsize=8.6,
    )

    # Top-right: Area within <= 2 voxels (cm^2) by scroll (held-out)
    by_scroll = doc["held_out_by_scroll"]
    sc_names = [s for s in scroll_order if s in by_scroll]
    x = np.arange(len(sc_names))
    w = 0.26
    a_tps = [by_scroll[s]["within_2vox_mm2_tps"] / 100.0 for s in sc_names]
    a_pap = [by_scroll[s]["within_2vox_mm2_papyrus"] / 100.0 for s in sc_names]
    a_chk = [by_scroll[s]["within_2vox_mm2_med_risk"] / 100.0 for s in sc_names]

    ax_area.bar(x - w, a_tps, width=w, color="#ff6b6b", alpha=0.88, label="Upstream TPS")
    ax_area.bar(x, a_pap, width=w, color="#4bf5c8", alpha=0.95, label="Papyrus Fill v0.3")
    ax_area.bar(x + w, a_chk, width=w, color="#60a5fa", alpha=0.92, label="+0.35% Risk Pins")
    ax_area.set_xticks(x)
    ax_area.set_xticklabels(
        [f"{s}\n(n={by_scroll[s]['n']})" for s in sc_names], color="#eef4f8", fontsize=9
    )
    ax_area.set_yscale("log")
    ax_area.set_ylim(0.5, 550)
    ax_area.set_ylabel("Recovered area ≤ 2 vx (cm², log)", color="#d0dce6", fontsize=9.5)
    ax_area.set_title(
        "Crisp papyrus area (≤ 2 vx): 234.6 cm² vs 63.2 cm² TPS (3.7×)",
        color="#eef4f8",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_area.grid(axis="y", color="#273340", linestyle="--", alpha=0.6)
    for i, (tv, pv) in enumerate(zip(a_tps, a_pap)):
        ax_area.text(i, pv * 1.12, f"{pv / max(tv, 1e-6):.1f}×", ha="center", color="#6ee7b7", fontsize=8.5, fontweight="bold")

    # Bottom-right: Risk-directed vs Random checkpoint gain on all 12 held-out surfaces
    d_risk = [
        (r["checkpoints"]["med"]["risk"]["score"] - r["papyrus"]["score"]) * 100 for r in ev
    ]
    d_rand = [
        (r["checkpoints"]["med"]["random"]["score"] - r["papyrus"]["score"]) * 100 for r in ev
    ]
    xi = np.arange(len(ev))
    ax_chk.bar(xi - 0.19, d_risk, width=0.38, color="#60a5fa", label="Risk-directed pins (+3.04 avg)")
    ax_chk.bar(xi + 0.19, d_rand, width=0.38, color="#94a3b8", alpha=0.8, label="Random pins (+1.42 avg)")
    ax_chk.set_xticks(xi)
    ax_chk.set_xticklabels(
        [r["id"].replace("PHerc", "").replace("_w0", " w") for r in ev],
        rotation=35,
        ha="right",
        fontsize=8,
        color="#d0dce6",
    )
    ax_chk.set_ylim(0, 4.7)
    ax_chk.set_ylabel("Score gain Δ (pts)", color="#d0dce6", fontsize=9.5)
    ax_chk.set_title(
        "Risk-directed vs random depth checkpoints (12/12 wins, 2.1× gain/click)",
        color="#eef4f8",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_chk.grid(axis="y", color="#273340", linestyle="--", alpha=0.6)
    ax_chk.legend(
        loc="upper right",
        frameon=True,
        facecolor="#10161d",
        edgecolor="#334150",
        labelcolor="#eef4f8",
        fontsize=8.5,
    )

    fig.suptitle(
        "Papyrus Fill v0.3 · Whole-Surface Sparse-Guide Reconstruction (Locked Held-Out Evaluation, CPU Only, <580 MB RAM)",
        color="#eef4f8",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out_path, flush=True)


def render_walkthrough(data: Path, cache: Path, results_json: Path, out_path: Path):
    doc = json.loads(results_json.read_text())
    by_id = {r["id"]: r for r in doc["surfaces"]}
    # Three held-out surfaces from three different scrolls (strong, sparse-M7, First Letters)
    cases = [
        ("PHerc0139_w047", "Held-out PHerc0139 w047 (3,536 mm²)"),
        ("PHerc0211_lines", "Held-out PHerc0211 lines (638 mm², sparse-M7 scroll)"),
        ("PHerc1447_w060", "Held-out PHerc1447 w060 (2,053 mm², First Letters scroll)"),
    ]
    fig, axes = plt.subplots(
        len(cases), 4, figsize=(18.0, 4.7 * len(cases)), gridspec_kw={"wspace": 0.06, "hspace": 0.28}
    )
    fig.patch.set_facecolor("#0f1419")
    fig.suptitle(
        "Whole-Surface Reconstruction from <1% Sparse Guides — Flattened CT Fibers & Axial Slices (3 Held-Out Scrolls)",
        color="#eef4f8",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )

    for row, (sid, desc) in enumerate(cases):
        rec = by_id[sid]
        m = Mesh.read(data / "meshes" / sid)
        d = np.load(data / "reconstruct" / f"{sid}.npz")
        pl = np.load(data / "plate" / f"{sid}.npz")
        k = d["known"]
        t = d["target"]
        valid = k | d["solved"]
        # Pick a focused 44x56 grid interior crop (~8x10 mm) so papyrus fibers are crisp at 150 dpi
        rr, cc = np.nonzero(t & m.valid)
        r_mid, c_mid = int(np.median(rr)), int(np.median(cc))
        r0 = max(0, min(m.valid.shape[0] - 44, r_mid - 22))
        c0 = max(0, min(m.valid.shape[1] - 56, c_mid - 28))
        r1 = min(m.valid.shape[0], r0 + 44)
        c1 = min(m.valid.shape[1], c0 + 56)
        sl = np.s_[r0:r1, c0:c1]
        print(f"Rendering CT walkthrough {sid} crop {r0}:{r1}, {c0}:{c1}...", flush=True)

        vol = Volume(ct_url(rec["scroll"]), cache, jobs=6)
        v_sub = valid[sl] & m.valid[sl]
        t_sub = t[sl] & m.valid[sl]

        tex_tps = texture(vol, pl["points"][sl], v_sub)
        tex_pap = texture(vol, d["points"][sl], v_sub)
        tex_gt = texture(vol, m.points[sl], v_sub)
        vals = np.concatenate(
            [x[np.isfinite(x)] for x in (tex_tps, tex_pap, tex_gt) if np.isfinite(x).any()]
        )
        lo, hi = np.nanpercentile(vals, [1.5, 98.5])
        im_tps = contrast(tex_tps, lo, hi)
        im_pap = contrast(tex_pap, lo, hi)
        im_gt = contrast(tex_gt, lo, hi)

        z_slice, low, size = axial_window(m.points[sl], v_sub, t_sub, margin=28)
        size = np.maximum(size, 220)
        xy_img, origin = axial_ct(vol, z_slice, low, size)
        im_xy = multi_overlay(
            xy_img,
            origin,
            [
                (*cuts(pl["points"][sl], v_sub, t_sub, z_slice), "#ff5a5f", 5, False),
                (*cuts(m.points[sl], v_sub, t_sub, z_slice), "#ffc04d", 6, False),
                (*cuts(d["points"][sl], v_sub, t_sub, z_slice), "#4bf5c8", 4, False),
            ],
            factor=2,
        )
        vol.clear()

        titles = [
            f"Upstream TPS ({rec['upstream']['score']*100:.1f} score)",
            f"Papyrus Fill v0.3 ({rec['papyrus']['score']*100:.1f} score)",
            "Reference human-traced sheet",
            f"Axial XY CT (Z={z_slice})",
        ]
        for col, (im, sub) in enumerate(zip([im_tps, im_pap, im_gt, im_xy], titles)):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray" if col < 3 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#2c3a47")
            ax.set_title(sub, color="#c8d6e5", fontsize=10, pad=5)

        hdr = (
            f"{desc} — {rec['guides']} sparse guides ({rec['guide_pct']:.2f}%) → "
            f"{rec['target_cells']:,} vertices | TPS {rec['upstream']['score']*100:.1f} → "
            f"Papyrus {rec['papyrus']['score']*100:.1f} (+risk pins {rec['checkpoints']['med']['risk']['score']*100:.1f}) | "
            f"Largest bad: {rec['upstream']['largest_bad_component']:,} → {rec['papyrus']['largest_bad_component']:,}"
        )
        y_top = max(axes[row, c].get_position().y1 for c in range(4))
        fig.text(
            0.5,
            y_top + 0.028,
            hdr,
            ha="center",
            va="bottom",
            color="#eef4f8",
            fontsize=10.5,
            fontweight="bold",
        )

    handles = [
        Line2D([0], [0], color="#ffc04d", lw=3, label="Reference sheet"),
        Line2D([0], [0], color="#4bf5c8", lw=2.5, label="Papyrus Fill v0.3 (CPU, <1% guides)"),
        Line2D([0], [0], color="#ff6b6b", lw=2, label="Upstream thin-plate spline (same guides)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        labelcolor="#eef4f8",
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.008),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", out_path, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    render_summary(args.results, args.out_dir / "surfaces-summary.png")
    render_walkthrough(args.data, args.cache, args.results, args.out_dir / "surfaces-walkthrough.png")


if __name__ == "__main__":
    main()
