"""Report-sized figures (3.4 in single column, 7.2 in full width) from finished results (reads files only).

  python make_report_figures.py --out-dir figures/report

Writes fig_r_learning, fig_r_patients, fig_r_threshold, fig_r_proposals and fig_r_cases (crops of the make_case_figures.py output).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import metrics as M
import analyze_hybrid as A

INK, GREY, LIGHT, BG = "#1A1D21", "#5C6166", "#8A8F94", "#FFFFFF"
TEAL, ORANGE, RULE = "#1F6F66", "#C2571A", "#E3E2DC"
COL, FULL = 3.4, 7.2


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
                         "axes.edgecolor": LIGHT, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    return plt


def _style(ax, grid="y"):
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color=RULE, lw=0.6)
    ax.set_axisbelow(True)


def medsam2_ref(csv):
    m = pd.read_csv(csv)
    return {c: float(g.groupby("patient_id").dice.mean().mean()) for c, g in m.groupby("condition")}


def fig_learning(cv, ref, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(COL, 2.55), facecolor=BG)
    _style(ax)
    x = np.arange(len(cv))
    ax.errorbar(x, cv.dice_mean, yerr=[cv.dice_mean - cv.dice_ci95_lo, cv.dice_ci95_hi - cv.dice_mean], color=TEAL, marker="o", ms=4, lw=1.4,
                capsize=2, elinewidth=0.8, zorder=3)
    multi = cv[cv.n_runs > 1]
    for col in ("run_min", "run_max"):
        ax.scatter(multi.index, multi[col], s=12, facecolors="none", edgecolors=TEAL, linewidths=0.8, zorder=4)
    for c, col, ls, dy, va in (("exact", INK, "--", 0.012, "bottom"), ("mild", GREY, "--", -0.012, "top"), ("strong", LIGHT, ":", 0.012, "bottom")):
        ax.axhline(ref[c], color=col, ls=ls, lw=1.0, zorder=1)
        ax.text(-0.35, ref[c] + dy, f"MedSAM2, {c} box {ref[c]:.2f}", fontsize=6.3, color=col, va=va)
    k = int(np.flatnonzero((cv.series == "extension").values)[0])
    ax.axvline(k - 0.5, color=LIGHT, ls=":", lw=0.8)
    ax.text(k - 0.42, 0.03, "added\nlater", fontsize=6, color=GREY, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(list(cv.n_train_patients))
    ax.set_xlabel("labeled training patients for EoMT")
    ax.set_ylabel("test 3D Dice")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.4, len(cv) - 0.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)


def fig_patients(pe, hybrid, out):
    plt = _plt()
    d = pe.set_index("patient_id").join(hybrid.rename("hybrid")).sort_values("gt_ml", ascending=False)
    fig, ax = plt.subplots(figsize=(COL, 3.7), facecolor=BG)
    _style(ax, "x")
    y = np.arange(len(d))
    lo, hi = d[["medsam2_exact_dice", "dice", "hybrid"]].min(1), d[["medsam2_exact_dice", "dice", "hybrid"]].max(1)
    ax.hlines(y, lo, hi, color=RULE, lw=2.0, zorder=1)
    ax.scatter(d.medsam2_exact_dice, y, s=22, marker="D", color=INK, label="MedSAM2, exact box", zorder=3, linewidths=0)
    ax.scatter(d.dice, y, s=24, marker="o", color=TEAL, label="EoMT (179 patients)", zorder=4, linewidths=0)
    ax.scatter(d.hybrid, y, s=26, marker="s", color=ORANGE, label="hybrid (min 10 mL)", zorder=5, linewidths=0)
    ax.set_yticks(y)
    ax.set_yticklabels([f"p{p}  ({v:,.0f} mL)" if v >= 10 else f"p{p}  ({v:.1f} mL)" for p, v in zip(d.index, d.gt_ml)], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("test 3D Dice")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), frameon=True, facecolor=BG, edgecolor="none", framealpha=0.95, fontsize=6.3)
    fig.tight_layout(pad=0.4)
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)


def fig_threshold(tabs, selected, ref_exact, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.45), sharey=True, facecolor=BG)
    for ax, (split, tb), title in zip(axes, tabs.items(), ("Validation (threshold chosen here)", "Test (14 patients)")):
        _style(ax)
        x = np.arange(len(tb))
        for pre, col, lab, mk in (("eomt", LIGHT, "EoMT mask, same filter (no MedSAM2)", "s"), ("hybrid", ORANGE, "hybrid: EoMT boxes + MedSAM2", "o")):
            ax.errorbar(x, tb[f"{pre}_dice"], yerr=[tb[f"{pre}_dice"] - tb[f"{pre}_dice_lo"], tb[f"{pre}_dice_hi"] - tb[f"{pre}_dice"]], color=col,
                        lw=1.4, marker=mk, ms=4, mec=BG, mew=0.8, capsize=2, elinewidth=0.7, label=lab, zorder=3)
        k = list(tb.min_proposal_ml).index(selected)
        ax.axvspan(k - 0.35, k + 0.35, color=ORANGE, alpha=0.07, lw=0)
        ax.text(k, 0.02, "selected on\nvalidation", ha="center", va="bottom", fontsize=6, color=GREY)
        if split == "test":
            ax.axhline(ref_exact, color=INK, ls="--", lw=1.0)
            ax.text(-0.3, ref_exact + 0.012, f"MedSAM2, exact box {ref_exact:.2f}", fontsize=6.3, va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels(["0 (none)" if t == 0 else f"{t:g}" for t in tb.min_proposal_ml])
        ax.set_xlabel("minimum proposal volume (mL)")
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.4, len(tb) - 0.6)
    axes[0].set_ylabel("3D Dice (mean, 95% CI)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6.3)
    fig.tight_layout(pad=0.4)
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)


def fig_proposals(prop, threshold, out):
    plt = _plt()
    counts = {t: int((prop.touches_gt == t).sum()) for t in (True, False)}
    prop = prop[prop.medsam2_volume_ml > 0]  # empty masks cannot be drawn on a log axis
    fig, ax = plt.subplots(figsize=(COL, 3.0), facecolor=BG)
    _style(ax, "both")
    for touches, col, mk, lab in ((True, TEAL, "o", "touches a tumor"), (False, ORANGE, "x", "touches no tumor")):
        g = prop[prop.touches_gt == touches]
        ax.scatter(g.volume_ml, g.medsam2_volume_ml, s=9 if touches else 8, c=col, marker=mk, linewidths=0.6 if not touches else 0, alpha=0.85,
                   label=f"{lab} (n={counts[touches]})", zorder=3)
    lim = [prop.volume_ml.min() * 0.7, prop.medsam2_volume_ml.max() * 1.5]
    ax.plot(lim, lim, color=LIGHT, ls="--", lw=0.8, zorder=1)
    ax.axvline(threshold, color=GREY, ls=":", lw=0.9)
    for _, r in prop[(~prop.touches_gt) & (prop.volume_ml >= threshold)].iterrows():
        ax.annotate(f"p{int(r.patient_id)}: {r.volume_ml:.0f} mL\n-> {r.medsam2_volume_ml:,.0f} mL", (r.volume_ml, r.medsam2_volume_ml), xytext=(14, -22),
                    textcoords="offset points", fontsize=6, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("volume of the EoMT component (mL)")
    ax.set_ylabel("volume MedSAM2 draws from its box (mL)")
    ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor="none", framealpha=0.9, fontsize=6.3)
    fig.tight_layout(pad=0.4)
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
def segments(profile, min_gap):
    """Index ranges [(start, stop)] of True runs in a boolean profile, merging runs separated by fewer than min_gap False entries."""
    runs, start, last = [], None, None
    for i, v in enumerate(profile):
        if v:
            if start is None:
                start = i
            elif i - last > min_gap:
                runs.append((start, last + 1))
                start = i
            last = i
    if start is not None:
        runs.append((start, last + 1))
    return runs


def case_rows(img):
    """Pixel row ranges (row 1, row 2) of a case figure. Image bands are the rows where most of the width is picture (text rows are sparse)."""
    nonwhite = (img < 245).any(2)
    dense = nonwhite.mean(1) > 0.3
    bands = [b for b in segments(dense, 3) if b[1] - b[0] > 100]
    text_top = segments(nonwhite.any(1), 3)[1][0]
    cut = bands[0][1] - 13  # row-2 title overlaps the last ~13 picture rows of row 1
    return (text_top, cut), (cut, bands[1][1])


def overlay_rows(band):
    """Rows of the band holding contour or box colors (cyan ground truth, magenta model, yellow box), as (first, last) or None."""
    r, g, b = (band[..., i].astype(int) for i in range(3))
    hit = ((r < 80) & (g > 180) & (b > 200)) | ((r > 200) & (g < 110) & (b > 170)) | ((r > 230) & (g > 190) & (b < 60))
    ys = np.flatnonzero(hit.any(1))
    return (int(ys.min()), int(ys.max())) if ys.size else None


def crop_case(png, row, keep_cols=(2, 3, 4), margin=60, min_height=280):
    """Row `row` (0 or 1) of a case figure restricted to the model columns, with the picture cut vertically around the contours.

    The panel titles (the first rows of the band) are kept; the picture below them is cut to the colored rows plus `margin` pixels,
    at least `min_height` pixels, the same window for all panels of the row. Returns an RGB array."""
    from PIL import Image
    img = np.asarray(Image.open(png).convert("RGB"))
    r0, r1 = case_rows(img)[row]
    band = img[r0:r1]
    dense = (band < 245).any(2).mean(1) > 0.3
    pic0 = int(np.flatnonzero(dense)[0])
    cols = segments((band < 245).any(2).any(0), 25)
    assert len(cols) == 5, f"{png}: expected 5 panels, found {len(cols)}"
    c0, c1 = cols[keep_cols[0]][0], cols[keep_cols[-1]][1]
    band = band[:, max(c0 - 6, 0):c1 + 6]
    pic = band[pic0:]
    ov = overlay_rows(pic)
    if ov is not None:
        mid, half = (ov[0] + ov[1]) / 2, max((ov[1] - ov[0]) / 2 + margin, min_height / 2)
        lo = int(max(0, min(mid - half, pic.shape[0] - 2 * half)))
        pic = pic[lo:int(min(pic.shape[0], lo + 2 * half))]
    return np.concatenate([band[:pic0], pic], 0)


def fig_cases(spec, case_dir, out):
    """spec: list of (png name, row, label). One axis per crop, stacked, each with a bold label above it."""
    plt = _plt()
    crops = [(crop_case(Path(case_dir) / n, r), lab) for n, r, lab in spec]
    gap = 0.2
    hs = [c.shape[0] / c.shape[1] * FULL + gap for c, _ in crops]
    total = sum(hs)
    fig = plt.figure(figsize=(FULL, total), facecolor=BG)
    top = 1.0
    for (c, lab), h in zip(crops, hs):
        ax = fig.add_axes([0, top - h / total, 1, (h - gap) / total])
        ax.imshow(c)
        ax.axis("off")
        fig.text(0.004, top - 0.02 / total, lab, fontsize=7.5, fontweight="bold", va="top", color=INK)
        top -= h / total
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="figures/report")
    ap.add_argument("--hybrid-dir", default=str(C.OUTPUT_DIR / "hybrid" / "ext_nall"))
    ap.add_argument("--errors-dir", default="figures/errors_ext_nall")
    ap.add_argument("--case-dir", default="figures/cases")
    ap.add_argument("--medsam2-csv", default="reports/medsam2/test-unbounded/volume_metrics.csv")
    a = ap.parse_args()
    out, hy = Path(a.out_dir), Path(a.hybrid_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel = json.loads((hy / "selection.json").read_text())
    selected, grid = float(sel["selected_min_proposal_ml"]), [float(g) for g in sel["grid"]]
    ref = medsam2_ref(a.medsam2_csv)
    fig_learning(pd.read_csv("figures/eomt_learning_curve.csv", dtype={"n_train_patients": str}), ref, out / "fig_r_learning.png")
    tv = pd.read_csv(hy / "test_volume_metrics.csv")
    hyb = tv[tv.condition == f"hybrid_min{A.tag(selected)}"].groupby("patient_id").dice.mean()
    fig_patients(pd.read_csv(Path(a.errors_dir) / "patient_errors.csv"), hyb, out / "fig_r_patients.png")
    tabs = {s: A.threshold_table(pd.read_csv(hy / f"{s}_volume_metrics.csv"), pd.read_csv(hy / f"{s}_proposals.csv"), grid, s) for s in ("val", "test")}
    fig_threshold(tabs, selected, ref["exact"], out / "fig_r_threshold.png")
    fig_proposals(pd.read_csv(hy / "test_proposals.csv"), selected, out / "fig_r_proposals.png")
    cd = Path(a.case_dir)
    if (cd / "p83_arterial.png").exists():
        fig_cases([("p5_portal.png", 0, "A. Best for MedSAM2 (patient 5, portal phase, 39 mL)"),
                   ("p83_arterial.png", 0, "B. Worst for EoMT, largest gain for the hybrid (patient 83, 681 mL)"),
                   ("p39_arterial.png", 0, "C. Worst for MedSAM2 and the hybrid (patient 39, three nodules, 8.9 mL)"),
                   ("p39_arterial.png", 1, "D. Same patient, slice with the largest false alarm of EoMT")], cd, out / "fig_r_cases.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
