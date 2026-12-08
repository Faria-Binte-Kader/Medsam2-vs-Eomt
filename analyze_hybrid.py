"""Tables and figures for a finished hybrid run (reads files only).

  python analyze_hybrid.py --hybrid-dir results/hybrid/ext_nall --out-dir figures

Writes hybrid_threshold_table.csv, hybrid_volume_agreement.csv, fig_hybrid_threshold.png and fig_hybrid_proposals.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import metrics as M

INK, GREY, LIGHT, BG = "#1A1D21", "#5C6166", "#8A8F94", "#FBFBF8"
HYBRID_C, EOMT_C, FALSE_C = "#1F6F66", "#8A8F94", "#C2571A"


def tag(t):
    return f"{t:g}ml"


def threshold_table(vol, prop, grid, split):
    """vol: run_hybrid volume rows; prop: its proposal rows. One row per threshold."""
    rows = []
    for t in grid:
        rec = {"split": split, "min_proposal_ml": t}
        for model, prefix in (("hybrid", "hybrid"), ("eomt_only", "eomt")):
            g = vol[vol.condition == f"{prefix}_min{tag(t)}"]
            pp = g.groupby("patient_id")[["dice", "iou"]].mean()
            lo, hi = M.bootstrap_ci(pp.dice.values, C.BOOTSTRAP["n"], C.BOOTSTRAP["seed"])
            ratio = (g.pred_volume_ml / g.gt_volume_ml)
            rec.update({f"{prefix}_dice": pp.dice.mean(), f"{prefix}_dice_lo": lo, f"{prefix}_dice_hi": hi, f"{prefix}_iou": pp.iou.mean(),
                        f"{prefix}_volume_ratio_median": float(ratio.median()), f"{prefix}_n_patients": len(pp)})
        used = prop[prop.volume_ml >= t]
        rec.update({"proposals_used": len(used), "false_proposals_used": int((~used.touches_gt).sum()),
                    "empty_patients_hybrid": int((vol[vol.condition == f"hybrid_min{tag(t)}"].pred_volume_ml == 0).sum())})
        rows.append(rec)
    return pd.DataFrame(rows)


def volume_agreement(hv, mv, selected):
    """Per-patient predicted vs true tumor volume (mL) for MedSAM2 exact box, EoMT alone and the selected hybrid (test).
    Reports median absolute relative error, median signed relative error and Spearman correlation across patients."""
    from scipy.stats import spearmanr
    srcs = {"MedSAM2 (exact box)": mv[mv.condition == "exact"], "EoMT alone": hv[hv.condition == "eomt_min0ml"],
            f"hybrid (min {selected:g} mL)": hv[hv.condition == f"hybrid_min{tag(selected)}"]}
    rows = []
    for name, g in srcs.items():
        g = g.groupby("patient_id").agg(gt_ml=("gt_volume_ml", "first"), pred_ml=("pred_volume_ml", "first"))
        rel = (g.pred_ml - g.gt_ml) / g.gt_ml
        rows.append({"model": name, "n_patients": len(g), "median_abs_rel_volume_error": float(rel.abs().median()),
                     "median_signed_rel_volume_error": float(rel.median()), "spearman_pred_vs_true_volume": float(spearmanr(g.pred_ml, g.gt_ml)[0])})
    return pd.DataFrame(rows)


def _style(ax):
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(LIGHT)
    ax.tick_params(colors=INK, labelsize=10)
    ax.grid(axis="y", color="#E3E2DC", lw=0.8)
    ax.set_axisbelow(True)


def fig_threshold(tabs, selected, ref, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, facecolor=BG)
    for ax, (split, tb), title in zip(axes, tabs.items(), ("Validation (threshold chosen here)", "Test (14 patients)")):
        _style(ax)
        x = np.arange(len(tb))
        for prefix, col, lab, mk in (("eomt", EOMT_C, "EoMT mask, same filter (no MedSAM2)", "s"), ("hybrid", HYBRID_C, "Hybrid: EoMT boxes + MedSAM2", "o")):
            ax.errorbar(x, tb[f"{prefix}_dice"], yerr=[tb[f"{prefix}_dice"] - tb[f"{prefix}_dice_lo"], tb[f"{prefix}_dice_hi"] - tb[f"{prefix}_dice"]],
                        color=col, lw=2, marker=mk, ms=7, mec=BG, mew=1.5, capsize=3, elinewidth=1, label=lab, zorder=3)
        k = list(tb.min_proposal_ml).index(selected)
        ax.axvspan(k - 0.35, k + 0.35, color=HYBRID_C, alpha=0.08, lw=0)
        ax.text(k, 0.03, "selected\non validation", ha="center", va="bottom", fontsize=8.5, color=GREY)
        if ref is not None and split == "test":
            ax.axhline(ref, color=INK, ls="--", lw=1.3, zorder=1)
            ax.text(-0.3, ref + 0.012, f"MedSAM2 with exact boxes {ref:.2f}", fontsize=9.5, color=INK, va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels(["0\n(no filter)" if t == 0 else f"{t:g}" for t in tb.min_proposal_ml])
        ax.set_xlabel("minimum proposal volume (mL)", fontsize=10, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.4, len(tb) - 0.6)
    axes[0].set_ylabel("3D Dice (per-patient mean, 95% CI)", fontsize=10, color=INK)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)


def fig_proposals(prop, threshold, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 5.0), facecolor=BG)
    _style(ax)
    ax.grid(axis="x", color="#E3E2DC", lw=0.8)
    for touches, col, mk, lab in ((True, HYBRID_C, "o", "touches a true tumor"), (False, FALSE_C, "X", "touches no tumor (false alarm)")):
        g = prop[prop.touches_gt == touches]
        ax.scatter(g.volume_ml, g.medsam2_volume_ml, s=34, c=col, marker=mk, edgecolors=BG, linewidths=0.8, alpha=0.9,
                   label=f"{lab}, n={len(g)}", zorder=3)
    prop = prop[prop.medsam2_volume_ml > 0]  # empty masks cannot be drawn on a log axis
    lim = [min(prop.volume_ml.min(), prop.medsam2_volume_ml.min()) * 0.7, prop.medsam2_volume_ml.max() * 1.5]
    ax.plot(lim, lim, color=LIGHT, ls="--", lw=1.1, zorder=1)
    ax.text(3, 1.6, "same volume as the EoMT component", fontsize=8.5, color=GREY, rotation=33, ha="center", va="top")
    ax.axvline(threshold, color=GREY, ls=":", lw=1.2)
    ax.text(threshold * 1.08, lim[0] * 1.6, f"{threshold:g} mL filter", fontsize=8.5, color=GREY)
    big = prop[(~prop.touches_gt) & (prop.volume_ml >= threshold)]
    for _, r in big.iterrows():
        ax.annotate(f"patient {int(r.patient_id)}: {r.volume_ml:.0f} mL\nbecomes {r.medsam2_volume_ml:,.0f} mL", (r.volume_ml, r.medsam2_volume_ml),
                    xytext=(22, -34), textcoords="offset points", ha="left", va="top", fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("volume of the EoMT component (mL)", fontsize=10, color=INK)
    ax.set_ylabel("volume MedSAM2 draws from its box (mL)", fontsize=10, color=INK)
    ax.set_title("Test proposals: MedSAM2 draws a mask for every box", fontsize=11, color=INK, loc="left")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor=BG, edgecolor="none", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hybrid-dir", default=str(C.OUTPUT_DIR / "hybrid" / "ext_nall"))
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--medsam2-csv", default="reports/medsam2/test-unbounded/volume_metrics.csv")
    a = ap.parse_args()
    hy, out = Path(a.hybrid_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel = json.loads((hy / "selection.json").read_text())
    selected, grid = float(sel["selected_min_proposal_ml"]), [float(g) for g in sel["grid"]]
    tabs, props = {}, {}
    for split in ("val", "test"):
        vol, props[split] = pd.read_csv(hy / f"{split}_volume_metrics.csv"), pd.read_csv(hy / f"{split}_proposals.csv")
        tabs[split] = threshold_table(vol, props[split], grid, split)
    table = pd.concat(tabs.values(), ignore_index=True)
    table.to_csv(out / "hybrid_threshold_table.csv", index=False)
    ref = None
    if Path(a.medsam2_csv).exists():
        m = pd.read_csv(a.medsam2_csv)
        ref = float(m[m.condition == "exact"].groupby("patient_id").dice.mean().mean())
    ref_vol = pd.read_csv(a.medsam2_csv) if Path(a.medsam2_csv).exists() else None
    if ref_vol is not None:
        va = volume_agreement(pd.read_csv(hy / "test_volume_metrics.csv"), ref_vol, selected)
        va.to_csv(out / "hybrid_volume_agreement.csv", index=False)
        print(va.round(3).to_string(index=False), "\n")
    fig_threshold(tabs, selected, ref, out / "fig_hybrid_threshold.png")
    fig_proposals(props["test"], selected, out / "fig_hybrid_proposals.png")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {out}/hybrid_threshold_table.csv, fig_hybrid_threshold.png, fig_hybrid_proposals.png")


if __name__ == "__main__":
    main()
