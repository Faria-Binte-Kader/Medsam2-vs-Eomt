"""Pipeline diagram of the hybrid (no data needed).

  python make_diagrams.py --out-dir figures    # fig_hybrid_pipeline.png and report/fig_r_pipeline.png
"""
import argparse
from pathlib import Path

INK, GREY, LIGHT, BG = "#1A1D21", "#5C6166", "#8A8F94", "#FBFBF8"
TEAL, TEAL_BG, SAM_BG, STEP_BG = "#1F6F66", "#E3EFEC", "#ECEBE5", "#F4F3EE"

ROW1 = [("1  CT volume", ["axial slices, 512 x 512", "liver window (HU)", "", "no mask, no prompt"], STEP_BG, LIGHT),
        ("2  EoMT-L", ["automatic, slice by slice", "ViT-L, ADE20K-pretrained", "100 queries, last 4 blocks", "2 classes: background, tumor", "fine-tuned, 179 patients"], TEAL_BG, TEAL),
        ("3  3D tumor mask", ["argmax per pixel,", "slices stacked", "", "no post-processing"], STEP_BG, LIGHT),
        ("4  Proposals", ["26-connected components", "= candidate tumors", "dropped if smaller than t mL", "(t = 10, from validation)"], STEP_BG, LIGHT)]
ROW2 = [("5  Box per proposal", ["key slice = largest area", "box = tight in-plane", "extent on that slice", "(same rule as oracle box)"], STEP_BG, LIGHT),
        ("6  MedSAM2", ["zero-shot, no training", "SAM 2 image encoder", "box prompt encoder", "memory attention across", "slices; mask decoder"], SAM_BG, GREY),
        ("7  Union", ["largest 3D component", "kept per proposal", "(as in the baseline),", "then union over proposals"], STEP_BG, LIGHT),
        ("8  Final 3D mask", ["3D Dice per patient", "against ground truth;", "ground truth is used", "for scoring only"], STEP_BG, LIGHT)]


def box(ax, x, y, w, h, title, lines, face, edge, title_color=INK, fs=1.0):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12", fc=face, ec=edge, lw=1.4, zorder=2))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=11.5 * fs, fontweight="bold", color=title_color, zorder=3)
    ax.text(x + w / 2, y + h - 0.68, "\n".join(lines), ha="center", va="top", fontsize=9.3 * fs, color=INK, linespacing=1.45, zorder=3)


def arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6, shrinkA=0, shrinkB=0), zorder=1)


def hybrid_pipeline(out, figsize=(14, 6.4), fs=1.0, bg=BG, title=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize, facecolor=bg)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.4 if title else 6.0)
    ax.axis("off")
    w, h, gap = 3.1, 2.25, 0.4
    xs = [0.2 + i * (w + gap) for i in range(4)]
    y1, y2 = 3.55, 0.65
    for x, (t, l, f, e) in zip(xs, ROW1):
        box(ax, x, y1, w, h, t, l, f, e, TEAL if "EoMT" in t else INK, fs)
    for x, (t, l, f, e) in zip(xs, ROW2):
        box(ax, x, y2, w, h, t, l, f, e, INK, fs)
    for i in range(3):
        arrow(ax, (xs[i] + w, y1 + h / 2), (xs[i + 1], y1 + h / 2))
        arrow(ax, (xs[i] + w, y2 + h / 2), (xs[i + 1], y2 + h / 2))
    arrow(ax, (xs[3] + w / 2, y1), (xs[3] + w / 2, y1 - 0.3))
    ax.plot([xs[3] + w / 2, xs[0] + w / 2], [y1 - 0.3, y1 - 0.3], color=GREY, lw=1.6, zorder=1)
    arrow(ax, (xs[0] + w / 2, y1 - 0.3), (xs[0] + w / 2, y2 + h))
    if title:
        ax.text(7.0, 6.2, "Hybrid: EoMT proposes the tumors, MedSAM2 draws them", ha="center", va="top", fontsize=13.5 * fs, fontweight="bold", color=INK)
    ax.text(7.0, 0.12, "Ground truth never enters the prompts. In the oracle baseline, step 5 takes its box from the ground-truth mask instead.",
            ha="center", va="bottom", fontsize=9.5 * fs, color=GREY)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200 if title else 300, facecolor=bg, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="figures")
    a = ap.parse_args()
    hybrid_pipeline(Path(a.out_dir) / "fig_hybrid_pipeline.png")
    hybrid_pipeline(Path(a.out_dir) / "report" / "fig_r_pipeline.png", figsize=(8.6, 3.5), fs=0.72, bg="#FFFFFF", title=False)
    print(f"wrote {Path(a.out_dir) / 'fig_hybrid_pipeline.png'} and report/fig_r_pipeline.png")


if __name__ == "__main__":
    main()
