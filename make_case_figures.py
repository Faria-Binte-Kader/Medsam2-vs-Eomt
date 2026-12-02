"""Report figures: the same test cases shown for MedSAM2 (oracle exact box), fully automatic EoMT and the hybrid (diagnostic, no tuning).

  python make_case_figures.py --out-dir figures/cases            # needs the CT cache (server) and the three finished test runs

Cases are chosen by a fixed rule on the 14 test patients, not by eye (several rules can pick the same patient):
  MedSAM2 (exact box) best / worst, EoMT best / worst, hybrid best / worst, hybrid gains most / loses most relative to EoMT alone (paired per patient).
Plus overview.png: the largest-tumor slice of every chosen case, one row each, on one page.
Per case one figure, up to two rows:
  row 1  the axial slice with the largest ground-truth area
  row 2  'false-alarm slice': most predicted tumor outside the ground truth (EoMT + hybrid), only if >= MIN_FP_PIXELS pixels
Columns: CT | ground truth | MedSAM2 exact box | EoMT | hybrid. Cyan = ground truth, magenta = the model, yellow = the exact box.
Images are in array order (rows = y, columns = x), not radiological orientation. Test patients are used for illustration only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import config as C
import metrics as M
import process_data as P
import make_figures as F

MIN_FP_PIXELS = 200


def choose_cases(eomt, hybrid, medsam2=None):
    """Series patient_id -> 3D Dice. Returns {patient_id: [reasons]} in order of first appearance."""
    diff = (hybrid - eomt).dropna()
    rules = []
    if medsam2 is not None:
        rules += [("MedSAM2 best", medsam2.sort_values(ascending=False, kind="stable").index[0]),
                  ("MedSAM2 worst", medsam2.sort_values(kind="stable").index[0])]
    rules += [("EoMT best", eomt.sort_values(ascending=False, kind="stable").index[0]),
             ("EoMT worst", eomt.sort_values(kind="stable").index[0]),
             ("hybrid best", hybrid.sort_values(ascending=False, kind="stable").index[0]),
             ("hybrid worst", hybrid.sort_values(kind="stable").index[0]),
             ("hybrid gains most over EoMT", diff.sort_values(ascending=False, kind="stable").index[0]),
             ("hybrid loses most vs EoMT", diff.sort_values(kind="stable").index[0])]
    out = {}
    for reason, pid in rules:
        out.setdefault(int(pid), []).append(reason)
    return out


def key_slice_gt(gt):
    return int(np.argmax(gt.sum((1, 2))))


def false_alarm_slice(gt, preds):
    """Slice with the largest predicted area outside the ground truth, summed over the given predictions. None below MIN_FP_PIXELS."""
    area = sum((p & ~gt).sum((1, 2)) for p in preds)
    z = int(np.argmax(area))
    return z if area[z] >= MIN_FP_PIXELS else None


def _row(axes, ct, gt, preds, dice3d, z, win, label, box=None):
    names = ["MedSAM2 (exact box)", "EoMT", "Hybrid"]
    F.draw(axes[0], ct[z], win, title="CT")
    F.draw(axes[1], ct[z], win, gt=gt[z], gt_fill=True, title="Ground truth")
    for ax, nm, p, d in zip(axes[2:], names, preds, dice3d):
        sd = M.dice(p[z], gt[z])
        F.draw(ax, ct[z], win, gt=gt[z], pred=p[z], box=box if nm.startswith("MedSAM2") else None,
               title=f"{nm}\n3D Dice {d:.2f} | slice Dice {'n/a' if np.isnan(sd) else f'{sd:.2f}'}")
    axes[0].text(0.02, 0.98, label, transform=axes[0].transAxes, color="white", fontsize=7, va="top",
                 bbox=dict(facecolor="black", alpha=0.55, pad=2, lw=0))


def case_figure(path, ct, gt, preds, dice3d, header, box_exact=None):
    """One figure; preds = [medsam2, eomt, hybrid] boolean (z, y, x); dice3d the matching 3D Dice values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [("largest tumor slice", key_slice_gt(gt))]
    zfp = false_alarm_slice(gt, preds[1:])
    if zfp is not None:
        rows.append(("false-alarm slice", zfp))
    fig, axes = plt.subplots(len(rows), 5, figsize=(14, 3.2 * len(rows)), squeeze=False)
    for r, (what, z) in enumerate(rows):
        if r == 0:
            win = F.crop_window([gt[z]] + [p[z] for p in preds], gt[z].shape)
        else:
            win = F.crop_window([p[z] & ~gt[z] for p in preds[1:]] + [gt[z]], gt[z].shape, margin=60)
        _row(axes[r], ct, gt, preds, dice3d, z, win, f"{what}\nz={z}", box_exact if r == 0 else None)
    fig.suptitle(header + "   Cyan = ground truth, magenta = model, yellow = exact box", fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def overview_figure(path, items):
    """items: list of (header, ct, gt, preds, dice3d). One row per case, largest-tumor slice, same columns as the case figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(items), 5, figsize=(13, 3.0 * len(items)), squeeze=False, gridspec_kw={"wspace": 0.04, "hspace": 0.3})
    for i, (head, ct, gt, preds, d3) in enumerate(items):
        z = key_slice_gt(gt)
        win = F.crop_window([gt[z]] + [p[z] for p in preds], gt[z].shape)
        _row(axes[i], ct, gt, preds, d3, z, win, head)
    fig.suptitle("Largest-tumor slice of each chosen test case. Cyan = ground truth, magenta = model", fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    import pandas as pd
    import SimpleITK as sitk
    import eval_eomt as E
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eomt-run", default=str(C.OUTPUT_DIR / "eomt" / "ext_nall"))
    ap.add_argument("--hybrid-dir", default=str(C.OUTPUT_DIR / "hybrid" / "ext_nall"))
    ap.add_argument("--medsam2-run", default=str(C.OUTPUT_DIR / "medsam2" / "test_unbounded"))
    ap.add_argument("--out-dir", default="figures/cases")
    ap.add_argument("--manifest-dir", default=str(C.MANIFEST_DIR))
    a = ap.parse_args()
    eomt_run, hy, ms_run, out = Path(a.eomt_run), Path(a.hybrid_dir), Path(a.medsam2_run), Path(a.out_dir)
    thr = float(json.loads((hy / "selection.json").read_text())["selected_min_proposal_ml"])
    ev = pd.read_csv(eomt_run / "eval_test" / "volume_metrics.csv").groupby("patient_id").dice.mean()
    hv = pd.read_csv(hy / "test_volume_metrics.csv")
    hv = hv[hv.condition == f"hybrid_min{thr:g}ml"].groupby("patient_id").dice.mean()
    mv = pd.read_csv(ms_run / "volume_metrics.csv")
    mv = mv[mv.condition == "exact"].groupby("patient_id").dice.mean()
    cases = choose_cases(ev, hv, mv)
    man = Path(a.manifest_dir)
    inv, splits = pd.read_csv(man / "inventory.csv"), json.loads((man / "splits.json").read_text())
    rows = E.cases_for("test", inv, splits).set_index("patient_id")
    prompts = [json.loads(l) for l in (ms_run / "prompts.jsonl").read_text().splitlines()]
    read = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(str(p))) > 0
    table, items = [], []
    for pid, reasons in cases.items():
        r = rows.loc[pid]
        row = {"patient_id": pid, "phase": int(r.phase), "eval_set": r.eval_set, "phase_name": r.phase_name}
        case = P.load_case(P.case_dir(row))
        ct, gt = case["ct_u8"], case["mask_union"] > 0
        preds = [F.load_pred(ms_run, row, "exact"), read(eomt_run / "eval_test" / "masks" / f"p{pid}_ph{int(r.phase)}.nii.gz"),
                 read(hy / "test_masks" / f"p{pid}_ph{int(r.phase)}.nii.gz")]
        d3 = [float(mv[pid]), float(ev[pid]), float(hv[pid])]
        kp = F.key_prompt(prompts, pid, "exact")
        name = f"p{pid}_{r.phase_name}.png"
        case_figure(out / name, ct, gt, preds, d3, f"Patient {pid} ({r.phase_name}), {'; '.join(reasons)}.", kp["final_box_xyxy"] if kp["key_slice"] == key_slice_gt(gt) else None)
        items.append((f"p{pid} {r.phase_name}\n" + "\n".join(reasons), ct, gt, preds, d3))
        table.append({"patient_id": pid, "phase_name": r.phase_name, "reasons": "; ".join(reasons), "medsam2_exact_dice": d3[0],
                      "eomt_dice": d3[1], "hybrid_dice": d3[2], "gt_ml": M.volume_ml(gt, case["meta"]["geometry"]["spacing_xyz"]), "figure": name})
        print(f"p{pid} ({'; '.join(reasons)}): MedSAM2 {d3[0]:.2f}  EoMT {d3[1]:.2f}  hybrid {d3[2]:.2f}  -> {out / name}")
    overview_figure(out / "overview.png", items)
    pd.DataFrame(table).to_csv(out / "cases.csv", index=False)
    print(f"wrote {len(table)} figures and cases.csv to {out}")


if __name__ == "__main__":
    main()
