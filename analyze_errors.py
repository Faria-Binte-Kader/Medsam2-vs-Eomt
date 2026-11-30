"""Where does fully automatic EoMT lose Dice relative to the oracle-box MedSAM2 baseline? (diagnostic, uses ground truth)

  python analyze_errors.py --run-dir results/eomt/ext_nall --out-dir figures/errors_ext_nall

Reads the test-split masks written by `eval_eomt.py --split test` (eval_test/masks) and the ground truth from the preprocessing cache.
Nothing here is a result to tune on: it explains a finished run. Per patient it reports
  precision / recall of the predicted voxels (over- vs under-segmentation),
  dice_in_lesion_boxes: the prediction kept only inside a padded 3D box around each true lesion (EoMT given the same
                        kind of localization information MedSAM2 gets from its box: isolates boundary quality from detection),
  false-positive components: predicted 3D components that touch no true tumor (count and volume),
and per true lesion (connected component of the union mask): volume, fraction of its voxels predicted, detected or not
(>= 10% of its voxels predicted), Dice inside its own padded box.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import config as C
import metrics as M

STRUCT = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity
PAD_ZYX = (2, 5, 5)                      # padding of the lesion boxes, voxels (about the "mild" prompt scale)
DETECT_FRACTION = 0.10


def _label(mask):
    from scipy import ndimage
    return ndimage.label(mask, structure=STRUCT)


def _padded_slices(comp, pad, shape):
    zs = np.nonzero(comp.any((1, 2)))[0]
    ys = np.nonzero(comp.any((0, 2)))[0]
    xs = np.nonzero(comp.any((0, 1)))[0]
    return tuple(slice(max(a[0] - p, 0), min(a[-1] + p + 1, n)) for a, p, n in zip((zs, ys, xs), pad, shape))


def analyze_case(pred, gt, spacing_xyz, pad=PAD_ZYX):
    """Pure function: boolean (z, y, x) prediction and ground truth -> (patient dict, list of lesion dicts)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    vox_ml = float(np.prod(spacing_xyz)) / 1000.0
    lab, n = _label(gt)
    boxed = np.zeros_like(gt)
    lesions = []
    for i in range(1, n + 1):
        comp = lab == i
        sl = _padded_slices(comp, pad, gt.shape)
        box = np.zeros_like(gt)
        box[sl] = True
        boxed |= box
        recall = float((pred & comp).sum() / comp.sum())
        lesions.append({"lesion_volume_ml": comp.sum() * vox_ml, "fraction_predicted": recall,
                        "detected": recall >= DETECT_FRACTION, "dice_in_own_box": M.dice(pred & box, comp)})
    plab, pn = _label(pred)
    fp_n, fp_ml = 0, 0.0
    for j in range(1, pn + 1):
        pc = plab == j
        if not (pc & gt).any():
            fp_n += 1
            fp_ml += pc.sum() * vox_ml
    tp = float((pred & gt).sum())
    patient = {"dice": M.dice(pred, gt), "dice_in_lesion_boxes": M.dice(pred & boxed, gt),
               "precision": tp / pred.sum() if pred.sum() else float("nan"), "recall": tp / gt.sum() if gt.sum() else float("nan"),
               "n_gt_lesions": n, "n_detected": int(sum(l["detected"] for l in lesions)),
               "n_fp_components": fp_n, "fp_component_ml": fp_ml, "pred_ml": pred.sum() * vox_ml, "gt_ml": gt.sum() * vox_ml}
    return patient, lesions


def main():
    import pandas as pd
    import SimpleITK as sitk
    import eval_eomt as E
    import process_data as P
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out-dir", default="figures/errors")
    ap.add_argument("--medsam2-csv", default="reports/medsam2/test-unbounded/volume_metrics.csv")
    ap.add_argument("--manifest-dir", default=str(C.MANIFEST_DIR))
    a = ap.parse_args()
    run, out = Path(a.run_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man = Path(a.manifest_dir)
    inv, splits = pd.read_csv(man / "inventory.csv"), json.loads((man / "splits.json").read_text())
    rows = E.cases_for(a.split, inv, splits)
    prec, les = [], []
    for _, r in rows.iterrows():
        case = P.load_case(P.case_dir(r), keys=("mask_union",))
        gt = case["mask_union"] > 0
        pred = sitk.GetArrayFromImage(sitk.ReadImage(str(run / f"eval_{a.split}" / "masks" / f"p{int(r.patient_id)}_ph{int(r.phase)}.nii.gz"))) > 0
        p, ls = analyze_case(pred, gt, case["meta"]["geometry"]["spacing_xyz"])
        p.update({"patient_id": int(r.patient_id), "phase_name": r.phase_name})
        prec.append(p)
        les += [dict(l, patient_id=int(r.patient_id)) for l in ls]
    pat, les = pd.DataFrame(prec), pd.DataFrame(les)
    if Path(a.medsam2_csv).exists():
        ms = pd.read_csv(a.medsam2_csv)
        ms = ms[ms.condition == "exact"].groupby("patient_id").dice.mean().rename("medsam2_exact_dice")
        pat = pat.merge(ms, left_on="patient_id", right_index=True, how="left")
    les["size_bin"] = les.lesion_volume_ml.map(lambda v: M.size_bin(v, C.SIZE_BINS_ML))
    pat.to_csv(out / "patient_errors.csv", index=False)
    les.to_csv(out / "lesion_errors.csv", index=False)
    pd.set_option("display.width", 200)
    cols = [c for c in ["patient_id", "phase_name", "gt_ml", "pred_ml", "dice", "dice_in_lesion_boxes", "medsam2_exact_dice", "precision", "recall",
                        "n_gt_lesions", "n_detected", "n_fp_components", "fp_component_ml"] if c in pat]
    print(pat[cols].round(2).to_string(index=False))
    m = pat[["dice", "dice_in_lesion_boxes", "precision", "recall"] + (["medsam2_exact_dice"] if "medsam2_exact_dice" in pat else [])].mean()
    print("\nmean over patients:", m.round(3).to_dict())
    print(f"lesions: {len(les)} true lesions, detected {int(les.detected.sum())} ({les.detected.mean():.0%}); "
          f"false-positive components: {int(pat.n_fp_components.sum())} totalling {pat.fp_component_ml.sum():.0f} mL")
    print("\ndetection by lesion size:")
    print(les.groupby("size_bin").agg(n=("detected", "size"), detected=("detected", "mean"), mean_fraction=("fraction_predicted", "mean"),
                                       dice_in_own_box=("dice_in_own_box", "mean")).round(3).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
