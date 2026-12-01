"""Hybrid: fully automatic EoMT proposes the lesions, MedSAM2 segments them. No ground truth enters the prompts.

  EoMT mask (3D) -> 26-connected components -> per component: key slice = slice of largest area, box = its tight in-plane extent
  -> MedSAM2 propagates that box through the volume (same code as the oracle baseline) -> largest component -> union.

The boxes come from the *saved* EoMT predictions (eval_<split>/masks written by eval_eomt.py), so this script needs only the MedSAM2 env.
Small EoMT fragments (false alarms) would become wrong boxes, so components below a minimum volume are dropped. That threshold is
chosen on the VALIDATION patients only, from the grid in config.HYBRID; the test run refuses to start without that selection.
Each component is segmented once and the union is formed per threshold, so the whole grid costs one pass.

  python eval_eomt.py --run-dir results/eomt/ext_nall --split val          # (eomt env) writes eval_val/masks with the validation-chosen weights
  python run_hybrid.py --eomt-run results/eomt/ext_nall --split val        # (medsam2 env) scores every threshold, writes selection.json
  python run_hybrid.py --eomt-run results/eomt/ext_nall --split test       # uses the selected threshold; also reports the whole grid
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import config as C
import metrics as M
import process_data as P
import run_medsam2 as R


def tag(t):
    return f"{t:g}ml"


# ----------------------------------------------------------------------------- proposals from an EoMT mask
def proposals_from_mask(pred, spacing_xyz):
    """26-connected components of a boolean (z, y, x) mask -> (label volume, list of proposal dicts).

    Each proposal has the oracle prompt's form: key slice = slice of largest area (first on ties), box = tight inclusive
    [x_min, y_min, x_max, y_max] there. Nothing about the ground truth is used.
    """
    lab, n = ndimage.label(np.asarray(pred) > 0, structure=R.CONN26)
    vox_ml = float(np.prod(spacing_xyz)) / 1000.0
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == k
        z, box, area = R.key_slice_and_box(comp)
        out.append({"proposal_id": k, "volume_ml": float(comp.sum()) * vox_ml, "key_slice": z + sl[0].start,
                    "box": [box[0] + sl[2].start, box[1] + sl[1].start, box[2] + sl[2].start, box[3] + sl[1].start],
                    "key_area_px": area})
    return lab, out


def select_threshold(vol, grid):
    """Threshold with the highest mean per-patient hybrid Dice (ties: smaller). `vol` has condition/patient_id/dice columns."""
    scores = {}
    for t in grid:
        g = vol[vol.condition == f"hybrid_min{tag(t)}"]
        scores[t] = float(g.groupby("patient_id").dice.mean().mean())
    return max(sorted(scores), key=lambda t: scores[t]), scores


# ----------------------------------------------------------------------------- one patient
def run_patient(case, pred, grid, predictor=None, device="cpu", propagate=R.propagate_lesion):
    """Segment every proposal once; return (volume rows, proposal rows, {threshold: union mask of the hybrid})."""
    meta, gt = case["meta"], case["mask_union"] > 0
    geom = meta["geometry"]
    Z, H, W = gt.shape
    if pred.shape != gt.shape:
        raise ValueError(f"EoMT mask {pred.shape} != cached CT grid {gt.shape}")
    lab, props = proposals_from_mask(pred, geom["spacing_xyz"])
    images = None
    if predictor is not None:
        import torch
        images = torch.from_numpy(P.to_medsam2_input(case["ct_u8"])).to(device)
    hybrid = {t: np.zeros_like(gt) for t in grid}
    eomt = {t: np.zeros_like(gt) for t in grid}
    plog = []
    t0 = time.perf_counter()
    for pr in props:
        comp = lab == pr["proposal_id"]
        seg = R.largest_cc(propagate(predictor, images, H, W, pr["key_slice"], pr["box"], device))
        for t in grid:
            if pr["volume_ml"] >= t:
                hybrid[t] |= seg
                eomt[t] |= comp
        plog.append({"patient_id": meta["patient_id"], "proposal_id": pr["proposal_id"], "volume_ml": pr["volume_ml"],
                     "key_slice": pr["key_slice"], "box_xyxy": pr["box"], "eomt_fraction_in_gt": float((comp & gt).sum() / comp.sum()),
                     "medsam2_volume_ml": float(seg.sum()) * float(np.prod(geom["spacing_xyz"])) / 1000.0,
                     "medsam2_fraction_in_gt": float((seg & gt).sum() / seg.sum()) if seg.any() else float("nan"),
                     "touches_gt": bool((comp & gt).any())})
    runtime = time.perf_counter() - t0
    gt_ml = M.volume_ml(gt, geom["spacing_xyz"])
    rows = []
    for t in grid:
        used = [p for p in props if p["volume_ml"] >= t]
        touching = sum(1 for p, q in zip(props, plog) if p["volume_ml"] >= t and q["touches_gt"])
        for model, masks in (("hybrid", hybrid), ("eomt_only", eomt)):
            m = masks[t]
            rows.append({"patient_id": meta["patient_id"], "phase": meta["phase"], "phase_name": meta["phase_name"], "model": model,
                         "condition": f"{'hybrid' if model == 'hybrid' else 'eomt'}_min{tag(t)}", "min_proposal_ml": t,
                         "n_proposals": len(used), "n_proposals_touching_gt": touching, "gt_volume_ml": gt_ml,
                         "pred_volume_ml": M.volume_ml(m, geom["spacing_xyz"]), "size_bin": M.size_bin(gt_ml, C.SIZE_BINS_ML),
                         "dice": M.dice(m, gt), "iou": M.iou(m, gt), "runtime_s": runtime, "n_slices": Z})
    return rows, plog, hybrid


# ----------------------------------------------------------------------------- reporting
def paired(a, b, seed, n):
    """Per-patient difference a - b: mean and bootstrap 95% CI (resamples patients)."""
    d = (a - b).dropna()
    lo, hi = M.bootstrap_ci(d.values, n, seed)
    return {"mean_diff": float(d.mean()), "ci95_lo": lo, "ci95_hi": hi, "n_patients": int(d.size)}


def report(out_dir, split, selected, medsam2_csv):
    import pandas as pd
    vol = pd.read_csv(Path(out_dir) / f"{split}_volume_metrics.csv")
    per_patient, summary = M.summarize(vol, ("dice", "iou"), ("condition",), C.BOOTSTRAP["seed"], C.BOOTSTRAP["n"])
    summary.to_csv(Path(out_dir) / f"{split}_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary[["condition", "n_patients", "dice_mean", "dice_ci95_lo", "dice_ci95_hi", "dice_median"]].round(3).to_string(index=False))
    if selected is None:
        return
    pp = per_patient.pivot(index="patient_id", columns="condition", values="dice")
    h, e0 = pp[f"hybrid_min{tag(selected)}"], pp[f"eomt_min{tag(0.0)}"]
    comps = {"hybrid (selected) minus EoMT alone (no filter)": paired(h, e0, C.BOOTSTRAP["seed"], C.BOOTSTRAP["n"]),
             "hybrid (selected) minus EoMT alone, same filter": paired(h, pp[f"eomt_min{tag(selected)}"], C.BOOTSTRAP["seed"], C.BOOTSTRAP["n"])}
    if Path(medsam2_csv).exists():
        ms = pd.read_csv(medsam2_csv)
        for c in ("exact", "mild", "strong"):
            o = ms[ms.condition == c].groupby("patient_id").dice.mean()
            comps[f"hybrid (selected) minus MedSAM2 oracle {c} box"] = paired(h, o, C.BOOTSTRAP["seed"], C.BOOTSTRAP["n"])
    out = pd.DataFrame([{"comparison": k, **v} for k, v in comps.items()])
    out.to_csv(Path(out_dir) / f"{split}_paired_differences.csv", index=False)
    print(f"\nselected minimum proposal volume: {selected:g} mL\n")
    print(out.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eomt-run", required=True, help="finished EoMT run directory (needs best_step.json and eval_<split>/masks)")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--device", default=C.DEVICE, choices=["cuda", "cpu", "auto"])
    ap.add_argument("--patients", type=int, nargs="+", help="debug: only these patients (written to a *_debug file, never selects)")
    ap.add_argument("--limit", type=int, help="debug: first N cases")
    ap.add_argument("--grid", type=float, nargs="+", default=list(C.HYBRID["min_proposal_ml_grid"]))
    ap.add_argument("--out-dir", help="default: results/hybrid/<eomt run name>")
    ap.add_argument("--medsam2-csv", default="reports/medsam2/test-unbounded/volume_metrics.csv")
    ap.add_argument("--manifest-dir", default=str(C.MANIFEST_DIR))
    ap.add_argument("--report-only", action="store_true", help="recompute summary tables from the CSV already written")
    a = ap.parse_args()

    import pandas as pd
    run = Path(a.eomt_run)
    out = Path(a.out_dir) if a.out_dir else C.OUTPUT_DIR / "hybrid" / run.name
    out.mkdir(parents=True, exist_ok=True)
    debug = bool(a.patients or a.limit)
    stem = f"{a.split}{'_debug' if debug else ''}"
    grid = sorted(set(a.grid))
    sel_file = out / "selection.json"
    selected = None
    if a.split == "test":
        if not sel_file.exists():
            sys.exit(f"{sel_file} missing: run `--split val` first; the minimum proposal volume is chosen on validation patients only")
        selected = float(json.loads(sel_file.read_text())["selected_min_proposal_ml"])
        if selected not in grid:
            sys.exit(f"selected threshold {selected:g} is not in --grid {grid}")
    vpath = out / f"{stem}_volume_metrics.csv"

    if not a.report_only:
        import eval_eomt as E
        man = Path(a.manifest_dir)
        inv, splits = pd.read_csv(man / "inventory.csv"), json.loads((man / "splits.json").read_text())
        todo = E.cases_for(a.split, inv, splits, a.patients, a.limit)
        mask_dir = run / f"eval_{a.split}" / "masks"
        missing = [f"p{int(r.patient_id)}_ph{int(r.phase)}" for _, r in todo.iterrows()
                   if not (mask_dir / f"p{int(r.patient_id)}_ph{int(r.phase)}.nii.gz").exists()]
        if missing:
            sys.exit(f"EoMT masks missing in {mask_dir} ({len(missing)} cases, e.g. {missing[0]}): "
                     f"run `python eval_eomt.py --run-dir {run} --split {a.split}` in the eomt env first")
        import SimpleITK as sitk
        device = R.resolve_device(a.device)
        predictor = R.load_predictor(device)
        best = json.loads((run / "best_step.json").read_text())
        (out / f"{stem}_config.json").write_text(json.dumps({
            "command": sys.argv, "eomt_run": str(run), "eomt_best_step": best["best_step"], "grid": grid, "hybrid": C.HYBRID,
            "medsam2": C.MEDSAM2, "seed": C.SEED, "selected_min_proposal_ml": selected, "git_commit": P._git_head(),
            "note": "Automatic pipeline: boxes come from EoMT predictions only. Ground truth is used for scoring."}, indent=1, default=str))
        done = set(pd.read_csv(vpath).patient_id) if vpath.exists() else set()
        for i, (_, row) in enumerate(todo.iterrows(), 1):
            p, ph = int(row.patient_id), int(row.phase)
            if p in done:
                print(f"[{i}/{len(todo)}] p{p}: already done, skipping")
                continue
            case = P.load_case(P.case_dir(row), keys=("ct_u8", "mask_union"))
            pred = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_dir / f"p{p}_ph{ph}.nii.gz"))) > 0
            rows, plog, masks = run_patient(case, pred, grid, predictor, device)
            R._append_csv(vpath, pd.DataFrame(rows))
            R._append_csv(out / f"{stem}_proposals.csv", pd.DataFrame(plog))
            if selected is not None and not debug:
                P.write_native_mask(masks[selected], case["meta"]["geometry"], out / "test_masks" / f"p{p}_ph{ph}.nii.gz")
            h = {r["min_proposal_ml"]: r["dice"] for r in rows if r["model"] == "hybrid"}
            e = {r["min_proposal_ml"]: r["dice"] for r in rows if r["model"] == "eomt_only"}
            print(f"[{i}/{len(todo)}] p{p} {row.phase_name}: {len(plog)} proposals ({sum(q['touches_gt'] for q in plog)} touch GT), "
                  f"{rows[0]['runtime_s']:.0f}s | Dice hybrid " + " ".join(f"{t:g}:{v:.3f}" for t, v in h.items())
                  + " | EoMT only " + " ".join(f"{t:g}:{v:.3f}" for t, v in e.items()))

    if a.split == "val" and not debug:
        vol = pd.read_csv(vpath)
        t, scores = select_threshold(vol, grid)
        sel_file.write_text(json.dumps({"selected_min_proposal_ml": t, "rule": C.HYBRID["selection"], "val_hybrid_dice_by_threshold": scores,
                                        "grid": grid, "eomt_run": str(run), "selected_on": "validation patients only"}, indent=1))
        print(f"\nselected on validation: minimum proposal volume {t:g} mL (mean val Dice {scores[t]:.4f}); written to {sel_file}")
        report(out, "val", None, a.medsam2_csv)
    elif a.split == "test" and not debug:
        report(out, "test", selected, a.medsam2_csv)


if __name__ == "__main__":
    main()
