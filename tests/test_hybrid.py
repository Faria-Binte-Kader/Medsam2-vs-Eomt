"""Hybrid logic. The stub `propagate` below only tests orchestration (it 'segments' a box by filling it); its outputs are never results."""
import numpy as np
import pytest

pd = pytest.importorskip("pandas")

import config as C
import run_hybrid as H
import run_medsam2 as R

SHAPE = (30, 48, 64)
GEOM = {"size_xyz": [64, 48, 30], "spacing_xyz": [1.0, 1.0, 1.0]}  # 1 mm^3 voxels: 1000 voxels = 1 mL


def blob(z0, z1, y0, y1, x0, x1):
    m = np.zeros(SHAPE, bool)
    m[z0:z1, y0:y1, x0:x1] = True
    return m


def stub_propagate(predictor, images, Hh, Ww, key, box, device, z_range=None):
    """Fill the box on slices key-2..key+2."""
    seg = np.zeros((SHAPE[0], Hh, Ww), bool)
    seg[max(key - 2, 0):key + 3, box[1]:box[3] + 1, box[0]:box[2] + 1] = True
    return seg


def case_for(gt):
    return {"mask_union": gt.astype(np.uint8), "ct_u8": np.zeros(SHAPE, np.uint8),
            "meta": {"patient_id": 7, "phase": 1, "phase_name": "arterial", "geometry": GEOM}}


def test_proposals_match_oracle_prompt_rule_and_offsets():
    m = blob(5, 9, 10, 20, 30, 40)
    m[7, 10:25, 30:45] = True                 # largest slice of lesion A
    m |= blob(20, 22, 30, 33, 3, 6)           # lesion B, far away
    lab, props = H.proposals_from_mask(m, GEOM["spacing_xyz"])
    assert len(props) == 2
    a = next(p for p in props if p["key_slice"] == 7)
    assert a["box"] == [30, 10, 44, 24]
    assert a["box"] == R.key_slice_and_box(lab == a["proposal_id"])[1]     # same as running the oracle rule on the full component
    b = next(p for p in props if p["key_slice"] == 20)
    assert b["box"] == [3, 30, 5, 32] and abs(b["volume_ml"] - 18 / 1000) < 1e-9


def test_empty_prediction_gives_no_proposals_and_zero_dice():
    gt = blob(5, 9, 10, 20, 30, 40)
    rows, plog, masks = H.run_patient(case_for(gt), np.zeros(SHAPE, bool), [0.0, 1.0], propagate=stub_propagate)
    assert plog == []
    assert all(r["dice"] == 0.0 and r["n_proposals"] == 0 for r in rows)


def test_threshold_drops_small_fragments_in_hybrid_and_eomt_only():
    gt = blob(5, 25, 10, 30, 10, 40)                       # 12 000 voxels = 12 mL
    pred = gt.copy()
    pred |= blob(0, 2, 40, 43, 50, 53)                     # 18-voxel false-alarm fragment (0.018 mL), touches no GT
    rows, plog, masks = H.run_patient(case_for(gt), pred, [0.0, 1.0], propagate=stub_propagate)
    assert len(plog) == 2 and sum(q["touches_gt"] for q in plog) == 1
    get = lambda cond: next(r for r in rows if r["condition"] == cond)
    assert get("hybrid_min0ml")["n_proposals"] == 2 and get("hybrid_min1ml")["n_proposals"] == 1
    assert get("hybrid_min1ml")["n_proposals_touching_gt"] == 1
    assert get("eomt_min0ml")["dice"] < get("eomt_min1ml")["dice"] == 1.0  # the fragment costs EoMT-alone Dice until it is dropped
    assert masks[0.0][1, 41, 51] and not masks[1.0][1, 41, 51]


def test_select_threshold_uses_hybrid_rows_and_prefers_smaller_on_ties():
    vol = pd.DataFrame([{"condition": f"hybrid_min{H.tag(t)}", "patient_id": p, "dice": d}
                        for t, ds in {0.0: (0.5, 0.6), 1.0: (0.7, 0.7), 2.0: (0.6, 0.8), 5.0: (0.7, 0.7)}.items() for p, d in zip((1, 2), ds)]
                       + [{"condition": "eomt_min0ml", "patient_id": p, "dice": 0.99} for p in (1, 2)])
    t, scores = H.select_threshold(vol, [0.0, 1.0, 2.0, 5.0])
    assert t == 1.0 and scores[2.0] == pytest.approx(0.7) and scores[0.0] == pytest.approx(0.55)


def test_paired_difference():
    a, b = pd.Series([0.7, 0.8, 0.9]), pd.Series([0.6, 0.8, 0.7])
    r = H.paired(a, b, 42, 200)
    assert r["mean_diff"] == pytest.approx(0.1) and r["n_patients"] == 3 and r["ci95_lo"] <= 0.1 <= r["ci95_hi"]


def test_shape_mismatch_is_refused():
    with pytest.raises(ValueError):
        H.run_patient(case_for(blob(1, 3, 1, 3, 1, 3)), np.zeros((30, 48, 60), bool), [0.0], propagate=stub_propagate)


def test_declared_grid_starts_at_no_filter():
    assert C.HYBRID["min_proposal_ml_grid"][0] == 0.0
