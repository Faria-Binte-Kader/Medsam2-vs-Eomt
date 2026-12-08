import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

import analyze_hybrid as A


def vol(rows):
    return pd.DataFrame([dict(zip(("condition", "patient_id", "dice", "iou", "gt_volume_ml", "pred_volume_ml"), r)) for r in rows])


def test_threshold_table_counts_and_means():
    v = vol([("hybrid_min0ml", 1, 0.2, 0.1, 10, 100), ("hybrid_min0ml", 2, 0.4, 0.3, 20, 0), ("eomt_min0ml", 1, 0.6, 0.5, 10, 11), ("eomt_min0ml", 2, 0.8, 0.7, 20, 18)])
    p = pd.DataFrame({"volume_ml": [0.5, 12.0], "touches_gt": [False, True]})
    t = A.threshold_table(v, p, [0.0], "test").iloc[0]
    assert t.hybrid_dice == pytest.approx(0.3) and t.eomt_dice == pytest.approx(0.7)
    assert t.proposals_used == 2 and t.false_proposals_used == 1 and t.empty_patients_hybrid == 1


def test_volume_agreement_relative_error_and_spearman():
    hv = vol([("eomt_min0ml", i, 0, 0, g, p) for i, (g, p) in enumerate([(10, 11), (20, 18), (30, 33)])]
             + [("hybrid_min10ml", i, 0, 0, g, p) for i, (g, p) in enumerate([(10, 5), (20, 20), (30, 30)])])
    mv = vol([("exact", i, 0, 0, g, g) for i, g in enumerate([10, 20, 30])])
    r = A.volume_agreement(hv, mv, 10.0).set_index("model")
    assert r.loc["MedSAM2 (exact box)", "median_abs_rel_volume_error"] == 0
    assert r.loc["EoMT alone", "median_abs_rel_volume_error"] == pytest.approx(0.1)
    assert r.loc["hybrid (min 10 mL)", "median_signed_rel_volume_error"] == 0
    assert r.loc["EoMT alone", "spearman_pred_vs_true_volume"] == pytest.approx(1.0)
