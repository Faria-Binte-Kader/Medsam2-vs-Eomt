import numpy as np
import pytest

import analyze_errors as A

SP = (1.0, 1.0, 1.0)  # 1 voxel = 0.001 mL


def _vol():
    return np.zeros((20, 40, 40), dtype=bool)


def test_perfect_prediction():
    gt = _vol()
    gt[5:10, 10:20, 10:20] = True
    p, ls = A.analyze_case(gt.copy(), gt, SP)
    assert p["dice"] == 1 and p["dice_in_lesion_boxes"] == 1 and p["precision"] == 1 and p["recall"] == 1
    assert p["n_gt_lesions"] == 1 and p["n_detected"] == 1 and p["n_fp_components"] == 0 and ls[0]["detected"]


def test_false_positive_component_far_from_tumor_is_counted_and_removed_by_boxing():
    gt = _vol()
    gt[5:10, 10:20, 10:20] = True
    pred = gt.copy()
    pred[15:18, 30:35, 30:35] = True  # 3*5*5 = 75 voxels nowhere near the lesion
    p, _ = A.analyze_case(pred, gt, SP)
    assert p["n_fp_components"] == 1 and p["fp_component_ml"] == pytest.approx(75 * 0.001)
    assert p["dice"] < 1 and p["dice_in_lesion_boxes"] == 1  # boxing = localization removes the spurious region
    assert p["precision"] < 1 and p["recall"] == 1


def test_missed_lesion_and_partial_detection():
    gt = _vol()
    gt[2:6, 5:10, 5:10] = True      # lesion A: 100 voxels
    gt[12:18, 25:35, 25:35] = True  # lesion B: 600 voxels
    pred = _vol()
    pred[12:18, 25:35, 25:35] = True  # only B found
    p, ls = A.analyze_case(pred, gt, SP)
    assert p["n_gt_lesions"] == 2 and p["n_detected"] == 1
    assert sorted(l["detected"] for l in ls) == [False, True]
    assert p["recall"] == pytest.approx(600 / 700) and p["precision"] == 1


def test_boundary_error_inside_box_is_not_removed_by_boxing():
    gt = _vol()
    gt[5:10, 10:20, 10:20] = True
    pred = _vol()
    pred[5:10, 10:20, 10:15] = True  # half the lesion: pure delineation error
    p, _ = A.analyze_case(pred, gt, SP)
    assert p["dice_in_lesion_boxes"] == pytest.approx(p["dice"]) and p["precision"] == 1 and p["recall"] == pytest.approx(0.5)
