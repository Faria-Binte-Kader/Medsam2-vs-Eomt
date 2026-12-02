import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

import make_case_figures as K


def test_choose_cases_rules_and_merging():
    e = pd.Series({1: 0.9, 2: 0.0, 3: 0.5, 4: 0.8})
    h = pd.Series({1: 0.85, 2: 0.0, 3: 0.95, 4: 0.3})
    c = K.choose_cases(e, h)
    assert c[1] == ["EoMT best"] and c[2] == ["EoMT worst", "hybrid worst"]
    assert c[3] == ["hybrid best", "hybrid gains most over EoMT"] and c[4] == ["hybrid loses most vs EoMT"]
    assert list(c) == [1, 2, 3, 4]


def test_medsam2_rules_added_when_given():
    e, h = pd.Series({1: 0.9, 2: 0.1, 3: 0.5}), pd.Series({1: 0.8, 2: 0.2, 3: 0.6})
    m = pd.Series({1: 0.7, 2: 0.95, 3: 0.4})
    c = K.choose_cases(e, h, m)
    assert c[2][0] == "MedSAM2 best" and "MedSAM2 worst" in c[3]


def test_false_alarm_slice_and_threshold():
    gt = np.zeros((6, 40, 40), bool)
    gt[2, 5:15, 5:15] = True
    p = np.zeros_like(gt)
    p[4, 20:40, 20:40] = True            # 400 px outside the GT on slice 4
    p[2, 5:15, 5:15] = True              # correct, not counted
    assert K.false_alarm_slice(gt, [p]) == 4
    small = np.zeros_like(gt)
    small[4, 20:23, 20:23] = True
    assert K.false_alarm_slice(gt, [small]) is None
    assert K.key_slice_gt(gt) == 2


def test_case_figure_writes_file(tmp_path):
    gt = np.zeros((6, 64, 64), bool)
    gt[2, 20:30, 20:30] = True
    fa = np.zeros_like(gt)
    fa[4, 40:62, 40:62] = True
    ct = np.full(gt.shape, 100, np.uint8)
    out = tmp_path / "c.png"
    K.case_figure(out, ct, gt, [gt, gt | fa, fa], [1.0, 0.7, 0.0], "test", [20, 20, 29, 29])
    assert out.stat().st_size > 0


def test_overview_writes_file(tmp_path):
    gt = np.zeros((6, 64, 64), bool)
    gt[2, 20:30, 20:30] = True
    ct = np.full(gt.shape, 100, np.uint8)
    item = ("p1\nreason", ct, gt, [gt, gt, gt], [1.0, 1.0, 1.0])
    K.overview_figure(tmp_path / "o.png", [item, item])
    assert (tmp_path / "o.png").stat().st_size > 0
