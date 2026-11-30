import unittest

import numpy as np
import pandas as pd

from uncali_eval.adapters.calib import EvalCalib, k_wham, parse_extrinsic
from uncali_eval.metrics.aggregate import aggregate
from uncali_eval.metrics.errors import baseline_scale, pa_joint_errors, person_errors


def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _calib(R, C):
    return EvalCalib(R=R, t=-R @ C, C=np.asarray(C, float))


class CalibTest(unittest.TestCase):
    def test_k_wham(self):
        K = k_wham(3840, 2160)
        self.assertAlmostEqual(K[0, 0], 4405.814, places=2)
        self.assertEqual((K[0, 2], K[1, 2]), (1920.0, 1080.0))

    def test_parse_extrinsic_units_and_checks(self):
        R = _rot("y", 30)
        C = np.array([1.0, 2.0, 3.0])
        cal, why = parse_extrinsic({"R": R.tolist(), "t": (-R @ C).tolist(), "C": C.tolist()}, "gt")
        self.assertEqual(why, "ok")
        np.testing.assert_allclose(cal.C, C * 1000, atol=1e-6)
        self.assertIsNone(parse_extrinsic({"R": R.tolist(), "C": C.tolist()}, "colmap")[0])
        self.assertIsNone(parse_extrinsic(None, "gt")[0])
        with self.assertRaises(ValueError):
            parse_extrinsic({"R": R.tolist(), "t": [0, 0, 0], "C": C.tolist()}, "gt")


class ErrorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.gt = rng.normal(0, 400, (14, 3)) + np.array([0, 0, 4000])   # mm, hệ thế giới

    def test_pa_zero_for_similarity(self):
        P = 0.37 * self.gt @ _rot("z", 40).T + np.array([5, -3, 2])
        np.testing.assert_allclose(pa_joint_errors(P, self.gt), 0, atol=1e-8)

    def test_mpjpe_exact_and_translation_invariant(self):
        cal_ref = _calib(_rot("y", 10), np.array([0.0, 0.0, -1000.0]))
        cal_oth = _calib(_rot("y", -20), np.array([2500.0, 0.0, -800.0]))
        gt_cam = self.gt @ cal_ref.R.T + cal_ref.t
        t_est = np.array([0.3, 0.1, -0.05])
        s = baseline_scale(cal_ref, cal_oth, t_est)
        pred = gt_cam / s                     # lõi cho kết quả theo đơn vị baseline = ‖t_est‖
        pe = person_errors(pred, self.gt, cal_ref, s)
        self.assertEqual(pe.status, "ok")
        np.testing.assert_allclose(pe.mpjpe, 0, atol=1e-6)
        np.testing.assert_allclose(pe.pa, 0, atol=1e-6)
        # dời GT và cả hai tâm camera cùng một vectơ → MPJPE không đổi
        d = np.array([300.0, -200.0, 50.0])
        cal_ref2 = _calib(cal_ref.R, cal_ref.C + d)
        cal_oth2 = _calib(cal_oth.R, cal_oth.C + d)
        pe2 = person_errors(pred, self.gt + d, cal_ref2, baseline_scale(cal_ref2, cal_oth2, t_est))
        np.testing.assert_allclose(pe2.mpjpe, 0, atol=1e-6)
        # xoay R_ref một góc nhỏ → MPJPE tăng, PA không đổi
        cal_bad = _calib(_rot("z", 3) @ cal_ref.R, cal_ref.C)
        pe3 = person_errors(pred, self.gt, cal_bad, s)
        self.assertGreater(np.nanmean(pe3.mpjpe), 5)
        np.testing.assert_allclose(pe3.pa, 0, atol=1e-6)

    def test_statuses(self):
        cal = _calib(np.eye(3), np.zeros(3))
        pred = self.gt.copy()
        self.assertEqual(person_errors(pred, self.gt, None, None).status, "no_extrinsic")
        self.assertTrue(np.isfinite(person_errors(pred, self.gt, None, None).pa).all())
        p2 = pred.copy()
        p2[2] = np.nan
        self.assertEqual(person_errors(p2, self.gt, cal, 1.0).status, "no_root")
        p3 = np.full_like(pred, np.nan)
        p3[[2, 3, 4]] = pred[[2, 3, 4]]
        pe = person_errors(p3, self.gt, cal, 1.0)
        self.assertEqual(pe.status, "joint_missing")
        self.assertTrue(np.isnan(pe.pa).all())


class AggregateTest(unittest.TestCase):
    def test_r7_and_unit_mean(self):
        rows = [
            # cặp A: 2 người; p1 có 2 frame (10, 30), p2 có 1 frame (50)
            ("x", "A", "B", 0, "p1", 10.0, 1.0, False),
            ("x", "A", "B", 1, "p1", 30.0, 3.0, True),
            ("x", "A", "B", 0, "p2", 50.0, 5.0, False),
            # cặp B: 1 người
            ("x", "B", "A", 0, "p1", 100.0, 10.0, False),
            ("x", "B", "A", 1, "p1", np.nan, 20.0, False),
        ]
        ppf = pd.DataFrame(rows, columns=["action", "cam_ref", "cam_other", "frame", "person_uid",
                                          "mpjpe_mm", "pa_mpjpe_mm", "identity_masked"])
        seq, pair, sm = aggregate(ppf, "unmasked")
        # E[A,p1]=20, E[A,p2]=50 → E[A]=35; E[B,p1]=100 → E[B]=100; R7 = 67.5; unit = (20+50+100)/3
        self.assertAlmostEqual(sm["mpjpe_mm"]["r7_mean"], 67.5)
        self.assertAlmostEqual(sm["mpjpe_mm"]["unit_mean"], 170 / 3)
        self.assertEqual(sm["mpjpe_mm"]["n_person_frames"], 4)
        self.assertAlmostEqual(sm["pa_mpjpe_mm"]["r7_mean"], (3.5 + 15) / 2)
        _, _, smm = aggregate(ppf, "masked")
        # bỏ frame bị mask: E[A,p1]=10 → E[A]=30 → R7 = 65
        self.assertAlmostEqual(smm["mpjpe_mm"]["r7_mean"], 65.0)


if __name__ == "__main__":
    unittest.main()
