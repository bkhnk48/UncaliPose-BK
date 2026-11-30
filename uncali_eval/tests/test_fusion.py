"""Kiểm thử đầu-cuối với lõi UncaliPose thật trên dữ liệu tổng hợp không nhiễu.

Hai camera pinhole có K đúng bằng K của WHAM; điểm 2D là phép chiếu chính xác của GT; extrinsic
tổng hợp chỉ dùng ở bước đánh giá (P9). Kỳ vọng MPJPE < 1 mm và PA-MPJPE < 1 mm.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import uncali_eval.pipeline.fusion as fusion
from uncali_eval.adapters.calib import EvalCalib, k_wham
from uncali_eval.adapters.gt import load_gt_dir, parse_frame_stem
from uncali_eval.config import COCO17_TO_SHELF12
from uncali_eval.metrics.errors import baseline_scale, person_errors
from uncali_eval.pipeline.fusion import fuse_pair_frame, solver_cam_params
from uncali_eval.pipeline.pair import CamData, RunContext, run_pair

W, H = 3840, 2160
K = k_wham(W, H)


def _rot_y(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _scene(seed=0, n_persons=2):
    rng = np.random.default_rng(seed)
    people = []
    for k in range(n_persons):
        centre = np.array([800.0 * k - 400, 0.0, 0.0])
        people.append(rng.normal(0, [250, 450, 250], (14, 3)) + centre)    # mm, thế giới
    cal_a = EvalCalib(R=np.eye(3), t=np.array([0.0, 0.0, 5000.0]), C=np.array([0.0, 0.0, -5000.0]))
    Rb = _rot_y(-35)
    Cb = np.array([3000.0, 200.0, -4200.0])
    cal_b = EvalCalib(R=Rb, t=-Rb @ Cb, C=Cb)
    return people, cal_a, cal_b


def _project(P_world, cal):
    X = P_world @ cal.R.T + cal.t
    x = X @ K.T
    return x[:, :2] / x[:, 2:]


class FusionSyntheticTest(unittest.TestCase):
    def _fuse(self, people, cal_ref, cal_oth):
        pts_ref = np.concatenate([_project(p, cal_ref) for p in people])
        pts_oth = np.concatenate([_project(p, cal_oth) for p in people])
        res = fuse_pair_frame(pts_ref, pts_oth, len(people), solver_cam_params(K, (W, H)),
                              solver_cam_params(K, (W, H)))
        self.assertEqual(res.status, "ok", res.message)
        return res

    def test_noise_free_errors_below_1mm_both_orders(self):
        people, cal_a, cal_b = _scene()
        for cal_ref, cal_oth in ((cal_a, cal_b), (cal_b, cal_a)):   # (A,B) và (B,A): ref luôn là key 0
            res = self._fuse(people, cal_ref, cal_oth)
            s = baseline_scale(cal_ref, cal_oth, res.M2[:, 3])
            for k, gt in enumerate(people):
                pe = person_errors(res.pts[k * 14:(k + 1) * 14], gt, cal_ref, s)
                self.assertEqual(pe.status, "ok")
                self.assertLess(np.nanmax(pe.mpjpe), 1.0)
                self.assertLess(np.nanmax(pe.pa), 1.0)

    def test_p9_core_only_sees_wham_k_and_raw_points(self):
        people, cal_a, cal_b = _scene(seed=3)
        pts_ref = np.concatenate([_project(p, cal_a) for p in people])
        pts_oth = np.concatenate([_project(p, cal_b) for p in people])
        seen = {}
        real = fusion._core_solve

        def spy(pc, cp, n, **kw):
            seen["pc"], seen["cp"], seen["kw"] = pc, cp, kw
            return real(pc, cp, n, **kw)

        with mock.patch.object(fusion, "_core_solve", spy):
            res = fuse_pair_frame(pts_ref, pts_oth, 2, solver_cam_params(K, (W, H)),
                                  solver_cam_params(K, (W, H)))
        self.assertEqual(seen["kw"]["wrld_cam_id"], 0)
        self.assertEqual(sorted(seen["cp"]), [0, 1])
        for key in (0, 1):
            np.testing.assert_array_equal(seen["cp"][key]["K"], K)
            np.testing.assert_array_equal(seen["cp"][key]["distCoef"], np.zeros(5))
            np.testing.assert_array_equal(seen["cp"][key]["R"], np.eye(3))
        np.testing.assert_array_equal(seen["pc"][0]["keypoints"], pts_ref)
        np.testing.assert_array_equal(seen["pc"][1]["keypoints"], pts_oth)
        # fusion không nhận extrinsic: kết quả chỉ phụ thuộc điểm 2D
        res2 = fuse_pair_frame(pts_ref, pts_oth, 2, solver_cam_params(K, (W, H)), solver_cam_params(K, (W, H)))
        np.testing.assert_array_equal(res.pts, res2.pts)

    def test_insufficient_points(self):
        pts = np.full((14, 2), np.nan)
        pts[:5] = 100.0
        res = fuse_pair_frame(pts, pts, 1, solver_cam_params(K, (W, H)), solver_cam_params(K, (W, H)))
        self.assertEqual(res.status, "insufficient_points")


class RunPairTest(unittest.TestCase):
    def test_run_pair_coverage_and_mask(self):
        frames = range(6)
        scenes = {f: _scene(seed=10 + f) for f in frames}
        _, cal_a, cal_b = scenes[0]
        cams = {}
        for name, cal in (("camA", cal_a), ("camB", cal_b)):
            merged, kp2d = {}, {}
            for k, uid in enumerate(("aria01", "aria02")):
                tid = k + 1
                fr = [f for f in frames if not (uid == "aria02" and name == "camB" and f == 5)]
                arr = np.stack([_project(scenes[f][0][k], cal) for f in fr])
                kp2d[tid] = ({f: i for i, f in enumerate(fr)}, arr)
                merged[uid] = {f: tid for f in fr}
            mask = {"aria01": {2} if name == "camA" else set(), "aria02": set()}
            cams[name] = CamData(cam=name, K=K, resolution=(W, H), calib=cal, merged=merged,
                                 kp2d=kp2d, mask=mask)
        gt = {f: {"aria01": scenes[f][0][0], "aria02": scenes[f][0][1]} for f in frames if f != 4}
        gt[4] = {"aria01": scenes[4][0][0]}
        ctx = RunContext(action="syn", cams=cams, gt=gt,
                         gt_frames={u: {f for f in gt if u in gt[f]} for u in ("aria01", "aria02")},
                         params={"min_persons": 1, "min_covis_pts": 8, "M2_angle_thold": 15,
                                 "ba_max_iter": 100, "seed": 0})
        res = run_pair(ctx, "camA", "camB")
        cov = {r[3]: r for r in res.coverage}
        # aria01: GT 6, paired 6, mask 1 (frame 2 ở camA)
        self.assertEqual(cov["aria01"][4:], (6, 6, 6, 6, True, 1, 0, 6, 5))
        # aria02: GT 5 (thiếu 4), camB thiếu 5 → paired = {0,1,2,3}
        self.assertEqual(cov["aria02"][4:], (5, 5, 4, 4, True, 0, 0, 4, 4))
        self.assertEqual(len(res.per_person_frame), 6 + 4)
        self.assertLess(max(r[7] for r in res.per_person_frame), 1.0)
        masked = [r for r in res.per_person_frame if r[10]]
        self.assertEqual([(r[3], r[4]) for r in masked], [(2, "aria01")])
        # frame 4: aria02 có track ở cả hai cam nhưng không có GT → vẫn vào lõi, ghi no_gt
        self.assertIn(("syn", "camA", "camB", 4, "aria02", "no_gt", ""), res.errors)


class GTLoaderTest(unittest.TestCase):
    def test_load_gt_dir(self):
        self.assertEqual(parse_frame_stem("00001", -1), 0)
        self.assertEqual(parse_frame_stem("123", -1), 122)
        self.assertIsNone(parse_frame_stem("00059(1)", -1))
        d = Path(tempfile.mkdtemp())
        joints = np.zeros((17, 4))
        joints[:, :3] = np.arange(51).reshape(17, 3) / 10.0
        joints[:, 3] = 1
        np.save(d / "00001.npy", {"ARIA01": joints}, allow_pickle=True)
        np.save(d / "00059(1).npy", {"aria01": joints}, allow_pickle=True)
        gt = load_gt_dir(d)
        self.assertEqual(list(gt), [0])
        g = gt[0]["aria01"]
        np.testing.assert_allclose(g[:12], joints[COCO17_TO_SHELF12, :3] * 1000)
        np.testing.assert_allclose(g[12], (joints[5, :3] + joints[6, :3]) / 2 * 1000)
        self.assertTrue(np.isnan(g[13]).all())


if __name__ == "__main__":
    unittest.main()
