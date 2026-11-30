import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uncali_eval.adapters.assoc import (find_mapping_file, identity_excluded, load_identity_mask_file,
                                        merge_person_tracks, parse_mapping)
from uncali_eval.pipeline.frames import eval_frame_sets


def _track(a, b):
    return {"frame_id": np.arange(a, b + 1), "keypoints": np.zeros((b - a + 1, 17, 3))}


class MappingTest(unittest.TestCase):
    def _write(self, text):
        d = Path(tempfile.mkdtemp())
        p = d / "wham_act_cam01_person_mapping.txt"
        p.write_text(text)
        return p

    def test_parse_plain_x_comment_segments(self):
        p = self._write("# chú thích\n1 = aria01\n4 = ARIA02\n9 = x\n35 = aria02 @ 178-300\n"
                        "8 = aria01 @ 16-28, 40-45  # cuối dòng\n")
        assoc, info = parse_mapping(p)
        self.assertEqual(assoc[1], [("aria01", None, None)])
        self.assertEqual(assoc[4], [("aria02", None, None)])
        self.assertNotIn(9, assoc)
        self.assertEqual(info.x_tracks, [9])
        self.assertEqual(assoc[35], [("aria02", 178, 300)])
        self.assertEqual(assoc[8], [("aria01", 16, 28), ("aria01", 40, 45)])
        self.assertTrue(info.uses_segments)

    def test_later_line_overrides_like_opt(self):
        assoc, info = parse_mapping(self._write("1 = aria01\n1 = aria02\n"))
        self.assertEqual(assoc[1], [("aria02", None, None)])
        self.assertFalse(info.uses_segments)

    def test_find_mapping_file(self):
        p = self._write("1 = aria01\n")
        self.assertEqual(find_mapping_file(p.parent, "act", "cam01"), p)
        (p.parent / "other_person_mapping.txt").write_text("")
        self.assertEqual(find_mapping_file(p.parent, "act", "cam01"), p)   # tên chuẩn được ưu tiên


class MergeTest(unittest.TestCase):
    """Ví dụ ở OPT docs/danh_gia_frame_va_bodyid.md mục 4."""

    def setUp(self):
        self.cam1 = {1: _track(0, 99), 5: _track(150, 299), 7: _track(90, 119), 2: _track(50, 249),
                     9: _track(0, 10)}
        self.cam2 = {3: _track(30, 199), 4: _track(0, 299)}
        self.map1 = {1: [("aria01", None, None)], 5: [("aria01", None, None)],
                     7: [("aria01", None, None)], 2: [("aria02", None, None)]}
        self.map2 = {3: [("aria01", None, None)], 4: [("aria02", None, None)]}

    def test_longest_track_wins(self):
        m1, st1 = merge_person_tracks(self.cam1, self.map1)
        a1 = m1["aria01"]
        self.assertEqual(len(a1), 270)
        self.assertTrue(all(a1[f] == 1 for f in range(90, 100)))     # id1 (100 frame) thắng id7 (30)
        self.assertTrue(all(a1[f] == 7 for f in range(100, 120)))
        self.assertTrue(all(f not in a1 for f in range(120, 150)))    # không nội suy
        self.assertEqual(st1.unassigned_tracks, [9])
        self.assertEqual(st1.overlap_frames["aria01"], 10)

        m2, _ = merge_person_tracks(self.cam2, self.map2)
        gt = set(range(0, 300))
        fs = eval_frame_sets(set(a1), set(m2["aria01"]), gt, None, None)
        self.assertEqual(len(fs.paired), 140)
        fs2 = eval_frame_sets(set(m1["aria02"]), set(m2["aria02"]), gt, None, None)
        self.assertEqual(len(fs2.paired), 200)

    def test_tie_keeps_mapping_order(self):
        tracks = {3: _track(0, 9), 1: _track(5, 14)}
        assoc = {3: [("a", None, None)], 1: [("a", None, None)]}
        m, _ = merge_person_tracks(tracks, assoc)
        self.assertEqual(m["a"][7], 3)

    def test_segments_limit_frames(self):
        tracks = {8: _track(0, 50)}
        m, _ = merge_person_tracks(tracks, {8: [("aria01", 16, 28), ("aria02", 29, 50)]})
        self.assertEqual(sorted(m["aria01"]), list(range(16, 29)))
        self.assertEqual(sorted(m["aria02"]), list(range(29, 51)))


class MaskTest(unittest.TestCase):
    def test_identity_mask(self):
        d = Path(tempfile.mkdtemp())
        p = d / "m.json"
        p.write_text(json.dumps({"margins": {"wham_act_cam01": {"aria01": {"3": 12.0, "4": 9.9, "5": 10.0}}}}))
        margins = load_identity_mask_file(p)
        self.assertEqual(identity_excluded(margins, "wham_act_cam01", "ARIA01", 10.0), {3})
        self.assertEqual(identity_excluded(margins, "wham_act_cam01", "aria02", 10.0), set())
        self.assertIsNone(identity_excluded(margins, "wham_act_cam02", "aria01", 10.0))
        self.assertIsNone(load_identity_mask_file(d / "khong_co.json"))

    def test_mask_union_on_paired_only(self):
        fs = eval_frame_sets({1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5}, {3, 9}, {4})
        self.assertEqual(fs.paired, {3, 4})
        self.assertEqual(fs.mask_excluded, {3, 4})
        self.assertTrue(fs.mask_ok)
        self.assertFalse(eval_frame_sets({1}, {1}, {1}, None, set()).mask_ok)


if __name__ == "__main__":
    unittest.main()
