"""Tải dữ liệu theo h4d/ (Drive được thay bằng hàm giả, không cần mạng)."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from uncali_eval import fetch
from uncali_eval.adapters.opt_layout import list_h4d_actions, load_action_h4d
from uncali_eval.errors import ConfigError, DataError

YML = """segments:
  - name: "act_aria01"
    target_person: aria01
    ground_truth_dir: "GTGTGTGTGTGTGTGTGTGTGT"
    cameras:
      - id: "cam01"
        pkl: "PKL1PKL1PKL1PKL1PKL1PKL1"
        tracking_result: "TRK1TRK1TRK1TRK1TRK1TRK1"
        colmap_world: "gt"
        extrinsic: {R: [[1,0,0],[0,1,0],[0,0,1]], t: [0,0,0]}
        intrinsic: {K: "không bao giờ được đọc"}
      - id: "cam02"
        tracking_result: "https://drive.google.com/file/d/TRK2TRK2TRK2TRK2TRK2TRK2/view?usp=sharing"
      - id: "cam03"
        tracking_result: "TRK3TRK3TRK3TRK3TRK3TRK3"
  - name: "act_aria02"
    target_person: aria02
    ground_truth_dir: "GTGTGTGTGTGTGTGTGTGTGT"
    cameras: []
"""


def _zip_bytes(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _npy_bytes(arr):
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=True)
    return buf.getvalue()


class FakeDrive:
    """Thay fetch._download: ghi nội dung theo Drive ID và đếm số lần tải."""

    def __init__(self, files):
        self.files = files
        self.calls = []

    def __call__(self, file_id, dest):
        self.calls.append(file_id)
        Path(dest).write_bytes(self.files[file_id])


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.h4d = self.root / "h4d"
        self.data = self.root / "data"
        (self.h4d / "configs").mkdir(parents=True)
        (self.h4d / "configs" / "act.yml").write_text(YML, encoding="utf-8")
        maps = self.h4d / "mappings" / "act"
        maps.mkdir(parents=True)
        for cam in ("cam01", "cam02"):  # cam03 không có mapping
            (maps / f"wham_act_{cam}_person_mapping.txt").write_text("0 = aria01\n")
        gt = {"aria01": np.zeros((17, 4))}
        self.drive = FakeDrive({
            "GTGTGTGTGTGTGTGTGTGTGT": _zip_bytes({"poses3d/00001.npy": _npy_bytes(gt),
                                                   "poses3d/00002.npy": _npy_bytes(gt),
                                                   "__MACOSX/poses3d/._00001.npy": b"x"}),
            "TRK1TRK1TRK1TRK1TRK1TRK1": b"tracking cam01",
            "TRK2TRK2TRK2TRK2TRK2TRK2": b"tracking cam02",
            "TRK3TRK3TRK3TRK3TRK3TRK3": b"tracking cam03",
            "NEWNEWNEWNEWNEWNEWNEWNEW": b"tracking cam01 v2",
            "HTMLHTMLHTMLHTMLHTMLHTML": b"<!DOCTYPE html><html>Sign in</html>",
        })

    def fetch(self, **kw):
        with mock.patch.object(fetch, "_download", self.drive):
            return fetch.fetch_action("act", self.h4d, self.data, **kw)

    def test_drive_ids_and_mapped_cams(self):
        gt, trk = fetch.drive_ids(self.h4d / "configs" / "act.yml")
        self.assertEqual(gt, "GTGTGTGTGTGTGTGTGTGTGT")
        self.assertEqual(trk["cam02"], "TRK2TRK2TRK2TRK2TRK2TRK2")   # link Drive → ID
        self.assertEqual(fetch.mapped_cams(self.h4d, "act"), ["cam01", "cam02"])
        self.assertEqual(list_h4d_actions(self.h4d), {"act": 2})

    def test_downloads_only_mapped_cams_and_reuses(self):
        info = self.fetch()
        base = self.data / "act"
        self.assertEqual((base / "exo" / "cam01" / "tracking_results.pth").read_bytes(), b"tracking cam01")
        self.assertFalse((base / "exo" / "cam03").exists())
        self.assertEqual(sorted(p.name for p in (base / "processed_data" / "poses3d").iterdir()),
                         ["00001.npy", "00002.npy"])
        self.assertFalse((base / "processed_data" / "poses3d.zip").exists())
        self.assertEqual(info["gt"]["npy_files"], 2)
        self.assertEqual(info["tracking"]["cam02"]["id"], "TRK2TRK2TRK2TRK2TRK2TRK2")
        self.assertEqual(len(self.drive.calls), 3)
        self.fetch()                                    # lần hai: không tải lại
        self.assertEqual(len(self.drive.calls), 3)
        marker = json.loads((base / fetch.MARKER).read_text())
        self.assertEqual(marker["tracking"]["cam01"]["bytes"], len(b"tracking cam01"))

    def test_changed_drive_id_redownloads(self):
        self.fetch(cams=["cam01"])
        yml = self.h4d / "configs" / "act.yml"
        yml.write_text(YML.replace("TRK1TRK1TRK1TRK1TRK1TRK1", "NEWNEWNEWNEWNEWNEWNEWNEW"), encoding="utf-8")
        self.fetch(cams=["cam01"])
        self.assertEqual((self.data / "act" / "exo" / "cam01" / "tracking_results.pth").read_bytes(),
                         b"tracking cam01 v2")

    def test_no_fetch_reports_missing(self):
        with self.assertRaises(DataError):
            self.fetch(download=False)

    def test_camera_without_mapping_is_config_error(self):
        with self.assertRaises(ConfigError):
            self.fetch(cams=["cam01", "cam03"])

    def test_html_page_is_rejected(self):
        yml = self.h4d / "configs" / "act.yml"
        yml.write_text(YML.replace("TRK1TRK1TRK1TRK1TRK1TRK1", "HTMLHTMLHTMLHTMLHTMLHTML"), encoding="utf-8")
        with self.assertRaises(DataError):
            self.fetch(cams=["cam01"])
        self.assertFalse((self.data / "act" / "exo" / "cam01" / "tracking_results.pth").exists())

    def test_zip_path_traversal_is_rejected(self):
        z = self.root / "bad.zip"
        z.write_bytes(_zip_bytes({"../../evil.npy": b"x"}))
        with self.assertRaises(DataError):
            fetch.safe_extract_npy(z, self.root / "out")
        self.assertFalse((self.root / "out").exists())
        z.write_bytes(_zip_bytes({"/abs/evil.npy": b"x"}))
        with self.assertRaises(DataError):
            fetch.safe_extract_npy(z, self.root / "out")

    def test_load_action_h4d_after_fetch(self):
        self.fetch()
        src = load_action_h4d(self.h4d, self.data, "act")
        self.assertEqual(sorted(src.cams), ["cam01", "cam02"])
        self.assertEqual(src.cams["cam01"].mapping.parent, self.h4d / "mappings" / "act")
        self.assertIsNotNone(src.cams["cam01"].extrinsic)
        self.assertIsNone(src.cams["cam02"].extrinsic)
        self.assertIsNone(src.cams["cam01"].video)
        self.assertIsNone(src.mask_path)                # không có identity_mask_act.json
        self.assertEqual(src.gt_dir, self.data / "act" / "processed_data" / "poses3d")

    def test_unknown_action_lists_available(self):
        with self.assertRaises(ConfigError) as cm:
            fetch.fetch_action("khong_co", self.h4d, self.data)
        self.assertIn("act", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
