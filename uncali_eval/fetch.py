"""Tải dữ liệu Harmony4D của một action từ Google Drive, theo Drive ID trong h4d/configs/<action>.yml.

    python -m uncali_eval.fetch --action 002_mma5                      # mọi camera có mapping
    python -m uncali_eval.fetch --action 002_mma5 --cams cam01,cam05   # chỉ vài camera
    python -m uncali_eval.fetch                                        # liệt kê action

`python -m uncali_eval.run` tự gọi bước này khi thiếu dữ liệu, nên thường không cần chạy riêng.

Chỉ tải hai thứ:
  * `tracking_result` của từng camera  → data/h4d/<action>/exo/<cam>/tracking_results.pth
    (chỉ camera có h4d/mappings/<action>/wham_<action>_<cam>_person_mapping.txt);
  * `ground_truth_dir` (poses3d.zip)   → data/h4d/<action>/processed_data/poses3d/*.npy.
Không tải pkl WHAM, video hay GT 2D. Không đọc khối `intrinsic` (P9).

Tệp đã tải được ghi vào data/h4d/<action>/fetch_source.json (Drive ID, số byte, sha1) và được dùng lại
khi Drive ID không đổi. Các tệp Drive phải được chia sẻ "Anyone with the link".

Tệp tải về là dữ liệu không tin cậy (P6): zip GT chỉ được lấy các tệp .npy, đường dẫn có '..' hoặc tuyệt
đối thì bị từ chối, tổng dung lượng giải nén có giới hạn. tracking_results.pth là pickle; chỉ tải từ
Drive ID nằm trong h4d/configs của repo này.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Tuple

from .config import DATA_DIR, H4D_DIR
from .errors import ConfigError, DataError

log = logging.getLogger("uncali_eval.fetch")

DRIVE_ID = re.compile(r"^[A-Za-z0-9_-]{20,}$")
DRIVE_LINK = re.compile(r"drive\.google\.com/\S*?(?:/d/|[?&]id=)([A-Za-z0-9_-]{20,})")
MARKER = "fetch_source.json"
TRACKING_NAME = "tracking_results.pth"
MAX_GT_UNZIPPED_BYTES = 2 * 1024 ** 3


def drive_id(value) -> Optional[str]:
    """File ID từ một ID hoặc link Drive; None nếu không phải."""
    if value is None:
        return None
    text = str(value).strip()
    m = DRIVE_LINK.search(text)
    if m:
        return m.group(1)
    return text if DRIVE_ID.match(text) else None


def drive_ids(cfg_path: Path) -> Tuple[Optional[str], Dict[str, str]]:
    """(Drive ID của GT 3D, {cam: Drive ID của tracking_results.pth}) từ h4d/configs/<action>.yml."""
    import yaml
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) or {}
    gt_ids, tracking = [], {}
    for seg in cfg.get("segments") or [cfg]:
        gid = drive_id((seg or {}).get("ground_truth_dir"))
        if gid and gid not in gt_ids:
            gt_ids.append(gid)
        for cam in (seg or {}).get("cameras", []) or []:
            cid = str(cam.get("id", "")).strip()
            tid = drive_id(cam.get("tracking_result"))
            if cid and tid:
                tracking.setdefault(cid, tid)
    if len(gt_ids) > 1:
        raise ConfigError(f"{cfg_path}: các segment trỏ tới nhiều GT khác nhau {gt_ids}")
    return (gt_ids[0] if gt_ids else None), tracking


def mapped_cams(h4d_dir: Path, action: str) -> List[str]:
    d = Path(h4d_dir) / "mappings" / action
    pat = re.compile(rf"^wham_{re.escape(action)}_(cam\d+)_person_mapping\.txt$")
    return sorted(m.group(1) for p in (d.iterdir() if d.is_dir() else []) for m in [pat.match(p.name)] if m)


# --------------------------------------------------------------------------- tải
def _download(file_id: str, dest: Path) -> None:
    """Tải một tệp Drive về đúng `dest` (tách riêng để test thay thế)."""
    try:
        import gdown
    except ImportError as e:
        raise ConfigError("Tải từ Google Drive cần gdown: pip install gdown") from e
    try:
        got = gdown.download(id=file_id, output=str(dest), quiet=False)
    except Exception as e:  # gdown báo lỗi quyền truy cập bằng nhiều loại ngoại lệ
        raise DataError(f"Không tải được Drive ID {file_id}: {e}. Tệp phải được chia sẻ "
                        "'Anyone with the link'.") from e
    if not got or not dest.is_file():
        raise DataError(f"Không tải được Drive ID {file_id} (gdown không trả về tệp)")


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_file(file_id: str, dest: Path, what: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".download")
    tmp.unlink(missing_ok=True)
    log.info("Tải %s (Drive ID %s)", what, file_id)
    _download(file_id, tmp)
    with open(tmp, "rb") as f:
        head = f.read(512).lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        tmp.unlink(missing_ok=True)
        raise DataError(f"{what}: Drive trả về trang HTML thay vì tệp (ID {file_id}); kiểm tra quyền chia sẻ")
    tmp.replace(dest)
    return dest


def safe_extract_npy(zip_path: Path, dest_dir: Path, max_bytes: int = MAX_GT_UNZIPPED_BYTES) -> int:
    """Giải nén mọi tệp .npy trong zip vào thẳng `dest_dir` (bỏ thư mục con). Trả về số tệp."""
    dest_dir = Path(dest_dir)
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as e:
        raise DataError(f"{zip_path} không phải tệp zip") from e
    with zf:
        chosen = {}
        total = 0
        for m in zf.infolist():
            if m.is_dir():
                continue
            p = PurePosixPath(m.filename.replace("\\", "/"))
            if p.is_absolute() or ".." in p.parts or re.match(r"^[A-Za-z]:", m.filename):
                raise DataError(f"{zip_path}: đường dẫn không an toàn trong zip: {m.filename!r}")
            if p.suffix.lower() != ".npy" or "__MACOSX" in p.parts or p.name.startswith("._"):
                continue
            if p.name in chosen:
                raise DataError(f"{zip_path}: trùng tên {p.name} trong zip")
            chosen[p.name] = m
            total += m.file_size
        if not chosen:
            raise DataError(f"{zip_path}: không có tệp .npy")
        if total > max_bytes:
            raise DataError(f"{zip_path}: giải nén ra {total} byte, vượt giới hạn {max_bytes}")
        tmp = dest_dir.with_name(dest_dir.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for name, m in chosen.items():
            with zf.open(m) as src, open(tmp / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.rmtree(dest_dir, ignore_errors=True)
    tmp.rename(dest_dir)
    return len(chosen)


def fetch_action(action: str, h4d_dir: Path = H4D_DIR, data_dir: Path = DATA_DIR,
                 cams: Optional[Iterable[str]] = None, download: bool = True) -> dict:
    """Bảo đảm data/h4d/<action>/ có tracking của `cams` (mặc định: mọi camera có mapping) và GT.

    Trả về nội dung fetch_source.json (ghi vào run_meta.json)."""
    h4d_dir, data_dir = Path(h4d_dir), Path(data_dir)
    cfg_path = h4d_dir / "configs" / f"{action}.yml"
    if not cfg_path.is_file():
        from .adapters.opt_layout import list_h4d_actions
        avail = ", ".join(list_h4d_actions(h4d_dir)) or "(không có)"
        raise ConfigError(f"Không có {cfg_path}. Các action có trong h4d/configs: {avail}")
    gt_id, tracking_ids = drive_ids(cfg_path)
    with_map = mapped_cams(h4d_dir, action)
    if not with_map:
        raise ConfigError(f"{action}: không có mapping nào trong {h4d_dir / 'mappings' / action}. "
                          "Tạo mapping từ OPT theo h4d/README.md")
    wanted = sorted(set(cams)) if cams else with_map
    no_map = [c for c in wanted if c not in with_map]
    if no_map:
        raise ConfigError(f"{action}: camera {no_map} không có mapping trong h4d/mappings/{action}/. "
                          f"Camera có mapping: {with_map}")
    no_id = [c for c in wanted if c not in tracking_ids]
    if no_id:
        raise ConfigError(f"{cfg_path}: camera {no_id} không có Drive ID tracking_result")
    if not gt_id:
        raise ConfigError(f"{cfg_path}: thiếu Drive ID ground_truth_dir")

    base = data_dir / action
    marker_path = base / MARKER
    marker = json.loads(marker_path.read_text(encoding="utf-8")) if marker_path.is_file() else {}
    marker.setdefault("tracking", {})
    marker["config"] = str(cfg_path)
    marker["config_sha1"] = _sha1(cfg_path)

    def save():
        base.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(json.dumps(marker, indent=1, ensure_ascii=False), encoding="utf-8")

    def need(have: bool, entry: Optional[dict], fid: str, what: str) -> bool:
        if have and entry and entry.get("id") == fid:
            return False
        if have and not entry:
            log.warning("%s: có sẵn nhưng không rõ Drive ID nguồn; dùng tệp có sẵn", what)
            return False
        if not download:
            raise DataError(f"Thiếu hoặc cũ {what} (Drive ID {fid}); bỏ --no-fetch để tải")
        return True

    gt_dir = base / "processed_data" / "poses3d"
    have_gt = gt_dir.is_dir() and any(gt_dir.glob("*.npy"))
    if need(have_gt, marker.get("gt"), gt_id, f"GT 3D của {action}"):
        zpath = _fetch_file(gt_id, base / "processed_data" / "poses3d.zip", f"GT 3D của {action}")
        n = safe_extract_npy(zpath, gt_dir)
        marker["gt"] = {"id": gt_id, "zip_bytes": zpath.stat().st_size, "zip_sha1": _sha1(zpath), "npy_files": n}
        zpath.unlink()
        save()
    elif not marker.get("gt"):
        marker["gt"] = {"id": None, "note": "có sẵn, không tải"}

    for cam in wanted:
        dest = base / "exo" / cam / TRACKING_NAME
        fid = tracking_ids[cam]
        if need(dest.is_file(), marker["tracking"].get(cam), fid, f"tracking {action}/{cam}"):
            _fetch_file(fid, dest, f"tracking {action}/{cam}")
            marker["tracking"][cam] = {"id": fid, "bytes": dest.stat().st_size, "sha1": _sha1(dest)}
            save()
        elif not marker["tracking"].get(cam):
            marker["tracking"][cam] = {"id": None, "note": "có sẵn, không tải"}
    save()
    return marker


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m uncali_eval.fetch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--action")
    ap.add_argument("--cams", help="camera cần tải, cách nhau bởi dấu phẩy (mặc định: mọi camera có mapping)")
    ap.add_argument("--h4d-dir", type=Path, default=H4D_DIR)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if not args.action:
        from .adapters.opt_layout import list_h4d_actions
        print("Cần --action. Action trong h4d/configs (số camera có mapping):")
        for a, n in list_h4d_actions(args.h4d_dir).items():
            print(f"  {a:16} {n}")
        return 2
    cams = [c.strip() for c in args.cams.split(",") if c.strip()] if args.cams else None
    try:
        info = fetch_action(args.action, args.h4d_dir, args.data_dir, cams)
    except (ConfigError, DataError) as e:
        log.error("%s", e)
        return e.exit_code
    log.info("Xong: %s (%d camera)", args.data_dir / args.action, len(info["tracking"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
