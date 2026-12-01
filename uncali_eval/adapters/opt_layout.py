"""Tìm các tệp của một action Harmony4D. Có hai bố cục, cùng một cấu trúc thư mục dữ liệu:

Mặc định, h4d/ trong repo + data/h4d/ (tracking và GT do `uncali_eval.fetch` tải từ Drive):
    h4d/configs/<action>.yml                              cameras: id, extrinsic (CHỈ đọc extrinsic, P9)
    h4d/configs/identity_mask_<action>.json               khoá wham_<action>_<cam>
    h4d/mappings/<action>/wham_<action>_<cam>_person_mapping.txt
    data/h4d/<action>/exo/<cam>/tracking_results.pth
    data/h4d/<action>/processed_data/poses3d/<digits>.npy

--opt-root, repo optimization_model_monocular_3 (OPT):
    <opt>/configs/<action>.yml
    <opt>/configs/identity_mask_<action>.json
    <opt>/inputs/drive/<action>/exo/<cam>/**/tracking_results.pth
    <opt>/inputs/drive/<action>/exo/<cam>/**/wham_<action>_<cam>_person_mapping.txt
    <opt>/inputs/drive/<action>/exo/<cam>/images/*.mp4   (chỉ để lấy kích thước khung hình)
    <opt>/inputs/drive/<action>/processed_data/poses3d/<digits>.npy

Khối `intrinsic` trong yml không bao giờ được đọc (P9).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..errors import ConfigError, DataError
from .assoc import find_mapping_file

log = logging.getLogger(__name__)


@dataclass
class CamSource:
    cam: str
    tracking: Path
    mapping: Path
    video: Optional[Path]
    extrinsic: Optional[dict]
    world: str


@dataclass
class ActionSource:
    action: str
    data_dir: Path
    cams: Dict[str, CamSource]
    gt_dir: Path
    mask_path: Optional[Path]
    config_path: Optional[Path]
    skipped_cams: Dict[str, str] = field(default_factory=dict)


def list_actions(opt_root: Path) -> List[str]:
    drive = Path(opt_root) / "inputs" / "drive"
    return sorted(p.name for p in drive.iterdir() if (p / "exo").is_dir()) if drive.is_dir() else []


def list_h4d_actions(h4d_dir: Path) -> Dict[str, int]:
    """{action: số camera có mapping} cho mọi h4d/configs/<action>.yml."""
    cfg = Path(h4d_dir) / "configs"
    out = {}
    for p in sorted(cfg.glob("*.yml")) if cfg.is_dir() else []:
        maps = Path(h4d_dir) / "mappings" / p.stem
        out[p.stem] = len(list(maps.glob(f"wham_{p.stem}_*_person_mapping.txt"))) if maps.is_dir() else 0
    return out


def _camera_blocks(cfg_path: Optional[Path]) -> Dict[str, dict]:
    if cfg_path is None or not cfg_path.is_file():
        return {}
    import yaml
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    blocks: Dict[str, dict] = {}
    segments = cfg.get("segments") or [cfg]
    for seg in segments:
        for cam in (seg or {}).get("cameras", []) or []:
            cid = str(cam.get("id", "")).strip()
            if not cid:
                continue
            if cid not in blocks or ("extrinsic" in cam and "extrinsic" not in blocks[cid]):
                blocks[cid] = {"extrinsic": cam.get("extrinsic"),
                               "world": str(cam.get("colmap_world", "gt"))}
    return blocks


def _collect(action: str, base: Path, cfg_path: Path, mapping_dir: Callable[[Path], Path],
             mask_path: Optional[Path]) -> ActionSource:
    exo = base / "exo"
    blocks = _camera_blocks(cfg_path if cfg_path.is_file() else None)
    if not blocks:
        log.warning("Không đọc được extrinsic từ %s: mọi MPJPE sẽ là NaN (PA-MPJPE vẫn tính)", cfg_path)
    cams: Dict[str, CamSource] = {}
    skipped: Dict[str, str] = {}
    for cam_dir in sorted(p for p in exo.iterdir() if p.is_dir()):
        cam = cam_dir.name
        pths = sorted(cam_dir.rglob("tracking_results.pth"))
        if len(pths) != 1:
            skipped[cam] = f"{len(pths)} tracking_results.pth"
            continue
        try:
            mapping = find_mapping_file(mapping_dir(cam_dir), action, cam)
        except DataError as e:
            skipped[cam] = str(e)
            continue
        videos = sorted((cam_dir / "images").glob("*.mp4")) if (cam_dir / "images").is_dir() else []
        blk = blocks.get(cam, {})
        cams[cam] = CamSource(cam=cam, tracking=pths[0], mapping=mapping,
                              video=videos[0] if videos else None,
                              extrinsic=blk.get("extrinsic"), world=blk.get("world", "gt"))
    for cam, why in skipped.items():
        log.warning("Bỏ camera %s: %s", cam, why)
    if len(cams) < 2:
        raise DataError(f"Action {action}: chỉ có {len(cams)} camera dùng được")
    return ActionSource(action=action, data_dir=base, cams=cams,
                        gt_dir=base / "processed_data" / "poses3d",
                        mask_path=mask_path if mask_path and Path(mask_path).is_file() else None,
                        config_path=cfg_path if cfg_path.is_file() else None, skipped_cams=skipped)


def _explicit_mask(mask_path: Optional[Path]) -> Optional[Path]:
    if mask_path is None:
        return None
    if not Path(mask_path).is_file():
        raise ConfigError(f"--identity-mask: không có tệp {mask_path}")
    return Path(mask_path)


def load_action(opt_root: Path, action: str, assoc_root: Optional[Path] = None,
                mask_path: Optional[Path] = None) -> ActionSource:
    """Bố cục OPT (--opt-root)."""
    opt_root = Path(opt_root).expanduser()
    base = opt_root / "inputs" / "drive" / action
    if not (base / "exo").is_dir():
        avail = ", ".join(list_actions(opt_root)) or "(không có)"
        raise ConfigError(f"Không có action '{action}' trong {opt_root}/inputs/drive. Có: {avail}")
    mask = _explicit_mask(mask_path) or opt_root / "configs" / f"identity_mask_{action}.json"
    return _collect(action, base, opt_root / "configs" / f"{action}.yml",
                    lambda cam_dir: Path(assoc_root) if assoc_root else cam_dir, mask)


def load_action_h4d(h4d_dir: Path, data_dir: Path, action: str, assoc_root: Optional[Path] = None,
                    mask_path: Optional[Path] = None) -> ActionSource:
    """Bố cục mặc định: h4d/ trong repo + data/h4d/<action>/ (đã tải bằng uncali_eval.fetch)."""
    h4d_dir = Path(h4d_dir)
    cfg_path = h4d_dir / "configs" / f"{action}.yml"
    if not cfg_path.is_file():
        avail = ", ".join(list_h4d_actions(h4d_dir)) or "(không có)"
        raise ConfigError(f"Không có {cfg_path}. Các action có trong h4d/configs: {avail}")
    base = Path(data_dir) / action
    if not (base / "exo").is_dir():
        raise DataError(f"Chưa có dữ liệu của {action} trong {data_dir}: chạy python -m uncali_eval.fetch "
                        f"--action {action}")
    maps = Path(assoc_root) if assoc_root else h4d_dir / "mappings" / action
    mask = _explicit_mask(mask_path) or h4d_dir / "configs" / f"identity_mask_{action}.json"
    return _collect(action, base, cfg_path, lambda cam_dir: maps, mask)
