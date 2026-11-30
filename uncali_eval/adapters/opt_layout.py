"""Đọc dữ liệu một action từ bố cục của repo optimization_model_monocular_3 (OPT).

    <opt>/configs/<action>.yml                      cameras: id, extrinsic (CHỈ đọc extrinsic, P9)
    <opt>/inputs/drive/<action>/exo/<cam>/**/tracking_results.pth
    <opt>/inputs/drive/<action>/exo/<cam>/**/wham_<action>_<cam>_person_mapping.txt
    <opt>/inputs/drive/<action>/exo/<cam>/images/*.mp4   (chỉ để lấy kích thước khung hình)
    <opt>/inputs/drive/<action>/processed_data/poses3d/<digits>.npy
    <opt>/configs/identity_mask_<action>.json        (khoá wham_<action>_<cam>)

Khối `intrinsic` trong yml không bao giờ được đọc (P9).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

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
    opt_root: Path
    cams: Dict[str, CamSource]
    gt_dir: Path
    mask_path: Optional[Path]
    config_path: Optional[Path]
    skipped_cams: Dict[str, str] = field(default_factory=dict)


def list_actions(opt_root: Path) -> List[str]:
    drive = Path(opt_root) / "inputs" / "drive"
    return sorted(p.name for p in drive.iterdir() if (p / "exo").is_dir()) if drive.is_dir() else []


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


def load_action(opt_root: Path, action: str, assoc_root: Optional[Path] = None,
                mask_path: Optional[Path] = None) -> ActionSource:
    opt_root = Path(opt_root).expanduser()
    base = opt_root / "inputs" / "drive" / action
    exo = base / "exo"
    if not exo.is_dir():
        avail = ", ".join(list_actions(opt_root)) or "(không có)"
        raise ConfigError(f"Không có action '{action}' trong {opt_root}/inputs/drive. Có: {avail}")
    cfg_path = opt_root / "configs" / f"{action}.yml"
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
            mapping = find_mapping_file(Path(assoc_root) if assoc_root else cam_dir, action, cam)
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

    if mask_path is None:
        cand = opt_root / "configs" / f"identity_mask_{action}.json"
        mask_path = cand if cand.is_file() else None
    return ActionSource(action=action, opt_root=opt_root, cams=cams,
                        gt_dir=base / "processed_data" / "poses3d", mask_path=mask_path,
                        config_path=cfg_path if cfg_path.is_file() else None, skipped_cams=skipped)
