"""Phiên bản Harmony4D của shelf_2cam.py: mọi frame × mọi cặp camera có thứ tự, MPJPE/PA-MPJPE.

    python shelf_2cam_h4d.py --action 002_mma5 --cam-pool cam01,cam05,cam10,cam19 --workers 3

Xem uncali_eval/README.md. shelf_2cam.py (Shelf, frame 576, camera 0–1) giữ nguyên làm tham chiếu.
"""
import sys

from uncali_eval.run import main

if __name__ == "__main__":
    sys.exit(main())
