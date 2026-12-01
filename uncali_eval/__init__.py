"""uncali_eval: đánh giá 2 camera hàng loạt cho UncaliPose trên Harmony4D.

Nâng cấp `shelf_2cam.py` (một frame, một cặp camera của Shelf) thành chương trình chạy mọi frame
và mọi cặp camera có thứ tự của một action, tính MPJPE và PA-MPJPE trên 12 khớp, rồi tổng hợp.
Config, mapping và identity mask nằm trong `h4d/`; tracking và GT tự tải từ Google Drive
(`uncali_eval.fetch`). Xem `uncali_eval/README.md`.
"""

__version__ = "0.8.0"
