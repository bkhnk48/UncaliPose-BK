"""Lỗi dừng cả lượt chạy (P4): lỗi cấu hình thoát mã 2, lỗi dữ liệu thoát mã 3."""


class ConfigError(Exception):
    exit_code = 2


class DataError(Exception):
    exit_code = 3
