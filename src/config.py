"""Đọc file cấu hình trong configs/ và biến môi trường trong .env."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")


def load_config(path: str | Path) -> dict[str, Any]:
    """Đọc một file YAML trong configs/. Đường dẫn tương đối tính từ thư mục dự án."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("name", path.stem)
    return cfg


def resolve(path: str | Path) -> Path:
    """Chuyển đường dẫn trong config (tương đối với thư mục dự án) thành đường dẫn tuyệt đối."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
