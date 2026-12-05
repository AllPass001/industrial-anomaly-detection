"""Camera captures and the training layout understood by legacy adapters."""

from datetime import datetime
import os
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from uuid import uuid4

import cv2

from image_io import image_files


def folder_name(text):
    name = text.strip()
    reserved = os.path.isreserved(name) if hasattr(os.path, "isreserved") else PureWindowsPath(name).is_reserved()
    if (not name or name in (".", "..") or name.endswith((".", " "))
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
            or reserved):
        raise ValueError("请输入可作 Windows 文件夹名的产品或类别名称。")
    return name


def normal_images(dataset):
    """Old adapters accept a flat good-only folder or the train/good split."""
    if any((dataset / split).is_dir() for split in ("train", "val", "test")):
        folder = dataset / "train" / "good"
        if not folder.is_dir():
            raise ValueError("此模型需要良品，请将训练良品放在数据集的 train/good 下。")
    else:
        folder = dataset
    files = image_files(folder)
    if not files:
        raise ValueError("所选良品目录里没有图像。")
    return files


def save_photo(directory, frame):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = directory / f"{stamp}_{uuid4().hex[:8]}.png"
    ok, pixels = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("相机原图编码失败。")
    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(pixels.tobytes())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
