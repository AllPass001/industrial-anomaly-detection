"""Images and results shared between the workbench and its model process."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_TYPES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MIN_NORMAL_IMAGES = 3


def decode_image(data: bytes | np.ndarray) -> np.ndarray | None:
    encoded = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None


def read_image(path: Path) -> np.ndarray:
    image = decode_image(np.fromfile(path, dtype=np.uint8))
    if image is None or not image.size:
        raise ValueError(f"无法读取图像 {path.name}")
    return image


def image_files(folder: Path, *, recursive: bool = False) -> list[Path]:
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(
        (path for path in candidates if path.is_file() and path.suffix.lower() in IMAGE_TYPES),
        key=lambda path: str(path).casefold(),
    )


def encode_image(image: np.ndarray, max_side: int = 1280) -> bytes:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1:
        image = cv2.resize(
            image, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    okay, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not okay:
        raise ValueError("无法编码结果图片")
    return data.tobytes()


@dataclass
class Result:
    heatmap: np.ndarray | None
    score: float | None
    threshold: float | None
    verdict: str
    elapsed_ms: float
