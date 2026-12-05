"""示例算法：从两类照片学习一个亮度分界值。"""

import cv2
import numpy as np


def brightness(image):
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean())


def fit(train_dir, progress):
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    photos = sorted(p for p in train_dir.glob("*/*") if p.is_file() and p.suffix.lower() in suffixes)
    good, defects = [], []
    for index, path in enumerate(photos, 1):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取 {path.name}")
        group = good if path.parent.name == "good" else defects
        group.append(brightness(image))
        progress(index, len(photos))
    if not good or not defects:
        raise ValueError("请在训练集中各拍至少一张良品（good）和缺陷图（如 defect）。")
    normal, abnormal = float(np.mean(good)), float(np.mean(defects))
    if abs(normal - abnormal) < 1e-6:
        raise ValueError("两类样本的平均亮度相同，无法学习亮度分界值。")
    return {"boundary": (normal + abnormal) / 2, "direction": 1 if abnormal > normal else -1}


def classify(parameters, image):
    score = parameters["direction"] * (brightness(image) - parameters["boundary"])
    return score, "NG" if score >= 0 else "OK"
