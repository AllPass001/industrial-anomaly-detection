"""Deterministic demonstration images with a clean part and two defects."""

import cv2
import numpy as np


def panel(seed: int, defect: str = "") -> np.ndarray:
    rng = np.random.default_rng(seed)
    width, height = 720, 520
    y, x = np.mgrid[:height, :width].astype(np.float32)
    light = 1.0 - 0.19 * ((x - width / 2) / width * 2) ** 2 - 0.27 * ((y - height / 2) / height * 2) ** 2
    background = np.stack((50 * light, 46 * light, 41 * light), axis=-1)
    background += rng.normal(0, 1.0, (height, width, 1))
    scene = np.clip(background, 0, 255).astype(np.uint8)

    cx = 360 + int(rng.integers(-2, 3))
    cy = 257 + int(rng.integers(-2, 3))
    inner, outer = 52, 171
    radius = np.hypot(x - cx, y - cy)
    angle = np.arctan2(y - cy, x - cx)
    shadow = np.clip((outer + 22 - np.hypot(x - cx - 7, y - cy - 12)) / 27, 0, 1)
    scene = (scene * (1 - shadow[:, :, None] * 0.56)).astype(np.uint8)
    metal = (
        151 + 20 * np.cos(angle + 1.6) + 25 * np.cos(2 * angle + 0.15)
        + 4.5 * np.sin(radius * 2.9) + 2.5 * np.sin(y * 2.1)
        + rng.normal(0, 2.0, (height, width)) + rng.uniform(-3, 3)
    )
    band = (radius < outer) & (radius > inner)
    color = np.stack((metal + 7, metal + 2, metal), axis=-1)
    scene[band] = np.clip(color, 0, 255).astype(np.uint8)[band]
    cv2.circle(scene, (cx, cy), outer, (190, 183, 174), 2, cv2.LINE_AA)
    cv2.circle(scene, (cx, cy), outer - 5, (111, 106, 101), 1, cv2.LINE_AA)
    cv2.circle(scene, (cx, cy), inner + 1, (76, 72, 67), 5, cv2.LINE_AA)
    cv2.circle(scene, (cx, cy), inner - 2, (141, 130, 119), 2, cv2.LINE_AA)
    for dx, dy in [(0, -112), (112, 0), (0, 112), (-112, 0)]:
        point = (cx + dx, cy + dy)
        cv2.circle(scene, (point[0] + 2, point[1] + 3), 18, (196, 188, 179), 2, cv2.LINE_AA)
        cv2.circle(scene, point, 15, (42, 39, 36), -1, cv2.LINE_AA)
        cv2.ellipse(scene, point, (14, 14), 0, 185, 340, (72, 68, 63), 2, cv2.LINE_AA)

    if defect == "划痕":
        points = np.array([(cx + 50, cy - 126), (cx + 70, cy - 111), (cx + 79, cy - 97),
                           (cx + 100, cy - 85), (cx + 120, cy - 66)], dtype=np.int32)
        cv2.polylines(scene, [points], False, (43, 38, 34), 11, cv2.LINE_AA)
        cv2.polylines(scene, [points + [2, 4]], False, (224, 213, 203), 2, cv2.LINE_AA)
        cv2.polylines(scene, [points - [5, 3]], False, (90, 85, 77), 3, cv2.LINE_AA)
    elif defect == "污渍":
        mark = np.zeros((height, width), np.uint8)
        points = np.array([(cx - 140, cy + 48), (cx - 114, cy + 41), (cx - 89, cy + 48),
                           (cx - 75, cy + 62), (cx - 87, cy + 87), (cx - 110, cy + 95),
                           (cx - 125, cy + 81)], dtype=np.int32)
        cv2.fillPoly(mark, [points], 255, cv2.LINE_AA)
        alpha = (cv2.GaussianBlur(mark, (9, 9), 0) / 255 * 0.86)[:, :, None]
        stain = np.stack((metal * 0.24, metal * 0.37, metal * 0.83), axis=-1)
        scene = np.clip(scene * (1 - alpha) + stain * alpha, 0, 255).astype(np.uint8)
    return scene


def examples() -> tuple[list[np.ndarray], list[tuple[str, np.ndarray]]]:
    normal = [panel(seed) for seed in range(12, 22)]
    samples = [
        ("示例 · 正常件", panel(25)),
        ("示例 · 表面划痕", panel(26, "划痕")),
        ("示例 · 局部污渍", panel(27, "污渍")),
    ]
    return normal, samples
