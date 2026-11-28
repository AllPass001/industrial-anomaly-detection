"""Editable ResNet18 normal-image detector shipped with the workbench."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from typing import Callable

import cv2
import numpy as np

from image_io import read_image

MIN_NORMAL_IMAGES = 3
MAX_NORMAL_IMAGES = 40
FEATURE_SIZE = 96
MODEL_VERSION = 1
INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class NormalModel:
    bank: np.ndarray
    threshold: float
    count: int
    trained: str

    def save(self, path: Path) -> None:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temp = Path(stream.name)
        try:
            np.savez_compressed(
                temp, version=MODEL_VERSION, bank=self.bank, threshold=self.threshold,
                count=self.count, trained=self.trained,
            )
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "NormalModel":
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"].item()) != MODEL_VERSION:
                raise ValueError("良品模型版本不兼容")
            bank = np.asarray(data["bank"], dtype=np.float32)
            threshold = float(data["threshold"].item())
            count = int(data["count"].item())
            trained = str(data["trained"].item())
        if (
            bank.ndim != 2 or bank.shape[1] != FEATURE_SIZE or not 0 < len(bank) <= 4096
            or not np.isfinite(bank).all() or not np.isfinite(threshold)
            or threshold <= 0 or count < MIN_NORMAL_IMAGES
        ):
            raise ValueError("良品模型文件无效")
        return cls(np.ascontiguousarray(bank), threshold, count, trained)


class Detector:
    def __init__(self, backbone: Path):
        self.backbone = backbone
        self.network = None
        rng = np.random.default_rng(508)
        half = FEATURE_SIZE // 2
        self.projections = tuple(
            (rng.standard_normal((channels, half)) / np.sqrt(half)).astype(np.float32)
            for channels in (128, 256)
        )

    @staticmethod
    def _project(feature: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        channels, height, width = feature.shape
        padded = np.pad(feature, ((0, 0), (1, 1), (1, 1)), mode="edge")
        pooled = np.zeros_like(feature)
        for y in range(3):
            for x in range(3):
                pooled += padded[:, y:y + height, x:x + width]
        positions = np.ascontiguousarray(pooled.reshape(channels, -1).T)
        return cv2.gemm(positions, matrix, 1 / 9, None, 0.0).reshape(height, width, -1)

    def embed(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        if self.network is None:
            self.network = cv2.dnn.readNetFromONNX(np.fromfile(self.backbone, dtype=np.uint8))
        resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        blob = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
        self.network.setInput(blob)
        middle, deep = self.network.forward(["middle", "deep"])
        middle = self._project(middle[0], self.projections[0])
        deep = self._project(deep[0], self.projections[1])
        height, width = middle.shape[:2]
        deep = np.stack([
            cv2.resize(deep[:, :, index], (width, height), interpolation=cv2.INTER_LINEAR)
            for index in range(deep.shape[2])
        ], axis=2)
        vectors = np.concatenate((middle, deep), axis=2).reshape(height * width, -1)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
        return vectors, (height, width)

    @staticmethod
    def _raw_map(vectors: np.ndarray, shape: tuple[int, int], bank: np.ndarray) -> np.ndarray:
        similarities = cv2.gemm(vectors, bank, 1.0, None, 0.0, flags=cv2.GEMM_2_T)
        distances = np.sqrt(np.maximum(2 - 2 * similarities.max(axis=1), 0.0)).reshape(shape)
        return cv2.GaussianBlur(distances, (3, 3), 0.65)

    @staticmethod
    def _score(distances: np.ndarray) -> float:
        flat = distances.ravel()
        size = max(1, round(len(flat) * 0.01))
        return float(np.partition(flat, len(flat) - size)[-size:].mean())

    def fit(
        self,
        images: list[np.ndarray | Path],
        progress: Callable[[int, int], None],
        stop: Event,
    ) -> NormalModel:
        if len(images) < MIN_NORMAL_IMAGES:
            raise ValueError(f"请先录入至少 {MIN_NORMAL_IMAGES} 张良品图像")
        if len(images) > MAX_NORMAL_IMAGES:
            indices = np.linspace(0, len(images) - 1, MAX_NORMAL_IMAGES, dtype=int)
            images = [images[index] for index in indices]
        embeddings = []
        for index, entry in enumerate(images, 1):
            if stop.is_set():
                raise InterruptedError
            if isinstance(entry, Path):
                try:
                    image = read_image(entry)
                except (OSError, ValueError):
                    progress(index, len(images))
                    continue
            else:
                image = entry
            embeddings.append(self.embed(image))
            progress(index, len(images))
        count = len(embeddings)
        if count < MIN_NORMAL_IMAGES:
            raise ValueError(f"可读取的良品只有 {count} 张，请检查所选目录")
        if stop.is_set():
            raise InterruptedError

        # Reserve normal examples to estimate how far a new good item can be
        # from the bank. The reserved images never provide bank vectors.
        held_out = {count - 1, *range(4, count - 1, 5)}
        per_image = min(784, 4096 // (count - len(held_out)))
        rng = np.random.default_rng(394)
        pieces = []
        for index, (vectors, _) in enumerate(embeddings):
            if index not in held_out:
                selected = rng.choice(len(vectors), per_image, replace=False)
                pieces.append(vectors[selected])
        bank = np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)
        good_scores = [
            self._score(self._raw_map(*embeddings[index], bank)) for index in sorted(held_out)
        ]
        threshold = max(0.095, float(np.quantile(good_scores, 0.95)) * 1.16)
        return NormalModel(bank, threshold, count, datetime.now().astimezone().isoformat(timespec="seconds"))

    def detect(self, image: np.ndarray, model: NormalModel, threshold: float) -> tuple[float, np.ndarray]:
        vectors, shape = self.embed(image)
        anomaly_map = self._raw_map(vectors, shape, model.bank)
        score = self._score(anomaly_map) / model.threshold
        region = cv2.resize(
            anomaly_map / (model.threshold * threshold),
            (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR,
        )
        peak = max(1.35, float(region.max()))
        visible = max(0.55, peak * 0.29)
        strength = np.clip((region - visible) / (peak - visible), 0, 1)
        palette = cv2.applyColorMap(np.round(strength * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        alpha = (strength ** 0.9 * 0.77).astype(np.float32)[:, :, None]
        overlay = np.clip(image * (1 - alpha) + palette * alpha, 0, 255).astype(np.uint8)
        return score, overlay


@dataclass
class LoadedModel:
    detector: Detector
    normal: NormalModel

    @property
    def count(self):
        return self.normal.count


def load(model_dir, trained_file):
    """Return None until a normal-image feature bank has been trained."""
    if not trained_file.is_file():
        return None
    return LoadedModel(Detector(model_dir / "resnet18_features.onnx"), NormalModel.load(trained_file))


def train(model_dir, image_paths, output_file, progress):
    """Build and save a new normal-image bank."""
    detector = Detector(model_dir / "resnet18_features.onnx")
    detector.fit(image_paths, progress, Event()).save(output_file)


def predict(state, bgr_image, threshold):
    """Return the image anomaly score and BGR heatmap."""
    return state.detector.detect(bgr_image, state.normal, threshold)
