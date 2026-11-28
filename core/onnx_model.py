"""Run a single-image anomaly-detection ONNX export on CPU."""

import cv2
import numpy as np

from model_profiles import NORMALIZATIONS


class OnnxModel:
    def __init__(self, profile):
        config = profile.settings
        size = config.get("input_size", [224, 224])
        if (not isinstance(size, list) or len(size) != 2
                or any(type(dim) is not int or not 1 <= dim <= 4096 for dim in size)):
            raise ValueError("input_size 应为 [宽, 高]，每边为 1 至 4096 的整数。")
        self.size = tuple(size)
        mode = config.get("normalization", "unit")
        if mode not in NORMALIZATIONS:
            raise ValueError("normalization 应为 unit、imagenet 或 raw。")
        self.scale = 1.0 if mode == "raw" else 1.0 / 255
        self.mean = self._channels(config.get("mean", [0.485, 0.456, 0.406] if mode == "imagenet" else [0, 0, 0]))
        self.std = self._channels(config.get("std", [0.229, 0.224, 0.225] if mode == "imagenet" else [1, 1, 1]))
        if np.any(self.std <= 0):
            raise ValueError("归一化标准差 std 必须为正数。")
        try:
            self.net = cv2.dnn.readNetFromONNX(np.fromfile(profile.file("file", "model.onnx"), dtype=np.uint8))
        except cv2.error as error:
            raise ValueError("OpenCV 无法读取这个 ONNX 文件。请检查导出算子或使用 Python 适配器。") from error
        self.outputs = self.net.getUnconnectedOutLayersNames()
        self.score_name = config.get("score_output") or None
        self.map_name = config.get("map_output") or None
        for name in (self.score_name, self.map_name):
            if name is not None and name not in self.outputs:
                raise ValueError(f"ONNX 中找不到输出 {name}。可用输出为 {', '.join(self.outputs)}。")
        if self.score_name and self.score_name == self.map_name:
            raise ValueError("分数输出和热图输出应使用不同的名称。")
        width, height = self.size
        self._evaluate(np.full((height, width, 3), 127, dtype=np.uint8))

    @staticmethod
    def _channels(value):
        channels = np.asarray(value, dtype=np.float32)
        if channels.shape != (3,) or not np.all(np.isfinite(channels)):
            raise ValueError("mean 和 std 应各包含三个有限的 RGB 数值。")
        return channels

    @staticmethod
    def _kind(value):
        if value.ndim == 0:
            return "score"
        if value.ndim == 2:
            return "map"
        return None

    def _evaluate(self, image):
        rgb = cv2.cvtColor(cv2.resize(image, self.size), cv2.COLOR_BGR2RGB).astype(np.float32)
        normalized = (rgb * self.scale - self.mean) / self.std
        try:
            self.net.setInput(np.ascontiguousarray(normalized.transpose(2, 0, 1)[None]))
            outputs = dict(zip(self.outputs, self.net.forward(self.outputs)))
        except cv2.error as error:
            raise ValueError("ONNX 推理失败。请检查输入尺寸、NCHW 布局和 OpenCV 算子支持。") from error
        outputs = {name: value.squeeze() for name, value in outputs.items()}

        def get(name, kind):
            if name:
                if self._kind(outputs[name]) != kind:
                    raise ValueError(f"输出 {name} 的张量形状与 {kind}_output 不符。")
                return outputs[name]
            matches = [value for value in outputs.values() if self._kind(value) == kind]
            if len(matches) > 1:
                raise ValueError(f"有多个候选 {kind} 输出，请在配置.json 指定 {kind}_output。")
            return matches[0] if matches else None

        score = get(self.score_name, "score")
        heat = get(self.map_name, "map")
        if score is None and heat is None:
            raise ValueError("ONNX 应输出一个异常分数或一张二维异常图。")
        if heat is not None and not np.all(np.isfinite(heat)):
            raise ValueError("ONNX 异常图包含非有限数值。")
        score = float(score if score is not None else heat.max())
        if not np.isfinite(score):
            raise ValueError("ONNX 异常分数必须是有限数值。")
        return score, heat

    def predict(self, image):
        score, heat = self._evaluate(image)
        if heat is None:
            return score, None
        heat = heat.astype(np.float64)
        low, high = heat.min(), heat.max()
        if low == high:
            return score, image.copy()
        size = (image.shape[1], image.shape[0])
        intensity = cv2.resize(((heat - low) / (high - low)).astype(np.float32), size)
        palette = cv2.applyColorMap(np.round(255 * intensity).astype(np.uint8), cv2.COLORMAP_TURBO)
        alpha = (intensity * 0.72)[..., None]
        return score, np.round(image * (1 - alpha) + palette * alpha).astype(np.uint8)
