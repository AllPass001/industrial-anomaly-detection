"""Read model descriptions shared by the UI and the inference process."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


BUILTIN = "resnet18"
MANIFEST = "配置.json"
THRESHOLD_LIMIT = 1_000_000_000
VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
NORMALIZATIONS = {
    "unit": "RGB 0–1",
    "imagenet": "RGB 0–1 + ImageNet 均值与标准差",
    "raw": "RGB 0–255",
}


@dataclass(frozen=True)
class ModelProfile:
    folder: Path
    name: str
    version: str
    kind: str
    threshold: float
    python: str
    settings: dict

    @property
    def label(self):
        return f"{self.name} · v{self.version}"

    @property
    def checkpoint(self):
        return self.settings.get("checkpoint", "trained.npz")

    @classmethod
    def read(cls, folder: Path):
        config = json.loads((folder / MANIFEST).read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("配置.json 应包含一个 JSON 对象。")
        name = config.get("name", folder.name)
        version = str(config.get("version", "1"))
        kind = config.get("kind")
        if not isinstance(name, str) or not (1 <= len(name.strip()) <= 80):
            raise ValueError("模型名称应为 1 至 80 个字符。")
        if not VERSION_PATTERN.fullmatch(version) or version.endswith("."):
            raise ValueError("版本号请使用字母、数字、点、短横线或下划线。")
        if kind not in ("onnx", "python"):
            raise ValueError("模型类型 kind 应为 onnx 或 python。")
        threshold = float(config.get("threshold", 1.0))
        if not math.isfinite(threshold) or abs(threshold) > THRESHOLD_LIMIT:
            raise ValueError("模型阈值超出可用范围。")
        if folder.name == BUILTIN and threshold < 0.000001:
            raise ValueError("ResNet18 良品模型的阈值必须大于零。")
        python = config.get("python", "")
        if not isinstance(python, str) or (python and not Path(python).is_absolute()):
            raise ValueError("python 请填写该模型环境中 python.exe 的绝对路径。")
        profile = cls(folder, name.strip(), version, kind, threshold, python, config)
        if kind == "onnx":
            profile.file("file", "model.onnx")
        else:
            profile.file("checkpoint", "trained.npz")
        return profile

    def file(self, key, default):
        name = self.settings.get(key, default)
        if (not isinstance(name, str) or not name or name in (".", "..")
                or any(char in name for char in ('/', '\\', ':', '*', '?', '"', '<', '>', '|'))
                or name.endswith((".", " "))):
            raise ValueError(f"{key} 应为模型目录中的单个文件名。")
        return self.folder / name
