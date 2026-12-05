"""Read model descriptions shared by the UI and the inference process."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


BUILTIN = "resnet18"
MANIFEST = "配置.json"
PROJECT_LINK = "项目位置.json"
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
    project: Path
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

    @property
    def api(self):
        return self.settings.get("api_version", 1)

    @property
    def model_decides(self):
        return self.settings.get("decision") == "model"

    @classmethod
    def read(cls, folder: Path):
        project = folder
        if not (folder / MANIFEST).is_file() and (folder / PROJECT_LINK).is_file():
            project = Path(json.loads((folder / PROJECT_LINK).read_text(encoding="utf-8"))["project"])
        config = json.loads((project / MANIFEST).read_text(encoding="utf-8-sig"))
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
        api = config.get("api_version", 1)
        if type(api) is not int or api not in (1, 2) or (api == 2 and kind != "python"):
            raise ValueError("Python 接口版本 api_version 可以是 1 或 2。")
        decision = config.get("decision", "score")
        if decision not in ("score", "model") or (decision == "model" and api != 2):
            raise ValueError('算法返回判定时，请使用 api_version 2 并设置 decision 为 model。')
        threshold = float(config.get("threshold", 1.0))
        if not math.isfinite(threshold) or abs(threshold) > THRESHOLD_LIMIT:
            raise ValueError("模型阈值超出可用范围。")
        if folder.name == BUILTIN and threshold < 0.000001:
            raise ValueError("ResNet18 良品模型的阈值必须大于零。")
        python = config.get("python", "")
        if not isinstance(python, str) or (python and not Path(python).is_absolute()):
            raise ValueError("python 请填写该模型环境中 python.exe 的绝对路径。")
        profile = cls(folder, project, name.strip(), version, kind, threshold, python, config)
        if kind == "onnx":
            profile.file("file", "model.onnx")
        else:
            if profile.file("entry", "model.py").suffix.lower() != ".py":
                raise ValueError("entry 应为项目目录中的 Python 接入文件。")
            if api == 1:
                profile.file("checkpoint", "trained.npz")
        return profile

    def file(self, key, default):
        name = self.settings.get(key, default)
        if (not isinstance(name, str) or not name or name in (".", "..")
                or any(char in name for char in ('/', '\\', ':', '*', '?', '"', '<', '>', '|'))
                or name.endswith((".", " "))):
            raise ValueError(f"{key} 应为模型目录中的单个文件名。")
        return self.project / name
