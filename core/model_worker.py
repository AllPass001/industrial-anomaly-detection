"""Load, train and run a model in its own Python environment."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback
from types import ModuleType

import cv2
import numpy as np

from model_profiles import BUILTIN, ModelProfile
from onnx_model import OnnxModel


class Worker:
    def __init__(self, folder, data, scratch, demo):
        self.profile = ModelProfile.read(folder)
        self.scratch = scratch
        self.adapter = None
        self.state = None
        self.train_model = None
        self.notice = ""
        if self.profile.kind == "onnx":
            self.state = OnnxModel(self.profile)
            return

        entry = folder / "model.py"
        module = ModuleType("inspection_user_model")
        module.__file__ = str(entry)
        sys.modules[module.__name__] = module
        sys.path.insert(0, str(folder))
        exec(compile(entry.read_bytes(), str(entry), "exec"), module.__dict__)
        if not callable(getattr(module, "load", None)) or not callable(getattr(module, "predict", None)):
            raise ValueError("model.py 应提供 load 和 predict 两个函数。")
        self.adapter = module
        self.train_model = getattr(module, "train", None)
        cache = scratch if demo else data / "模型缓存" / folder.name / self.profile.version
        self.checkpoint = cache / self.profile.checkpoint
        existing = self.checkpoint
        if not demo and not existing.exists() and folder.name == BUILTIN and self.profile.version == "1":
            old = data / "良品模型.npz"
            if old.is_file():
                existing = old
        try:
            self.state = module.load(folder, existing)
        except Exception:
            if folder.name != BUILTIN or not existing.is_file() or not callable(self.train_model):
                raise
            traceback.print_exc()
            self.notice = "已保存的良品模型无法读取，可以重新训练良品。"

    def info(self):
        count = getattr(self.state, "count", None)
        return {
            "ready": self.state is not None,
            "can_train": callable(self.train_model),
            "count": count if type(count) is int else None,
            "notice": self.notice,
        }

    def train(self, notify):
        if not callable(self.train_model):
            raise ValueError("当前模型没有提供训练接口。")
        sources = json.loads((self.scratch / "training.json").read_text(encoding="utf-8"))
        temporary = self.scratch / ("new-" + self.checkpoint.name)
        temporary.unlink(missing_ok=True)
        self.train_model(
            self.profile.folder, [Path(file) for file in sources], temporary,
            lambda done, total: notify({"progress": [int(done), int(total)]}),
        )
        if not temporary.is_file():
            raise ValueError("训练没有生成模型权重文件。")
        trained = self.adapter.load(self.profile.folder, temporary)
        if trained is None:
            raise ValueError("训练后的模型无法重新加载。")
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary.replace(self.checkpoint)
        self.state = trained
        self.notice = ""
        return self.info()

    def predict(self, threshold):
        if self.state is None:
            raise ValueError("当前模型还未就绪。")
        image = np.load(self.scratch / "input.npy", allow_pickle=False)
        start = perf_counter()
        if self.adapter:
            score, heat = self.adapter.predict(self.state, image, threshold)
        else:
            score, heat = self.state.predict(image)
        elapsed_ms = (perf_counter() - start) * 1000
        if np.asarray(score).ndim != 0 or not np.isfinite(float(score)):
            raise ValueError("模型应返回一个有限的异常分数。")
        if heat is not None:
            if not isinstance(heat, np.ndarray) or heat.shape != image.shape or heat.dtype != np.uint8:
                raise ValueError("定位图必须是与原图尺寸一致的 uint8 BGR 图像，或返回 None。")
            np.save(self.scratch / "heatmap.npy", heat, allow_pickle=False)
        return {"score": float(score), "heatmap": heat is not None, "elapsed_ms": elapsed_ms}


def serve(folder, data, scratch, demo):
    cv2.setNumThreads(4)
    protocol = sys.stdout

    def send(message):
        print(json.dumps(message, ensure_ascii=False), file=protocol, flush=True)

    with redirect_stdout(sys.stderr):
        worker = None
        for request in sys.stdin:
            try:
                command = json.loads(request)
                if worker is None:
                    worker = Worker(folder, data, scratch, demo)
                if command["action"] == "info":
                    result = worker.info()
                elif command["action"] == "train":
                    result = worker.train(send)
                elif command["action"] == "predict":
                    result = worker.predict(command["threshold"])
                else:
                    raise ValueError("未知模型操作。")
                send({"result": result})
            except Exception as error:
                traceback.print_exc()
                send({"error": next(iter(str(error).splitlines()), type(error).__name__)})
