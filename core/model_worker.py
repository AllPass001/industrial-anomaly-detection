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
from workbench_dataset import normal_images


class Worker:
    def __init__(self, folder, data, scratch, demo, artifact=None, *, training=False):
        self.profile = ModelProfile.read(folder)
        self.scratch = scratch
        self.adapter = None
        self.state = None
        self.train_model = None
        self.notice = ""
        if self.profile.kind == "onnx":
            self.state = OnnxModel(self.profile)
            return

        project = self.profile.project
        entry = self.profile.file("entry", "model.py")
        module = ModuleType("inspection_user_model")
        module.__file__ = str(entry)
        sys.modules[module.__name__] = module
        sys.path.insert(0, str(project))
        exec(compile(entry.read_bytes(), str(entry), "exec"), module.__dict__)
        if not callable(getattr(module, "load", None)) or not callable(getattr(module, "predict", None)):
            raise ValueError(f"{entry.name} 应提供 load 和 predict 两个函数。")
        self.adapter = module
        self.train_model = getattr(module, "train", None)
        if training:
            return
        existing = artifact
        if artifact is not None:
            valid = artifact.is_dir() if self.profile.api == 2 else artifact.is_file()
            if not valid:
                raise ValueError(f"所选训练结果已移动或不存在：{artifact}")
        elif self.profile.api == 1:
            cache = scratch if demo else data / "模型缓存" / folder.name / self.profile.version
            existing = cache / self.profile.checkpoint
            if not demo and not existing.exists() and folder.name == BUILTIN and self.profile.version == "1":
                old = data / "良品模型.npz"
                if old.is_file():
                    existing = old
        try:
            self.state = module.load(project, existing)
            if artifact is not None and self.state is None:
                raise ValueError("所选训练结果未能加载。")
        except FileNotFoundError as error:
            if artifact is not None or self.profile.api != 2:
                raise
            self.notice = f"尚未载入默认权重，可选择已有成果或训练。{error}"
        except Exception:
            if artifact is not None or folder.name != BUILTIN or existing is None or not existing.is_file() or not callable(self.train_model):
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

    def train(self, dataset, output, notify):
        if not callable(self.train_model):
            raise ValueError("当前模型没有提供训练接口。")
        progress = lambda done, total: notify({"progress": [int(done), int(total)]})
        if self.profile.api == 2:
            self.train_model(self.profile.project, dataset, output, progress)
            if not any(path.is_file() for path in output.rglob("*")):
                raise ValueError("训练完成，但成果目录中没有文件。")
        else:
            self.train_model(self.profile.project, normal_images(dataset), output, progress)
            if not output.is_file():
                raise ValueError("训练没有生成权重文件。")
        trained = self.adapter.load(self.profile.project, output)
        if trained is None:
            raise ValueError("训练后的模型无法重新加载。")
        self.state = trained
        self.notice = ""
        return self.info()

    def predict(self, threshold):
        if self.state is None:
            raise ValueError("当前模型还未就绪。")
        image = np.load(self.scratch / "input.npy", allow_pickle=False)
        start = perf_counter()
        verdict = None
        if self.profile.api == 2:
            prediction = self.adapter.predict(self.state, image)
            if not isinstance(prediction, dict):
                raise ValueError("新版 predict 应返回字典，详见算法接入说明。")
            score, heat = prediction.get("score"), prediction.get("overlay")
            if self.profile.model_decides:
                verdict = prediction.get("verdict")
                if verdict not in ("OK", "NG"):
                    raise ValueError("算法自行判定时，请返回 verdict 为 OK 或 NG。")
                threshold = prediction.get("threshold")
            elif "verdict" in prediction or "threshold" in prediction:
                raise ValueError("如需使用算法自己的判定或阈值，请在配置中设置 decision 为 model。")
        elif self.adapter:
            score, heat = self.adapter.predict(self.state, image, threshold)
        else:
            score, heat = self.state.predict(image)
        elapsed_ms = (perf_counter() - start) * 1000
        if score is not None:
            score = finite_number(score, "分数")
        if threshold is not None:
            threshold = finite_number(threshold, "阈值")
        if verdict is None:
            if score is None:
                raise ValueError("按分数判定的算法必须返回 score。")
            verdict = "NG" if score >= threshold else "OK"
        if heat is not None:
            if not isinstance(heat, np.ndarray) or heat.shape != image.shape or heat.dtype != np.uint8:
                raise ValueError("定位图必须是与原图尺寸一致的 uint8 BGR 图像，或返回 None。")
            np.save(self.scratch / "heatmap.npy", heat, allow_pickle=False)
        return {"score": score, "threshold": threshold, "verdict": verdict,
                "heatmap": heat is not None, "elapsed_ms": elapsed_ms}


def finite_number(value, name):
    if np.asarray(value).ndim != 0 or not np.isfinite(float(value)):
        raise ValueError(f"模型返回的{name}必须是有限数值。")
    return float(value)


def serve(folder, data, scratch, demo, artifact=None):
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
                    worker = Worker(folder, data, scratch, demo, artifact, training=command["action"] == "train")
                if command["action"] == "info":
                    result = worker.info()
                elif command["action"] == "train":
                    result = worker.train(Path(command["dataset"]), Path(command["output"]), send)
                elif command["action"] == "predict":
                    result = worker.predict(command["threshold"])
                else:
                    raise ValueError("未知模型操作。")
                send({"result": result})
            except Exception as error:
                traceback.print_exc()
                send({"error": next(iter(str(error).splitlines()), type(error).__name__)})
