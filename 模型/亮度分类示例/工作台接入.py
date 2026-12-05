"""把同目录下的 brightness.py 接到工作台。"""

import json

import brightness


def load(project_dir, result_dir):
    path = (result_dir or project_dir) / "parameters.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def train(project_dir, dataset_dir, result_dir, progress):
    parameters = brightness.fit(dataset_dir / "train", progress)
    (result_dir / "parameters.json").write_text(json.dumps(parameters), encoding="utf-8")


def predict(model, bgr_image):
    score, verdict = brightness.classify(model, bgr_image)
    return {"verdict": verdict, "score": score, "threshold": 0.0}
