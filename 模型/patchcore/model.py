"""将原项目的 PatchCore 推理接入检测工作台。"""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch


def load(model_dir, trained_file):
    """加载骨干网络和良品记忆库，返回检测需要的状态。"""
    checkpoint = trained_file if trained_file.is_file() else model_dir / "bottle_bank.npz"
    if not checkpoint.is_file():
        return None
    with np.load(checkpoint, allow_pickle=False) as arrays:
        bank = arrays["memory_bank"]
        count = int(arrays["count"].item())
    if bank.ndim != 2 or not bank.size or not np.isfinite(bank).all() or count < 3:
        raise ValueError("PatchCore 良品记忆库无效，请重新训练良品。")

    project = open_project(model_dir)
    return SimpleNamespace(
        project=project, network=open_network(project),
        bank=torch.from_numpy(bank).to(project.DEVICE), count=count,
    )


@torch.inference_mode()
def predict(model, bgr_image, threshold):
    """调用原项目的推理，返回异常分数和定位图。"""
    project = model.project
    rgb = Image.fromarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
    sample = project.image_transform(rgb).unsqueeze(0).to(project.DEVICE)
    scores, maps = project.predict(sample, model.network, model.bank)
    return float(scores[0]), overlay_on_input(bgr_image, maps[0], project.RESIZE)


@torch.inference_mode()
def train(model_dir, image_paths, output_file, progress):
    """用原项目的特征提取和采样方法重建良品记忆库。"""
    if len(image_paths) < 3:
        raise ValueError("请至少选三张同类良品图像。")
    project = open_project(model_dir)
    torch.manual_seed(0)
    network = open_network(project)
    features = []
    count = 0
    total = len(image_paths) + 1
    for images in project.image_batches(image_paths):
        features.append(project.patch_grid(images, network).flatten(0, 2).cpu())
        count += len(images)
        progress(count, total)
    full_bank = torch.cat(features)
    del features
    bank = project.greedy_coreset(full_bank)
    with output_file.open("wb") as stream:
        np.savez_compressed(stream, memory_bank=bank.cpu().numpy(), count=count)
    progress(total, total)


def open_project(model_dir):
    config = json.loads((model_dir / "配置.json").read_text(encoding="utf-8-sig"))
    folder = Path(config["project"])
    source = folder / "patchcore.py"
    if not source.is_file():
        raise ValueError(f"找不到 PatchCore 项目的推理源码 {source}。")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    spec = spec_from_file_location("inspection_patchcore_project", source)
    project = module_from_spec(spec)
    sys.modules[spec.name] = project
    spec.loader.exec_module(project)
    return project


def open_network(project):
    torch.set_num_threads(4)
    network = project.models.wide_resnet50_2(weights=None)
    weights = torch.load(project.WEIGHTS_PATH, map_location="cpu", weights_only=True)
    network.load_state_dict(weights)
    return network.eval().to(project.DEVICE)


def overlay_on_input(image, anomaly_map, resize):
    # 先把中心裁剪的异常图放回原来的位置，再按原图尺寸放大或缩小。
    height, width = anomaly_map.shape
    top, left = round((resize - height) / 2), round((resize - width) / 2)
    low, high = float(anomaly_map.min()), float(anomaly_map.max())
    aligned = np.zeros((resize, resize), dtype=np.float32)
    if high > low:
        aligned[top:top + height, left:left + width] = (anomaly_map - low) / (high - low)
    intensity = cv2.resize(aligned, (image.shape[1], image.shape[0]))
    palette = cv2.applyColorMap(np.round(255 * intensity).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = (0.72 * intensity ** 1.5)[..., None]
    return np.round(image * (1 - alpha) + palette * alpha).astype(np.uint8)
