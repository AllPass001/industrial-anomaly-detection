"""接入一个输出单个异常分数的 TorchScript 模型。"""

import cv2
import torch


def load(model_dir, trained_file):
    """加载模型一次，返回的对象会在每次检测时交给 predict。"""
    with (model_dir / "model.pt").open("rb") as weights:
        return torch.jit.load(weights, map_location="cpu").eval()


@torch.inference_mode()
def predict(model, bgr_image, threshold):
    # 相机和图片使用 BGR 排列。示例模型使用 RGB、224×224 和 0–1 输入。
    resized = cv2.resize(bgr_image, (224, 224))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    score = model(tensor).item()
    # 第二项可以换成与原图等大的 BGR 定位图。
    return score, None
