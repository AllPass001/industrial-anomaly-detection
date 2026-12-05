"""接入一个输出单个异常分数的 TorchScript 模型。

把两条分隔线之间的提示词复制给 AI，再填写你的实际项目和训练目标。

================ 模型接入提示词开始 ================

请给我的 PyCharm 算法项目写一个「工业异常检测与定位」工作台的接入文件。

模型源码：[填写项目目录或附上文件]
已有成果：[权重、记忆库或校准参数所在目录，尚未训练可留空]
Python 环境：[填写 python.exe 路径，或请根据项目确认]
目标：[只预测 / 在工作台训练并预测]
数据集：[根目录和类别说明，可附原项目的数据加载代码]

先读实际的训练和推理代码，找出加载模型、预处理、打分和定位的入口。复用原项目的
推理函数和参数，保留原有的 RGB/BGR、尺寸、裁剪、归一化和打分方式。检查权重、
记忆库、统计量或校准参数是否齐全。缺少推理文件时，指出缺项，给出在原训练脚本里
保存这些文件的方法，并标明接入还需要哪些输入。

在我的原项目旁提供完整的 配置.json 和一个简短的 工作台接入.py，复用现有函数。
这样在 PyCharm 修改原算法、保存并在平台点「重载模型」就能复测。配置设置
kind="python"、api_version=2、entry="工作台接入.py"，再填写 name、version。
如需单独的环境，python 填 python.exe 绝对路径，该环境需要 numpy、cv2 和模型依赖。

使用第二版接口，具体契约在「模型/算法接入说明.md」。

- load(project_dir, result_dir) 加载一次，返回预测所需状态。result_dir 是选择的成果
  目录 Path，默认选项下是 None。尚无默认权重时可返回 None，保留训练和载入入口。
- predict(state, bgr_image) 接收原分辨率 H×W×3 uint8 BGR 图像，返回字典。按异常
  分数判定时返回 score，配置 threshold，规则为 score >= threshold 判 NG。若算法已有
  判定逻辑，配置 decision="model"，返回 verdict（OK 或 NG），按实际情况附 score 和
  threshold。定位图可用 overlay 返回，与原图同尺寸、同坐标的 uint8 BGR 图；可省略。
- 需要工作台训练时加 train(project_dir, dataset_dir, result_dir, progress)。前两项是
  项目和数据集根目录 Path。让原算法读取自己的划分、标签、掩膜或其他输入。只用训练
  划分拟合，按原方法使用验证集。将全部推理成果写入平台分配的 result_dir；成果可以
  有多个文件。需要时调用 progress(已完成数, 总数)。在配置 data_hint 写清数据要求。

说明「连接 Python 项目」应选择哪份配置、训练时选哪层目录、外部成果如何载入。
用相同图片对照工作台与原项目的判定、分数以及有无定位图。阈值按模型验证结果填写；
如果仅用占位阈值跑通接口，请标明。如果没有实际测试，请列出还需验证的步骤。

================ 模型接入提示词结束 ================
"""

import cv2
import torch


def load(project_dir, result_dir):
    """可以选一个含 model.pt 的成果目录，也可以把它放在项目旁。"""
    path = (result_dir or project_dir) / "model.pt"
    if not path.is_file():
        return None
    with path.open("rb") as weights:
        return torch.jit.load(weights, map_location="cpu").eval()


@torch.inference_mode()
def predict(model, bgr_image):
    # 相机和图片使用 BGR 排列。示例模型使用 RGB、224×224 和 0–1 输入。
    resized = cv2.resize(bgr_image, (224, 224))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    score = model(tensor).item()
    return {"score": score}
