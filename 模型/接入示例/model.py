"""接入一个输出单个异常分数的 TorchScript 模型。

把下面两条分隔线之间的提示词复制给 AI，填上项目路径或附上源码和权重。

================ 模型接入提示词开始 ================

请把我的模型代码转换成 Windows「工业异常检测与定位」工作台可直接使用的接入文件。

模型源码：[填写项目目录或附上文件]
推理权重：[填写文件路径，可留空以便先检查项目]
Python 环境：[填写 python.exe 路径，或请根据项目确认]
目标：[默认只接入检测，如需工作台训练请注明]

先读实际的训练和推理代码，找出加载模型、预处理、打分和定位的入口。复用原项目的
推理函数和参数，保留原有的 RGB/BGR、尺寸、裁剪、归一化和打分方式。检查权重、
记忆库、统计量或校准参数是否齐全。缺少推理文件时，指出缺项，给出在原训练脚本里
保存这些文件的方法，并标明接入还需要哪些输入。

生成一个可放进工作台「模型」目录的独立文件夹。提供其中完整的 model.py 和
配置.json，并写清权重和其他文件应该放在哪里。代码尽量短，调用现有模型代码。

model.py 按下面的接口编写。

- load(model_dir, trained_file) 负责加载一次，返回 predict 所需的模型和状态。
  model_dir 是模型文件夹的 Path。trained_file 是工作台训练缓存的预定路径，可能尚未
  存在。外部训练的模型可以按自己的权重位置加载。若支持工作台训练且还没有权重，
  load 可以返回 None，让界面显示待训练。
- predict(model, bgr_image, threshold) 接收 H×W×3 的 uint8 BGR 原图，返回
  (score, overlay)。score 是有限的浮点数，越大表示越异常。没有定位图时 overlay
  填 None。有定位图时，overlay 要是与原图同尺寸的 uint8 BGR 图像，裁剪区域的热图
  应映射回原图对应位置。工作台用 score >= threshold 判定 NG。
- 只有目标包含工作台训练时才写 train(model_dir, image_paths, output_file, progress)。
  把成果写入 output_file，并让 load 能从该文件恢复。需要进度时调用 progress(已完成数, 总数)。

配置.json 包含 name、kind（固定为 python）、version（例如 "1"）和数值 threshold。
另用 Python 环境时，python 填 python.exe 的绝对路径，该环境应能导入 numpy、cv2
及模型依赖。需要自定义训练缓存文件名时，可加 checkpoint，例如 "trained.pth"。
阈值按这个模型的验证结果填写。暂缺数据时，将默认值标为接入测试用的占位值。

最后列出接入步骤。放入模型文件夹 → 点「重载模型」→ 从下拉框选择 → 用同一张良品
和缺陷图对照原项目和工作台的分数与热图 → 用单独标注的样图调阈值。能运行时先做一
次加载和单图推理检查，并说明实际验证了哪些结果。

================ 模型接入提示词结束 ================
"""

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
