# 工业异常检测与定位

在 Windows 上运行的图像检测工作台。可以从摄像头抓拍、导入单张图片或检测整个文件夹。检测结果包含异常分数、OK/NG 判定及定位图，批次内可以逐张查看，历史记录可以导出为 CSV。

## 启动

在原电脑上双击 `启动工业异常检测.exe`。它使用 `D:\anaconda\python.exe`，并从同目录下的 `模型` 读取模型。首次使用可以点「运行示例」，查看一张正常件和两张缺陷样图的检测结果。

在其他 Windows 电脑上，也可以在仓库根目录直接运行源码。需要 Python 3.10 或更新版本。

```powershell
python -m pip install -r requirements.txt
python -B .\core
```

良品样本、训练缓存、检测记录和日志写入本机的 `数据`。摄像头连好后，在工作台刷新设备列表，选中设备并开启相机。

## 模型接入

完整 ONNX 可以在界面点「导入 ONNX」，按导出时的设置填写输入宽高和 RGB 预处理。工作台接收单个异常分数、二维异常图，或同时接收两者。

Python 模型放在 `模型` 的独立子目录。每个模型有一份 `配置.json` 和一个 `model.py`。工作台通过 `load()` 加载模型，通过 `predict()` 获取异常分数和可选的定位图。希望用界面里的良品图训练时，可以实现 `train()`。

- `模型/resnet18` 随附用于建立良品参考库的 ResNet18 特征提取器。用自己的工件时可先选择良品目录，再点「训练良品」。
- `模型/接入示例` 是 TorchScript 接入模板。把 `配置.json.示例` 改名为 `配置.json`，填好 Python 环境，并把 `model.pt` 放在同一目录。
- `模型/patchcore` 是 PatchCore 接入模板，附带 Bottle 记忆库。把 `配置.json.示例` 改名为 `配置.json`，填写已有 PatchCore 项目目录和含 PyTorch 的 Python 环境。项目目录应包含 `patchcore.py`，以及该脚本配置的 Wide ResNet50-2 权重。

模型准备好后点「重载模型」，再从下拉框选择。每个模型版本可单独设置判定阈值。用留出的良品和缺陷图确定阈值，再对照历史记录比较模型版本。

## 源码和打包

`core/window.py` 是工作台界面和检测流程，`core/model_session.py` 负责调度模型进程，`core/history.py` 管理检测记录。`Launcher.cs` 把打包好的 Python 代码载入 Windows 启动器。

在仓库根目录运行 `build-launcher.ps1` 可重新生成启动器。脚本使用系统自带的 .NET Framework C# 编译器。将启动器迁移到其他 Python 路径时，可在重新打包前修改 `Launcher.cs` 中的解释器路径。
