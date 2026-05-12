# 模块放置与修改指南

这份文档是给第一次接触本项目的同学看的。你可以把当前项目当作 baseline：先理解每个模块放在哪里、负责什么，再在对应位置增加或替换自己的模块。

最简单的记法：

```text
main.py              图形界面、按钮、页面跳转、用户交互
face_app/config.py   全局配置：类别、颜色、默认模型、资源路径、字体
face_app/inference.py 推理流程：加载模型、检测人脸、预测情绪、画框标注
face_app/training.py  训练流程：读数据集、建模型、训练、保存结果
face_app/utils.py     通用小工具：图像格式转换、softmax、文字标签等
face_app/plots.py     训练曲线数据容器
assets/               外部资源，例如 OpenCV 人脸检测器 XML
output/               训练或测试产生的结果文件
```

## 1. 项目整体结构

```text
face/
  main.py
  requirements.txt
  ENVIRONMENT_SETUP.md
  MODULE_GUIDE.md
  test.jpg
  tmp_test_confusion.png

  face_app/
    __init__.py
    config.py
    inference.py
    training.py
    utils.py
    plots.py

  assets/
    haarcascade_frontalface_default.xml

  output/
    best_model.pt
    last_model.pt
    best_model.onnx
    metadata.json
    history.json
    summary.json
    training_curves.png
    confusion_matrix.png
```

说明：

- `main.py` 是程序入口，运行 `python main.py` 会打开 Tkinter 图形界面。
- `face_app/` 是核心代码目录，学生新增 Python 模块时，通常也放在这里。
- `assets/` 放项目运行需要的固定资源，不是训练结果。
- `output/` 放训练后自动生成的模型、曲线、混淆矩阵、日志等文件。
- `.venv/`、`.idea/`、`__pycache__/` 是环境或编辑器自动生成目录，通常不要改。

## 2. 程序运行流程

程序大致按下面的路线运行：

```text
python main.py
  -> main()
  -> 解析命令行参数
  -> 如果有默认模型，创建 EmotionAnalyzer
  -> 创建 Tkinter 主窗口 EmotionWorkbenchApp
  -> 创建三个页面：
       InferencePage  推理部署
       TrainPage      训练
       TestPage       推理测试
```

三个页面都在 `main.py` 里。真正的算法逻辑不建议直接堆在页面里，而是放到 `face_app/` 下面对应模块中。

## 3. main.py：界面入口和页面组织

位置：`main.py`

主要职责：

- 创建图形界面。
- 管理三个页面：推理部署、训练、推理测试。
- 响应按钮点击。
- 调用 `face_app.inference` 和 `face_app.training` 中的核心逻辑。

主要类和函数：

| 名称 | 作用 | 常见修改场景 |
| --- | --- | --- |
| `RealtimeLineChart` | Tkinter Canvas 训练曲线 | 想改训练曲线显示方式 |
| `ScrollableFrame` | 可滚动区域 | 页面内容太多需要滚动时复用 |
| `InferencePage` | 推理部署页面 | 改图片推理、摄像头推理、批量推理、结果展示 |
| `TrainPage` | 训练页面 | 改训练参数输入、模型选择、训练进度展示 |
| `TestPage` | 推理测试页面 | 改测试集评估、准确率、混淆矩阵 |
| `EmotionWorkbenchApp` | 主窗口和导航 | 新增页面、改窗口标题、改整体样式 |
| `main()` | 程序入口 | 改启动逻辑、命令行参数、自测逻辑 |

如果你要改界面文字、按钮、布局，优先找各页面的 `_build()` 方法：

```text
InferencePage._build()  推理页面布局
TrainPage._build()      训练页面布局
TestPage._build()       测试页面布局
EmotionWorkbenchApp._build() 主窗口、顶部导航、Notebook 页面
```

如果你要改按钮点击后的行为，找按钮绑定的 `command` 对应函数。例如：

```text
打开图片按钮 -> InferencePage.open_image()
批量推理按钮 -> InferencePage.run_folder_batch()
打开摄像头按钮 -> InferencePage.start_camera()
开始训练按钮 -> TrainPage.start_training()
扫描数据集按钮 -> TrainPage.scan_dataset()
开始测试按钮 -> TestPage.run_test()
```

## 4. face_app/config.py：全局配置

位置：`face_app/config.py`

主要职责：

- 定义情绪类别。
- 定义每个情绪类别的中文名称、颜色、描述。
- 定义界面颜色。
- 定义默认模型名。
- 处理资源路径和字体路径。

重点变量和函数：

| 名称 | 作用 |
| --- | --- |
| `EMOTION_LABELS` | 项目支持的情绪类别列表 |
| `EMOTION_META` | 每个类别的中文名、颜色、描述 |
| `APP_BG`、`PANEL_BG`、`ACCENT` 等 | 界面颜色 |
| `DEFAULT_MODEL_NAME` | 默认查找的模型文件名 |
| `app_root()` | 获取项目根目录 |
| `resource_path()` | 获取资源文件路径，打包后也能用 |
| `default_model_candidates()` | 程序启动时自动查找默认模型的位置 |
| `get_annotation_font_candidates()` | 标注图片时优先使用的中文字体 |

常见修改：

- 想增加、删除、重命名情绪类别：改 `EMOTION_LABELS`，同时改 `EMOTION_META`。
- 想改标注框颜色：改 `EMOTION_META` 中每类的 `color`。
- 想改默认模型文件名：改 `DEFAULT_MODEL_NAME`。
- 想改软件整体颜色：改 `APP_BG`、`PANEL_BG`、`CARD_BG`、`ACCENT` 等变量。

注意：如果修改中文文字，请确认文件用 UTF-8 编码保存。

## 5. face_app/inference.py：推理和人脸检测

位置：`face_app/inference.py`

主要职责：

- 加载 ONNX 或 PyTorch 模型。
- 对输入图像做人脸检测。
- 裁剪人脸区域并做预处理。
- 输出情绪类别、概率、valence、arousal。
- 在图片上画人脸框和结果文字。

主要类和函数：

| 名称 | 作用 | 常见修改场景 |
| --- | --- | --- |
| `get_face_cascade_path()` | 找到 OpenCV 人脸检测器 XML | 换检测器资源路径 |
| `FaceAnalysis` | 单张人脸的预测结果数据结构 | 想给每张脸增加字段 |
| `EmotionRecognizer` | ONNX 模型推理器 | 改 ONNX 输入尺寸、预处理、输出解析 |
| `PTEmotionRecognizer` | PyTorch `.pt/.pth` 模型推理器 | 改 PyTorch checkpoint 加载方式 |
| `FaceDetector` | Haar Cascade 人脸检测 | 改人脸检测参数或换检测算法 |
| `EmotionAnalyzer` | 总控：检测人脸 + 情绪预测 + 画标注 | 推理主流程改这里 |

推理流程：

```text
图片或摄像头帧
  -> EmotionAnalyzer.analyze()
  -> FaceDetector.detect()
  -> 裁剪每个人脸区域
  -> EmotionRecognizer.predict() 或 PTEmotionRecognizer.predict()
  -> 返回 List[FaceAnalysis]
  -> EmotionAnalyzer.draw_annotations() 画框和文字
```

常见修改：

- 想换人脸检测算法：改 `FaceDetector`，保持 `detect()` 返回 `(x1, y1, x2, y2)` 列表即可。
- 想改人脸框扩展比例：改 `EmotionAnalyzer._expand_bbox()` 的 `padding_ratio`。
- 想改模型预处理：改 `EmotionRecognizer.preprocess()` 或 `PTEmotionRecognizer.preprocess()`。
- 想改 ONNX 输出解释方式：改 `EmotionRecognizer.predict()`。
- 想改图片上的标注样式：改 `EmotionAnalyzer.draw_annotations()`。

## 6. face_app/training.py：训练流程

位置：`face_app/training.py`

主要职责：

- 扫描数据集目录。
- 识别类别名称和训练/验证/测试划分。
- 构建 PyTorch 数据集。
- 创建模型、优化器、学习率调度器。
- 执行训练循环。
- 保存模型、训练曲线、混淆矩阵、metadata。

主要数据结构：

| 名称 | 作用 |
| --- | --- |
| `DatasetRecord` | 一张图片的路径、类别、划分信息 |
| `DatasetSummary` | 数据集扫描后的统计结果 |
| `TrainConfig` | 训练参数配置 |
| `EpochMetrics` | 每一轮训练指标 |
| `TrainingResult` | 训练结束后生成的结果路径 |

主要函数和类：

| 名称 | 作用 | 常见修改场景 |
| --- | --- | --- |
| `normalize_label()` | 把文件夹名映射成标准类别 | 数据集类别名不一样时改这里 |
| `_scan_dataset_records()` | 遍历数据集图片 | 改支持的数据集结构 |
| `discover_dataset()` | 统计数据集信息 | 改数据集预览逻辑 |
| `EmotionFolderDataset` | PyTorch Dataset | 改数据增强、图片读取方式 |
| `LightweightEmotionCNN` | baseline 小 CNN | 改 baseline 网络结构 |
| `build_model()` | 根据名字创建模型 | 新增模型骨干必须改这里 |
| `build_optimizer()` | 创建优化器 | 新增优化器改这里 |
| `build_scheduler()` | 创建学习率调度器 | 新增调度策略改这里 |
| `split_records()` | 划分训练集和验证集 | 改训练/验证切分规则 |
| `TrainingController` | 后台线程训练控制 | 改 GUI 训练事件通信 |
| `run_training()` | 完整训练主循环 | 改训练策略、保存逻辑、导出逻辑 |

训练流程：

```text
TrainPage.start_training()
  -> 读取界面参数，生成 TrainConfig
  -> TrainingController.start()
  -> 后台线程调用 run_training()
  -> discover_dataset()
  -> split_records()
  -> EmotionFolderDataset + DataLoader
  -> build_model()
  -> 训练每个 epoch
  -> 保存 best_model.pt、last_model.pt
  -> 尝试导出 best_model.onnx
  -> 保存 metadata.json、summary.json、history.json、训练曲线、混淆矩阵
```

常见修改：

- 想增加新的模型结构：在 `build_model()` 里加分支，同时在 `main.py` 的 `TrainPage._build()` 模型下拉框里加名字。
- 想增加数据增强：改 `EmotionFolderDataset._build_transform()`。
- 想支持更多图片格式：改 `IMAGE_SUFFIXES`。
- 想支持新的类别文件夹名称：改 `FER_ALIASES` 或 `normalize_label()`。
- 想改保存文件：看 `run_training()` 里的 `best_checkpoint`、`last_checkpoint`、`onnx_export_path`、`metadata_path` 等路径。

## 7. face_app/utils.py：通用工具函数

位置：`face_app/utils.py`

主要职责：

- 图像格式转换。
- 数值工具。
- 字体加载。
- 图片缩放。
- valence/arousal 文字解释。
- 文件列表工具。

主要函数：

| 名称 | 作用 |
| --- | --- |
| `softmax()` | 把 logits 转成概率 |
| `clamp()` | 限制数值范围，默认限制在 `[-1, 1]` |
| `pil_from_bgr()` | OpenCV BGR 图像转 PIL 图像 |
| `bgr_from_pil()` | PIL 图像转 OpenCV BGR 图像 |
| `fit_image_for_canvas()` | 保持比例缩放图片以适配 Canvas |
| `valence_label()` | valence 数值转文字解释 |
| `arousal_label()` | arousal 数值转文字解释 |
| `get_ui_font()` | 获取界面字体 |
| `get_annotation_font()` | 获取图片标注字体 |
| `list_files()` | 递归列出指定后缀文件 |

常见修改：

- 想改 valence/arousal 的文字解释：改 `valence_label()` 和 `arousal_label()`。
- 想改图片显示缩放规则：改 `fit_image_for_canvas()`。
- 想统一更换界面字体：改 `get_ui_font()`。
- 想改图片标注字体：改 `get_annotation_font()` 或 `config.py` 的字体候选列表。

## 8. face_app/plots.py：训练曲线数据

位置：`face_app/plots.py`

主要职责：

- 保存训练过程中的 loss、accuracy、learning rate 序列。
- 给 `main.py` 里的 `RealtimeLineChart` 提供实时曲线数据。

当前只有一个类：

| 名称 | 作用 |
| --- | --- |
| `LiveMetricSeries` | 保存每个 epoch 的 `train_loss`、`val_loss`、`train_acc`、`val_acc`、`lr` |

常见修改：

- 想新增训练指标，例如 F1、precision、recall：先在 `EpochMetrics` 中增加字段，再在 `LiveMetricSeries` 增加列表，最后修改 `TrainPage._refresh_live_charts()` 的显示。

## 9. assets/：固定资源

位置：`assets/`

当前文件：

```text
assets/haarcascade_frontalface_default.xml
```

这是 OpenCV Haar Cascade 人脸检测器文件。`face_app/inference.py` 的 `get_face_cascade_path()` 会优先从这里读取。

常见修改：

- 如果要换成其他 Haar 检测器，可以替换 XML 文件，并确认路径仍然正确。
- 如果要换成 MTCNN、YOLO、MediaPipe 等检测器，通常不只改 `assets/`，还需要改 `FaceDetector`。

## 10. output/：训练输出文件

位置：`output/`

这些文件通常由训练自动生成，不建议手动改，除非你明确知道自己在做什么。

| 文件 | 作用 |
| --- | --- |
| `best_model.pt` | 验证集表现最好的 PyTorch 权重 |
| `last_model.pt` | 最后一轮或停止时保存的 PyTorch 权重 |
| `best_model.onnx` | 导出的 ONNX 模型，用于更方便推理部署 |
| `metadata.json` | 模型类别、输入尺寸、模型名等信息 |
| `history.json` | 每轮训练指标 |
| `summary.json` | 训练总结 |
| `training_curves.png` | loss 和 accuracy 曲线 |
| `confusion_matrix.png` | 验证集混淆矩阵 |

重要：`metadata.json` 对推理很关键。ONNX 推理会读取它来知道类别顺序和输入尺寸。如果你移动 `best_model.onnx`，最好把同目录下的 `metadata.json` 一起带上。

## 11. 常见任务应该改哪里

| 我想做什么 | 优先修改位置 |
| --- | --- |
| 改界面标题、按钮文字、布局 | `main.py` 对应页面的 `_build()` |
| 增加一个新页面 | `main.py` 的 `EmotionWorkbenchApp._build()` |
| 改情绪类别、中文名、颜色 | `face_app/config.py` |
| 换默认模型 | `face_app/config.py` 的 `DEFAULT_MODEL_NAME` 或 `default_model_candidates()` |
| 换人脸检测算法 | `face_app/inference.py` 的 `FaceDetector` |
| 改推理预处理 | `face_app/inference.py` 的 `preprocess()` |
| 改模型输出解析 | `face_app/inference.py` 的 `predict()` |
| 改图片标注框和文字 | `face_app/inference.py` 的 `draw_annotations()` |
| 增加训练模型骨干 | `face_app/training.py` 的 `build_model()`，再改 `main.py` 下拉框 |
| 改数据增强 | `face_app/training.py` 的 `EmotionFolderDataset._build_transform()` |
| 支持新的数据集目录命名 | `face_app/training.py` 的 `FER_ALIASES`、`FER_NUMERIC_LABELS`、`normalize_label()` |
| 改优化器或学习率策略 | `face_app/training.py` 的 `build_optimizer()`、`build_scheduler()` |
| 改测试指标 | `main.py` 的 `TestPage.run_test()` |
| 改训练曲线显示 | `face_app/plots.py` 和 `main.py` 的 `TrainPage._refresh_live_charts()` |

## 12. 新增模块的推荐方式

如果你要新增自己的算法或功能，推荐这样放：

```text
face_app/
  my_detector.py      新的人脸检测模块
  my_model.py         新的模型结构
  my_metrics.py       新的评估指标
  my_dataset.py       新的数据集读取方式
```

然后在需要使用的地方导入：

```python
from face_app.my_detector import MyDetector
```

推荐原则：

- 界面代码放 `main.py`。
- 算法代码放 `face_app/` 新模块。
- 全局常量放 `config.py`。
- 多个文件都会用的小工具放 `utils.py`。
- 不要把大量训练或推理逻辑直接写进按钮函数里。

## 13. 新手修改前检查清单

修改前先回答这几个问题：

1. 我改的是界面，还是算法？
2. 我改的是训练，还是推理？
3. 我新增的是全局配置，还是某个页面专用逻辑？
4. 我的模型类别顺序是否和 `metadata.json`、`EMOTION_LABELS` 一致？
5. 我的训练输出文件是否和测试/推理页面使用的模型路径一致？

推荐修改流程：

```text
1. 先运行原始 baseline，确认能打开界面。
2. 一次只改一个小功能。
3. 改完后运行 python main.py。
4. 如果改训练，先用少量 epoch 验证流程能跑通。
5. 如果改推理，先用 test.jpg 或一张简单图片验证结果。
6. 确认没问题后，再做更大的实验。
```

## 14. 数据集目录要求

项目支持按文件夹组织的表情数据集。推荐结构：

```text
dataset/
  train/
    Anger/
    Disgust/
    Fear/
    Happiness/
    Sadness/
    Surprise/
    Neutral/
  val/
    Anger/
    Disgust/
    Fear/
    Happiness/
    Sadness/
    Surprise/
    Neutral/
```

如果没有 `train/` 和 `val/`，项目会根据 `TrainConfig.val_ratio` 自动切分。

支持的图片格式在 `face_app/training.py` 的 `IMAGE_SUFFIXES` 中定义：

```text
.jpg, .jpeg, .png, .bmp, .webp
```

## 15. 一个完整改动示例：新增模型骨干

假设你要新增一个模型名 `my_cnn`：

1. 在 `face_app/training.py` 中定义模型类，例如 `class MyCNN(nn.Module)`。
2. 在 `build_model()` 中增加：

```python
if model_name == "my_cnn":
    return MyCNN(num_classes)
```

3. 在 `main.py` 的 `TrainPage._build()` 中，把模型下拉框加上 `"my_cnn"`。
4. 运行程序，在训练页面选择 `my_cnn`。
5. 训练完成后，用测试页面选择生成的 `.pt` 或 `.onnx` 文件做评估。

这样做的好处是：训练页面、保存逻辑、测试逻辑都能继续复用 baseline。

