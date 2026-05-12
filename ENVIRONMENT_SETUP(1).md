# 项目软件与库安装说明

本文档用于说明本项目运行、训练和测试所需的软件、Python 环境和第三方库。项目建议使用 **Python 3.10**，开发工具使用 **PyCharm**。

## 1. 需要安装的软件

| 软件 | 建议版本 | 说明 |
| --- | --- | --- |
| Python | 3.10.x | 项目指定使用 Python 3.10 |
| PyCharm | Community 或 Professional | 用于打开、运行和调试项目 |
| pip | 随 Python 安装 | 用于安装第三方库 |
| Windows | Windows 10/11 | 项目使用 Tkinter 图形界面，适合在 Windows 上运行 |

说明：Tkinter 一般随 Python 官方安装包自带，不需要单独安装。安装 Python 时建议勾选 `Add python.exe to PATH`。

## 2. 项目主要依赖库

本项目是一个基于图像的人脸表情识别项目，主要依赖以下库：

| 库名 | 作用 |
| --- | --- |
| opencv-python | 读取图片、摄像头、人脸检测、图像处理 |
| numpy | 数组计算和图像数据处理 |
| pillow | 图像读取、显示、绘制中文标注 |
| torch | 深度学习模型训练与推理 |
| torchvision | 图像数据增强、预训练模型结构 |
| scikit-learn | 准确率、混淆矩阵等模型评估 |
| matplotlib | 绘制训练曲线和混淆矩阵 |
| onnxruntime | 运行 ONNX 格式模型 |
| onnx | 导出 ONNX 模型时使用 |

## 3. 使用 PyCharm 创建项目环境

### 3.1 打开项目

1. 打开 PyCharm。
2. 选择 `Open`。
3. 选择项目目录，例如：

```text
C:\Users\Administrator\Desktop\assets\face
```

4. 等待 PyCharm 加载项目文件。

### 3.2 配置 Python 3.10 解释器

1. 在 PyCharm 中打开 `File` -> `Settings`。
2. 进入 `Project: face` -> `Python Interpreter`。
3. 点击右侧齿轮或 `Add Interpreter`。
4. 选择 `Add Local Interpreter`。
5. 选择 `Virtualenv Environment`。
6. Base interpreter 选择 Python 3.10，例如：

```text
C:\Users\Administrator\AppData\Local\Programs\Python\Python310\python.exe
```

7. 虚拟环境目录建议设为：

```text
C:\Users\Administrator\Desktop\assets\face\.venv
```

8. 点击 `OK` 创建环境。

## 4. 使用命令行创建虚拟环境

如果不通过 PyCharm 创建，也可以使用命令行手动创建。

先进入项目目录：

```powershell
cd C:\Users\Administrator\Desktop\assets\face
```

创建 Python 3.10 虚拟环境：

```powershell
py -3.10 -m venv .venv
```

激活虚拟环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

如果 PowerShell 不允许激活脚本，可以改用 CMD：

```cmd
cd C:\Users\Administrator\Desktop\assets\face
.venv\Scripts\activate.bat
```

也可以在 PowerShell 中执行下面命令后重新激活：

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## 5. 安装依赖库

激活虚拟环境后，先升级 pip：

```powershell
python -m pip install --upgrade pip
```

安装 PyTorch CPU 版本：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

安装项目其他依赖：

```powershell
pip install opencv-python numpy pillow scikit-learn matplotlib onnxruntime onnx
```

说明：当前项目训练代码默认使用 CPU 运行。如果后续需要 GPU 训练，需要根据电脑显卡和 CUDA 版本重新安装对应的 PyTorch GPU 版本。

## 6. 验证环境是否安装成功

在虚拟环境中执行：

```powershell
python -c "import cv2, numpy, PIL, torch, torchvision, sklearn, matplotlib, onnxruntime; print('环境安装成功')"
```

如果输出：

```text
环境安装成功
```

说明主要依赖库已经安装完成。

## 7. 运行项目

进入项目目录：

```powershell
cd C:\Users\Administrator\Desktop\assets\face
```

运行主程序：

```powershell
python main.py
```

也可以在 PyCharm 中运行：

1. 打开 `main.py`。
2. 右键文件空白处。
3. 选择 `Run 'main'`。

## 8. 数据集准备说明

项目支持按文件夹组织的表情数据集。建议目录结构如下：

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

如果数据集没有提前划分 `train` 和 `val`，项目会自动按照配置比例划分训练集和验证集。

项目支持的图片格式包括：

```text
.jpg, .jpeg, .png, .bmp, .webp
```

## 9. 常见问题

### 9.1 找不到 Python 3.10

请确认已经安装 Python 3.10，并在命令行执行：

```powershell
py -3.10 --version
```

如果无法识别，需要重新安装 Python 3.10，并勾选 `Add python.exe to PATH`。

### 9.2 PowerShell 无法激活虚拟环境

可以使用 CMD 激活：

```cmd
.venv\Scripts\activate.bat
```

也可以修改当前用户的 PowerShell 执行策略：

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 9.3 摄像头无法打开

请检查：

- 摄像头是否被其他软件占用。
- Windows 是否允许应用访问摄像头。
- PyCharm 是否有权限调用摄像头。

### 9.4 ONNX 导出失败

请确认已经安装：

```powershell
pip install onnx
```

如果只是运行 `.pt` 模型或普通训练，ONNX 导出失败通常不影响基础训练流程。

