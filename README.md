# BGI Vision - 桌面识别系统

## How to Run

### 一键启动（推荐）

```bash
# Linux/macOS
chmod +x start.sh
./start.sh

# Windows (双击或命令行)
start.bat
```

启动脚本会自动检测 `uv`，优先使用 `uv` 安装依赖，未安装则回退到 `pip`。

启动选项：
- 1) 本地运行 - 完整桌面识别功能，需要 GUI 环境
- 2) Docker 运行 - 仅支持测试和图像处理（无屏幕截图）
- 3) 运行演示程序 - 快速验证功能

### 环境要求

- Python 3.11+
- uv（可选，推荐）：`curl -LsSf https://astral.sh/uv/install.sh | sh` 或参考 [uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/)
- **桌面环境**：本项目为桌面识别系统，完整功能需要 GUI 环境（X11/Wayland/macOS）
- 无显示器环境下，截图功能将返回 mock 黑色图像

### 本地启动（推荐）

```bash
# 进入 backend 目录
cd backend

# 方式一：使用 uv（推荐，更快）
uv venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
uv pip install -r requirements.txt

# 方式二：使用 pip（备选）
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 运行演示程序（无需显示器）
python demo.py

# 运行主程序（需要桌面环境）
python main.py

# 运行测试
python -m test.test_recognition
```

### 使用 uv sync（最简方式）

```bash
cd backend

# 一键安装所有依赖
uv sync

# 运行程序
uv run python demo.py
uv run python main.py
```

### Docker 启动

> ⚠️ **重要限制**：Docker 容器默认运行在无显示器的 headless 环境中，**无法进行真正的屏幕截图**。截图功能将返回 mock 黑色图像（1920x1080）。Docker 模式适用于：
> - 运行单元测试
> - 验证代码逻辑
> - 处理预先提供的图像文件
>
> 如需真正的桌面识别功能，请使用本地启动方式。

```bash
# 构建并启动服务
docker-compose up --build -d

# 查看日志
docker-compose logs -f bgivision

# 停止服务
docker-compose down
```

## 演示程序

```bash
cd backend

# 运行完整演示（无需显示器，无需模型文件）
python demo.py

# 输出示例：
# Demo 1: Template Matching - 模板匹配演示
# Demo 2: OCR Text Recognition - 文字识别演示
# Demo 3: YOLO Object Detection - 目标检测演示（mock 结果）
# Demo 4: High-Level Locator API - 定位器 API 演示
# Demo 5: Task Context Management - 任务管理演示
```

## Headless 模式说明

以下功能在无显示器环境下的行为：

| 功能 | Headless 行为 | 说明 |
|------|--------------|------|
| `BvPage.screenshot()` | 返回 1920x1080 黑色图像 | **MOCK** |
| 模板匹配 | 正常工作（需提供图像） | 可处理文件图像 |
| OCR 识别 | 正常工作（需提供图像） | 可处理文件图像 |
| YOLO 检测 | 正常工作（需模型文件） | 可处理文件图像 |

## Services

| 服务名称 | 端口 | 描述 |
|---------|------|------|
| bgivision | - | 桌面识别核心服务（无网络端口，本地运行） |

## 测试账号

本项目为本地桌面识别系统，无需账号认证。

## 项目内容

项目结构设计 

- 采用了模块化设计，将核心功能分为多个包和模块 
- 主要目录结构： 
- bgivision/ : 高级视觉API，包含BvPage、BvLocator、BvImage等核心类 
- core/recognition/ : 识别核心功能，包括OCR、ONNX、OpenCV等子模块 
- game_task/ : 任务管理模块，包含任务上下文、任务控制等 
- test/ : 测试程序目录 
核心功能实现 

1. 基础图像捕获模块 

- 实现了桌面截图功能，使用pyautogui库捕获屏幕图像 
- 支持将截图转换为ImageRegion对象，方便后续处理 
2. 模板匹配功能 

- 基于OpenCV实现了模板匹配算法 
- 支持单模板匹配和多模板匹配 
- 支持设置匹配阈值、匹配模式、掩码等参数 
3. OCR识别功能 

- 集成了PaddleOCR引擎，支持中英文文本识别 
- 支持指定感兴趣区域(ROI)进行识别 
- 支持文本过滤和匹配功能 
4. YOLO目标检测功能 

- 基于ONNX Runtime实现了YOLO模型推理 
- 支持加载自定义ONNX模型 
- 支持非极大值抑制(NMS)过滤检测结果 
5. 核心定位器功能 

- 实现了BvLocator类，支持多种识别类型 
- 提供了元素查找、等待、点击等功能 
- 支持链式调用，提高代码可读性 
6. 页面管理功能 

- 实现了BvPage类，提供高级视觉API 
- 支持屏幕截图、等待、定位器创建等功能 
7. 任务上下文管理 

- 实现了单例模式的TaskContext类 
- 支持桌面模式初始化 
- 提供了系统信息获取功能 
测试程序 

- 创建了桌面识别系统测试程序，验证各项功能 
- 包含任务上下文初始化、屏幕截图、OCR识别、文本定位、模板匹配等测试用例 
依赖管理 

- 创建了requirements.txt文件，包含所有项目依赖 
- 核心依赖：numpy、opencv-python、pyautogui、paddleocr、onnxruntime 
项目采用了面向对象设计，代码结构清晰，易于维护和扩展。支持多种识别类型，包括模板匹配、OCR识别和YOLO检测，能够满足不同场景的桌面识别需求。 
主要使用python语言，uv命令

- **模板匹配**：基于 OpenCV 的图像模板匹配
- **OCR 识别**：基于 PaddleOCR 的中英文文本识别
- **YOLO 检测**：基于 ONNX Runtime 的目标检测

## 项目结构

```
backend/
├── bgivision/           # 高级视觉 API
│   ├── page.py          # BvPage 页面类
│   ├── locator.py       # BvLocator 定位器
│   └── image.py         # BvImage 图像处理
├── core/recognition/    # 识别核心模块
│   ├── opencv.py        # 模板匹配
│   ├── ocr.py           # OCR 识别
│   └── onnx.py          # YOLO 检测
├── game_task/           # 任务管理
│   ├── context.py       # 任务上下文
│   └── controller.py    # 任务控制器
├── models/              # YOLO 模型目录
│   └── README.md        # 模型下载说明
├── templates/           # 模板图片目录
│   └── sample_button.png # 示例按钮模板
├── test/                # 测试程序
├── demo.py              # 演示程序
├── main.py              # 主入口
├── requirements.txt     # 依赖列表
└── Dockerfile           # Docker 构建文件
```

## 核心功能

1. **BvPage** - 页面管理，提供截图和定位器创建
2. **BvLocator** - 元素定位，支持链式调用
3. **TaskContext** - 单例任务上下文管理
4. **TaskController** - 任务流程控制

## 技术栈

- Python 3.11
- OpenCV (图像处理)
- PaddleOCR (文字识别)
- ONNX Runtime (模型推理)
- NumPy (数值计算)
