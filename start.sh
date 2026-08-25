#!/bin/bash
# BGI Vision 一键启动脚本

set -e

echo "=========================================="
echo "BGI Vision - Desktop Recognition System"
echo "=========================================="

# 检测操作系统
detect_os() {
    case "$(uname -s)" in
        Darwin*)  echo "macos" ;;
        Linux*)   echo "linux" ;;
        MINGW*|MSYS*|CYGWIN*) echo "windows" ;;
        *)        echo "unknown" ;;
    esac
}

OS=$(detect_os)
echo "检测到操作系统: $OS"

# 进入 backend 目录
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/backend"

# 检查 uv 是否安装
if command -v uv &> /dev/null; then
    echo "找到 uv: $(uv --version)"
    USE_UV=1
else
    echo "未找到 uv，将使用 pip"
    USE_UV=0
fi

# 创建虚拟环境并安装依赖
if [ ! -d ".venv" ]; then
    echo ""
    echo ">>> 创建虚拟环境..."
    if [ "$USE_UV" = "1" ]; then
        uv venv
    else
        python3 -m venv .venv
    fi
fi

echo ">>> 激活虚拟环境..."
if [ "$OS" = "windows" ]; then
    source .venv/Scripts/activate
else
    source .venv/bin/activate
fi

echo ">>> 安装依赖..."
if [ "$USE_UV" = "1" ]; then
    uv pip install -r requirements.txt
else
    python -m pip install -q -r requirements.txt
fi

echo ""
echo "=========================================="
echo ">>> 运行演示程序"
echo "=========================================="
python demo.py

echo ""
echo "=========================================="
echo ">>> 运行测试"
echo "=========================================="
python -m test.test_recognition

echo ""
echo "=========================================="
echo "完成！"
echo "=========================================="
