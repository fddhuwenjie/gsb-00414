@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ==========================================
echo BGI Vision - Desktop Recognition System
echo ==========================================

:: 进入 backend 目录
cd /d "%~dp0backend"

:: 检查 uv 是否安装
where uv >nul 2>&1
if %errorlevel% equ 0 (
    for /f "tokens=*" %%i in ('uv --version') do set UV_VERSION=%%i
    echo 找到 uv: !UV_VERSION!
    set USE_UV=1
) else (
    echo 未找到 uv，将使用 pip
    set USE_UV=0
)

:: 创建虚拟环境
if not exist ".venv" (
    echo.
    echo ^>^>^> 创建虚拟环境...
    if %USE_UV%==1 (
        uv venv
    ) else (
        python -m venv .venv
    )
)

echo ^>^>^> 激活虚拟环境...
call .venv\Scripts\activate.bat

echo ^>^>^> 安装依赖...
if %USE_UV%==1 (
    uv pip install -r requirements.txt
) else (
    python -m pip install -q -r requirements.txt
)

echo.
echo ==========================================
echo ^>^>^> 运行演示程序
echo ==========================================
python demo.py

echo.
echo ==========================================
echo ^>^>^> 运行测试
echo ==========================================
python -m test.test_recognition

echo.
echo ==========================================
echo 完成！
echo ==========================================
pause
