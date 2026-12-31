@echo off
chcp 65001 >nul
title 坐姿小助手
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo 没有找到 python 命令。
    echo 请确认安装 Python 时勾选了 "Add Python to PATH"。
    pause
    exit /b 1
)

echo ==========================================
echo           坐姿小助手  正在启动
echo ==========================================
echo.
echo  浏览器会在几秒后自动打开。
echo  使用完直接关闭本窗口即可停止监督。
echo.

REM 后台等待约 6 秒（等 Flask 和模型加载好），再自动打开浏览器
start "" /b cmd /c "ping -n 7 127.0.0.1 >nul && start http://127.0.0.1:5000"

REM 前台启动服务；关掉这个窗口服务就停了
python app.py

echo.
echo 服务已停止，按任意键关闭。
pause >nul
