@echo off
cd /d "%~dp0"
"d:\Anaconda3\envs\python39gpu\python.exe" "speech to text.py"
if %errorlevel% neq 0 (
    echo.
    echo === 运行出错，错误代码: %errorlevel% ===
    pause
)
