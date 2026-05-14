@echo off
echo ============================================================
echo   Matplotlib 字体缓存清理工具
echo ============================================================
echo.

echo [1/3] 查找 matplotlib 缓存目录...
set CACHE_DIR=%USERPROFILE%\.matplotlib
echo 缓存目录: %CACHE_DIR%

if exist "%CACHE_DIR%" (
    echo.
    echo [2/3] 清理字体缓存文件...
    del /q "%CACHE_DIR%\fontlist-v*.json" 2>nul
    if %errorlevel%==0 (
        echo ✅ 字体缓存已清除
    ) else (
        echo ⚠️ 未找到字体缓存文件（可能已经清除了）
    )
) else (
    echo ⚠️ matplotlib 缓存目录不存在
)

echo.
echo [3/3] 创建新的配置...
echo backend: Agg > "%CACHE_DIR%\matplotlibrc" 2>nul
if %errorlevel%==0 (
    echo ✅ 已创建配置文件（使用Agg后端）
)

echo.
echo ============================================================
echo   清理完成！
echo ============================================================
echo.
echo 现在可以运行训练脚本了:
echo   python train_yolo_fontfix.py
echo.
pause
