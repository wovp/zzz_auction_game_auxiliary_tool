@echo off
setlocal
chcp 936 >nul
title 绝区零 拍卖大亨 HUD 悬浮窗
cd /d "%~dp0"

set "ROOT=%~dp0"
rem 关键：直接把 src 塞进 PYTHONPATH，绕开 editable 安装的 .pth
rem （.pth 用 UTF-8 写、Python 3.11 用 GBK 读，路径含中文就必然导入失败）
set "PYTHONPATH=%ROOT%src"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
set "ARGS=--overlay %*"

if exist "%VENV_PY%" goto run

echo.
echo  ============================================
echo   首次运行，正在准备运行环境
echo   需要联网下载依赖，大约 1-3 分钟
echo  ============================================
echo.

call :find_uv
if not defined UV goto no_uv

rem 国内直连官方源极慢，默认走阿里云镜像；已有配置则不覆盖
if not defined UV_DEFAULT_INDEX set "UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple"

echo  使用 uv: %UV%
"%UV%" sync --python 3.11 --no-install-project
if errorlevel 1 goto fail
if not exist "%VENV_PY%" goto fail

:run
"%VENV_PY%" -m zzz_auction.cli %ARGS%
if errorlevel 1 goto fail
exit /b 0

:no_uv
echo  没有找到 uv，请先安装它（只需一次），安装命令见 README。
echo.
pause
exit /b 1

:fail
echo.
echo  启动失败，请把上面的报错信息发出来。
echo.
pause
exit /b 1

:find_uv
set "UV="
for %%P in ("%USERPROFILE%\.local\bin\uv.exe" "%USERPROFILE%\.cargo\bin\uv.exe" "%LOCALAPPDATA%\Programs\uv\uv.exe" "%ProgramFiles%\uv\uv.exe") do (
  if exist %%P (
    set "UV=%%~P"
    goto :eof
  )
)
where uv >nul 2>nul
if not errorlevel 1 set "UV=uv"
goto :eof
