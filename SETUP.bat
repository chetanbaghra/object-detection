@echo off
:: ================================================================
:: SETUP.bat  —  One-time setup for Object Detection Project
:: Run this once on the Windows PC to install all packages.
:: Python 3.11 must already be installed.
:: ================================================================

echo ========================================================
echo   Object Detection Project — Setup
echo ========================================================
echo.

:: Check Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    echo Please install Python 3.11 from python.org first.
    pause
    exit /b 1
)

echo Python found:
python --version
echo.

:: Reassemble the torch wheel (split to stay under GitHub's 100MB file limit)
echo [1/4] Reassembling PyTorch wheel from split parts...
if not exist "packages\torch-2.10.0+cpu-cp311-cp311-win_amd64.whl" (
    copy /b "packages\torch_split_aa" + "packages\torch_split_ab" "packages\torch-2.10.0+cpu-cp311-cp311-win_amd64.whl" >nul
    echo Done.
) else (
    echo Already assembled, skipping.
)
echo.

:: Create virtual environment
echo [2/4] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)
echo Done.
echo.

:: Upgrade pip inside venv
echo [3/4] Upgrading pip...
venv\Scripts\python.exe -m pip install --upgrade pip --quiet
echo Done.
echo.

:: Install all packages from local packages\ folder (NO internet needed)
echo [4/4] Installing packages from local packages\ folder...
echo       (This may take 2-5 minutes, please wait)
venv\Scripts\pip.exe install ^
    --no-index ^
    --find-links=packages\ ^
    opencv-python ^
    numpy ^
    matplotlib ^
    pillow ^
    torch ^
    torchvision ^
    ultralytics ^
    tqdm ^
    pyyaml ^
    requests ^
    scipy ^
    psutil ^
    py-cpuinfo ^
    seaborn ^
    pandas

if errorlevel 1 (
    echo.
    echo ERROR: Package installation failed.
    echo Make sure the packages\ folder is present and complete.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   Setup complete!
echo   Now run any lesson using RUN_LESSON.bat
echo ========================================================
pause
