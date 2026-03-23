@echo off
:: ================================================================
:: RUN_LESSON.bat  —  Run any lesson script
:: Usage: Double-click, then type the lesson number (2, 3, 4, or 5)
:: ================================================================

echo ========================================================
echo   Object Detection Project — Run a Lesson
echo ========================================================
echo.
echo   Available lessons:
echo     2  =  lesson2.py  (Edge Detection)
echo     3  =  lesson3.py  (YOLO Detections)
echo     4  =  lesson4.py  (YOLO Architecture)
echo     5  =  lesson5.py  (YOLOv8 Running)
echo.

set /p LESSON=Enter lesson number (2, 3, 4 or 5):

:: Check virtual environment exists
if not exist "venv\Scripts\python.exe" (
    echo.
    echo ERROR: Virtual environment not found.
    echo Please run SETUP.bat first.
    pause
    exit /b 1
)

:: Check lesson file exists
if not exist "lesson%LESSON%.py" (
    echo.
    echo ERROR: lesson%LESSON%.py not found.
    echo Please enter a valid lesson number.
    pause
    exit /b 1
)

echo.
echo Running lesson%LESSON%.py ...
echo --------------------------------------------------------
venv\Scripts\python.exe lesson%LESSON%.py

echo.
echo --------------------------------------------------------
echo Done! Check the folder for output image files.
pause
