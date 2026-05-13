@echo off
echo Installing auto-image-organizer to startup...

REM Get the current directory where this batch file is located
set SCRIPT_DIR=%~dp0

REM Create a Python virtual environment if it doesn't exist
if not exist "%SCRIPT_DIR%venv" (
    echo Creating virtual environment...
    python -m venv "%SCRIPT_DIR%venv"
)

REM Install required packages in the virtual environment
echo Activating virtual environment and installing required packages...
call "%SCRIPT_DIR%venv\Scripts\activate.bat"
pip install -r "%SCRIPT_DIR%requirements.txt"

REM Create a startup script that runs the main script in the virtual environment
echo Creating startup script...
(
echo @echo off
echo cd /d "%SCRIPT_DIR%"
echo call "%%cd%%venv\Scripts\activate.bat"
echo python auto_image_organizer.py
echo pause
) > "%SCRIPT_DIR%run_organizer.bat"

REM Add the Python script to Windows startup using registry
reg add "HKCU\Software\Microsoft\Windows\CurrentVersion\Run" /v "AutoImageOrganizer" /t REG_SZ /d "pythonw %SCRIPT_DIR%auto_image_organizer.py" /f

echo Installation complete!
echo The auto-image-organizer will now start automatically with Windows.
pause