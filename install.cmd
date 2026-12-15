@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto modules
py -3.12 -m venv .venv || py -3 -m venv .venv || python -m venv .venv || goto failed
:modules
set "PYTHON_EXE=.venv\Scripts\python.exe"
"%PYTHON_EXE%" -c "import tkinter,sys; assert sys.version_info >= (3,10) and sys.maxsize > 2**32" || goto failed
"%PYTHON_EXE%" -m pip install numpy pyperclip colorama || goto failed
"%PYTHON_EXE%" -c "import ctypes; assert ctypes.WinDLL('nvcuda.dll').cuInit(0)==0" 2>nul || goto launch
"%PYTHON_EXE%" -m pip install "cupy-cuda12x[ctk]>=14" || echo CUDA installation failed. CPU mode available.
:launch
"%PYTHON_EXE%" oveha.py || goto failed
exit /b 0
:failed
echo Setup or launch failed. Check Python 3.12 x64 with Tcl/Tk and your connection.
pause
exit /b 1
