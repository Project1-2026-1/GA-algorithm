@echo off
REM Chay giao dien tren Windows: tao .venv (lan dau), cai thu vien, mo trinh duyet.
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [LOI] Chua cai Python. Tai Python 3.10+ tai https://www.python.org/downloads/
  echo Khi cai, nho tick "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist .venv\Scripts\python.exe (
  echo Tao moi truong ao .venv ...
  %PY% -m venv .venv || (echo [LOI] Khong tao duoc .venv & pause & exit /b 1)
)

echo Cai thu vien ^(lan dau mat 1-3 phut^) ...
.venv\Scripts\python.exe -m pip install -q --disable-pip-version-check -r requirements.txt || (echo [LOI] Cai thu vien that bai & pause & exit /b 1)

start "" /b cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"
echo Dang mo giao dien tai http://localhost:8501  ^(Ctrl+C de dung^)
.venv\Scripts\python.exe -m streamlit run app.py
pause