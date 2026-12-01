@echo off
REM Proje baslatici: venv'i aktif etmeye gerek kalmadan projeyi calistirir.
REM Kullanim:  .\run signs --map Town03
pushd "%~dp0"
".venv\Scripts\python.exe" main.py %*
popd
