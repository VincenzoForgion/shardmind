@echo off
rem La cartella ha un percorso lungo: le si assegna la lettera S: per farla leggere a PyTorch.
if not exist S:\node.py subst S: "%~dp0."
S:
cd \
set PYTHONUTF8=1
.venv\Scripts\python.exe node.py
echo.
pause
