@echo off
rem La cartella ha un percorso lungo: le si assegna la lettera S: per farla leggere a PyTorch.
if not exist S:\app.py subst S: "%~dp0."
S:
cd \
set PYTHONUTF8=1
echo Quando compare "Shardmind e' pronto", apri http://127.0.0.1:8800 nel browser.
.venv\Scripts\python.exe app.py --profile big --wait-for-nodes
echo.
pause
