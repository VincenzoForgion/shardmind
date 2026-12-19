@echo off
rem Accende la rete senza nodi, solo per questo computer. I nodi possono usare
rem scheda grafica o processore: la rete decide chi ospita quali layer.
call "%~dp0_percorso.bat" || (pause & exit /b 1)
set PYTHONUTF8=1
echo Quando compare "Shardmind e' pronto", apri http://127.0.0.1:8800 nel browser.
.venv\Scripts\python.exe app.py --profile mixed --wait-for-nodes
echo.
if not defined SHARDMIND_NOPAUSE pause
