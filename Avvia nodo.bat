@echo off
rem Accende un nodo che si unisce alla rete avviata su questo stesso computer.
call "%~dp0_percorso.bat" || (pause & exit /b 1)
set PYTHONUTF8=1
.venv\Scripts\python.exe node.py
echo.
if not defined SHARDMIND_NOPAUSE pause
