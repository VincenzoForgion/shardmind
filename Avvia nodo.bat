@echo off
rem Accende un nodo che si unisce alla rete avviata su questo stesso computer.
call "%~dp0_percorso.bat" || (pause & exit /b 1)
set PYTHONUTF8=1
set MAXGB=
set /p MAXGB=Quanti GB di memoria vuoi offrire? Premi Invio per offrire tutta quella libera: 
if defined MAXGB (.venv\Scripts\python.exe node.py --max-gb %MAXGB%) else (.venv\Scripts\python.exe node.py)
echo.
if not defined SHARDMIND_NOPAUSE pause
