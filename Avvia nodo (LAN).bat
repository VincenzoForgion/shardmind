@echo off
rem Nodo su un computer diverso da quello della rete: chiede l'invito copiato dalla pagina della rete.
rem Windows chiedera' di consentire a Python l'accesso alla rete: va accettato per le reti private.
call "%~dp0_percorso.bat" || (pause & exit /b 1)
set PYTHONUTF8=1
set /p INVITO=Incolla l'invito della rete e premi Invio: 
.venv\Scripts\python.exe node.py --lan --invite "%INVITO%"
echo.
if not defined SHARDMIND_NOPAUSE pause
