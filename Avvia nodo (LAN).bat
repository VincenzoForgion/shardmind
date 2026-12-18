@echo off
rem Nodo su un computer diverso da quello della rete: chiede l'invito copiato dalla pagina della rete.
rem Windows chiedera' di consentire a Python l'accesso alla rete: serve acconsentire per le reti private.
if not exist S:\node.py subst S: "%~dp0."
S:
cd \
set PYTHONUTF8=1
set /p INVITO=Incolla l'invito della rete e premi Invio: 
.venv\Scripts\python.exe node.py --lan --invite "%INVITO%"
echo.
pause
