@echo off
rem Come "Avvia rete.bat", ma accetta nodi da altri computer della stessa rete locale.
rem Windows chiedera' di consentire a Python l'accesso alla rete: serve acconsentire per le reti private.
if not exist S:\app.py subst S: "%~dp0."
S:
cd \
set PYTHONUTF8=1
echo Quando compare "Shardmind e' pronto", apri http://127.0.0.1:8800 e copia l'invito per i nodi.
.venv\Scripts\python.exe app.py --profile big --wait-for-nodes --lan
echo.
pause
