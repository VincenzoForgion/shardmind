@echo off
rem Come "Avvia rete.bat", ma accetta nodi da altri computer della stessa rete locale.
rem Windows chiedera' di consentire a Python l'accesso alla rete: va accettato per le reti private.
call "%~dp0_percorso.bat" || (pause & exit /b 1)
set PYTHONUTF8=1
echo Quando compare "Shardmind e' pronto", apri http://127.0.0.1:8800 e copia l'invito per i nodi.
.venv\Scripts\python.exe app.py --profile mixed --wait-for-nodes --lan
echo.
if not defined SHARDMIND_NOPAUSE pause
