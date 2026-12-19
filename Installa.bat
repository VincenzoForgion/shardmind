@echo off
rem Prepara questo computer a fare da nodo Shardmind: ambiente Python, PyTorch
rem per scheda grafica, controllo di compatibilita', librerie e modello.
rem Scarica circa 6 GB in tutto. Si puo' rilanciare: riprende da dove era arrivato.
call "%~dp0_percorso.bat" || (pause & exit /b 1)
set PYTHONUTF8=1

py -3.11 --version >nul 2>&1
if errorlevel 1 (
  echo Serve Python 3.11. Scaricalo da https://www.python.org/downloads/release/python-3119/
  echo scegliendo "Windows installer (64-bit)", installalo e rilancia questo file.
  goto :fine
)

echo [1/4] Ambiente Python
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
if errorlevel 1 goto :errore
.venv\Scripts\python.exe -m pip install --quiet --upgrade pip

echo [2/4] PyTorch per scheda grafica NVIDIA, circa 3 GB: puo' richiedere diversi minuti
.venv\Scripts\python.exe -m pip install --quiet "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto :errore

echo [3/4] Controllo del computer
.venv\Scripts\python.exe check_pc.py
if errorlevel 1 (
  echo.
  echo Il controllo non e' passato: mi fermo prima di scaricare il modello.
  goto :fine
)

echo [4/4] Librerie e modello, circa 3 GB
.venv\Scripts\python.exe -m pip install --quiet -r requirements.txt
if errorlevel 1 goto :errore
.venv\Scripts\python.exe download_model.py big
if errorlevel 1 goto :errore

echo.
echo Installazione completata. Ora avvia "Avvia nodo (LAN).bat" e incolla l'invito della rete.
goto :fine

:errore
echo.
echo Qualcosa non ha funzionato. Controlla la connessione e rilancia questo file.

:fine
echo.
if not defined SHARDMIND_NOPAUSE pause
