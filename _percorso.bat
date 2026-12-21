@echo off
rem Usato dagli altri file di avvio: si sposta nella cartella del progetto.
rem Se il percorso e' molto lungo PyTorch non riesce a caricarsi: in quel caso
rem alla cartella viene assegnata la lettera S:, che sparisce alla disconnessione.
set "QUI=%~dp0"
echo "%QUI%" | find /i ".zip" >nul
if not errorlevel 1 (
  echo.
  echo Stai avviando il programma da dentro il file ZIP, senza averlo estratto.
  echo Chiudi questa finestra, fai clic destro sul file ZIP, scegli "Estrai tutto"
  echo e come destinazione scrivi C:\Shardmind. Poi avvia il file da quella cartella.
  echo.
  exit /b 1
)
if "%QUI:~70,1%"=="" (
  cd /d "%~dp0"
  exit /b 0
)
if not exist S:\node.py subst S: "%~dp0." >nul 2>&1
if not exist S:\node.py (
  echo La cartella del progetto ha un percorso troppo lungo e la lettera S: e' gia' occupata.
  echo Sposta la cartella in un percorso breve, per esempio C:\Shardmind, e riprova.
  exit /b 1
)
S:
cd \
exit /b 0
