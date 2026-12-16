@echo off
REM Usage: start_game.bat C:\path\to\wisig [seed]
cd /d "%~dp0"
if "%~1"=="" (set BASE=..\wisig) else (set BASE=%~1)
if "%~2"=="" (set SEED=0) else (set SEED=%~2)
python server.py --base "%BASE%" --seed %SEED%
pause
