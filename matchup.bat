@echo off
REM Lanceur Windows du CLI de matchup (feature bonus).
REM Usage : matchup [--sample N | --full] [--min-serves N] [--top-n N]
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\matchup_cli.py" %*
