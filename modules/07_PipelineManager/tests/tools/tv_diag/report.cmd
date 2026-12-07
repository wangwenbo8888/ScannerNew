@echo off
rem ============================================================================
rem report.cmd - one-shot report of the T/V tube-phase diagnostics (run after the program is closed)
rem
rem   report.cmd                  today's log, all scan trips since 00:00:00
rem   report.cmd 14:30:00         today's log, trips since 14:30:00
rem   report.cmd 14:30:00 --detail
rem   report.cmd --selftest       self-check of the analysis on synthetic logs with known answers
rem
rem Needs Python 3 on PATH (standard library only). Log: <repo>\build\bin\Release\logs\jmw_<date>.log
rem (another log: pass its path as the argument after the time). The report is shown and saved to
rem %TEMP%\opencode\tv_diag\report_<date>_<time>.txt, the per-frame rows to rows_<date>_<time>.csv.
rem The window stays open at the end; add /nopause to skip that (for scripted use).
rem Details of the diagnostic lines and of the truth rule: analyze_core.py (file header).
rem Exit code = the exit code of analyze.py (0 ok, 1 self-check failed, 2 log not found).
rem ============================================================================
setlocal
set "HERE=%~dp0"
set "RC=0"
where python >nul 2>nul
if not errorlevel 1 goto :havepython
echo [report.cmd] Python 3 was not found on PATH - the command must be: python
set "RC=2"
goto :end

:havepython
rem console -> UTF-8 for the duration of the run (restored afterwards)
for /f "tokens=2 delims=:" %%C in ('chcp') do set "OLDCP=%%C"
set "OLDCP=%OLDCP: =%"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"

set "ARGS="
:parse
if "%~1"=="" goto :run
if /I "%~1"=="/nopause" (set "NOPAUSE=1") else (set "ARGS=%ARGS% %1")
shift /1
goto :parse

:run
if defined ARGS (python "%HERE%analyze.py" %ARGS%) else (python "%HERE%analyze.py" 00:00:00 --csv)
set "RC=%ERRORLEVEL%"
echo.
if defined OLDCP chcp %OLDCP% >nul

:end
if not defined NOPAUSE (
    echo.
    pause
)
endlocal & exit /b %RC%
