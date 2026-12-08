@echo off
rem ============================================================================
rem run_scan.cmd - start the scanner program with the T/V tube-phase diagnostics on (261207)
rem
rem Environment variables set FOR THIS PROCESS ONLY (user/machine environment not touched):
rem   JMW_FC_TVDIAG=1    per-frame diagnostic lines "[T/V...]" -> logs\jmw_<date>.log
rem   JMW_FC_TVMODE=ts   tube label from the camera timestamp axis (default = delivery counting)
rem   JMW_FC_FULLGPU=1   whole-version arm (the chain diagnostic lines and the phase
rem                      self-correction exist only there)
rem Replay-only switches are cleared so the run is production-like.
rem
rem Scan as usual (scan / 5-reset / rescan): 4-6 trips, 1-2 of them 30 s or longer.
rem Do NOT select text with the mouse in the console window while scanning (a selection stalls
rem the console output the logger writes to). After closing the program run report.cmd.
rem
rem Usage:   run_scan.cmd               start <repo>\build\bin\Release\LeadScannerK2.exe
rem          run_scan.cmd /capture      start it under the crash-capture tool (debug_capture.py): if the program
rem                                       dies, the exception, the faulting thread's stack and a minidump are
rem                                       recorded in %TEMP%\opencode\tv_diag\ and this window prints a summary.
rem                                       Needs Python 3 (64-bit, standard library only).
rem          run_scan.cmd /check        only show what would be started (starts nothing)
rem ============================================================================

rem <repo> = five levels up from this script: modules\07_PipelineManager\tests\tools\tv_diag
set "HERE=%~dp0"
set "BIN=%~dp0..\..\..\..\..\build\bin\Release"
for %%I in ("%BIN%") do set "BIN=%%~fI"
if not exist "%BIN%\LeadScannerK2.exe" (
    echo [run_scan.cmd] program not found: "%BIN%\LeadScannerK2.exe"
    echo               build first:  cmake --build build --config Release
    exit /b 2
)
set "JMW_FC_TVDIAG=1"
set "JMW_FC_TVMODE=ts"
set "JMW_FC_FULLGPU=1"
set "JMW_FC_TABLE_V="
set "JMW_FC_TVSEQ="
set "JMW_FC_TVFLIP="
set "JMW_FC_TVPHASE="
set "CAPTURE="
set "CHECK="

:opts
if "%~1"=="" goto :haveopts
if /I "%~1"=="/capture" set "CAPTURE=1"
if /I "%~1"=="/check" set "CHECK=1"
shift /1
goto :opts

:haveopts
if defined CHECK (
    echo [run_scan.cmd] /check - would start: "%BIN%\LeadScannerK2.exe"
    echo     working directory: "%BIN%"
    echo     JMW_FC_TVDIAG=%JMW_FC_TVDIAG%  JMW_FC_TVMODE=%JMW_FC_TVMODE%  JMW_FC_FULLGPU=%JMW_FC_FULLGPU%
    echo     inherited from the user environment: JMW_FC_G4=%JMW_FC_G4%  JMW_FC_G5=%JMW_FC_G5%  JMW_FC_NOLINKLIMIT=%JMW_FC_NOLINKLIMIT%
    if defined CAPTURE echo     mode: /capture - under debug_capture.py, records go to %TEMP%\opencode\tv_diag\
    exit /b 0
)
cd /d "%BIN%"
if defined CAPTURE (
    echo [run_scan.cmd] /capture - the program runs under the crash-capture tool; use it as usual.
    echo     if it dies, a summary is printed here and saved with a minidump in %TEMP%\opencode\tv_diag\
    echo.
    python "%HERE%debug_capture.py" "%BIN%\LeadScannerK2.exe"
    echo.
    echo [run_scan.cmd] the program has ended. This window can be closed.
    exit /b %ERRORLEVEL%
)
start "" LeadScannerK2.exe
