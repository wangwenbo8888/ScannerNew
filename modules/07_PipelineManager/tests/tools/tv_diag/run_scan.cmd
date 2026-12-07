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
rem Usage:   run_scan.cmd           start <repo>\build\bin\Release\LeadScannerK2.exe
rem          run_scan.cmd /check    only show what would be started (starts nothing)
rem Needs Python? no. Needs a Release build of the repository.
rem ============================================================================

rem <repo> = five levels up from this script: modules\07_PipelineManager\tests\tools\tv_diag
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
if /I "%~1"=="/check" (
    echo [run_scan.cmd] /check - would start: "%BIN%\LeadScannerK2.exe"
    echo     working directory: "%BIN%"
    echo     JMW_FC_TVDIAG=%JMW_FC_TVDIAG%  JMW_FC_TVMODE=%JMW_FC_TVMODE%  JMW_FC_FULLGPU=%JMW_FC_FULLGPU%
    echo     inherited from the user environment: JMW_FC_G4=%JMW_FC_G4%  JMW_FC_G5=%JMW_FC_G5%  JMW_FC_NOLINKLIMIT=%JMW_FC_NOLINKLIMIT%
    exit /b 0
)
cd /d "%BIN%"
start "" LeadScannerK2.exe
