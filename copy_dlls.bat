@echo off
REM ? LibTorch ???? DLL ?????????: ?????
REM ??: copy_dlls.bat [????]
setlocal
set SRC=C:\libtorch\lib
if "%~1"=="" ( set DST=. ) else ( set DST=%~1 )
if not exist "%SRC%\torch_cpu.dll" ( echo [ERROR] ??? %SRC%\torch_cpu.dll & exit /b 1 )
if not exist "%DST%" mkdir "%DST%"
for %%F in (torch_cpu.dll c10.dll torch.dll libiomp5md.dll libiompstubs5md.dll uv.dll shm.dll torch_global_deps.dll) do (
    if exist "%SRC%\%%F" copy /Y "%SRC%\%%F" "%DST%" >nul && echo   copied %%F
)
echo [OK] LibTorch DLLs -> %DST%
endlocal
