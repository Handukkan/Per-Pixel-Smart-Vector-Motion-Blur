@echo off
rem OpenVectorBlur - runs every test program and collects the results in test_results.txt.
rem Put this file next to the .exe files; the "assets" folder must sit next to it.
cd /d "%~dp0"
if exist test_results.txt del test_results.txt

echo ===== OpenVectorBlur --version ===== >> test_results.txt
OpenVectorBlur.exe --version >> test_results.txt 2>&1
echo exit code: %ERRORLEVEL% >> test_results.txt
echo. >> test_results.txt

echo ===== worker_test ===== >> test_results.txt
worker_test.exe >> test_results.txt 2>&1
echo exit code: %ERRORLEVEL% >> test_results.txt
echo. >> test_results.txt

echo ===== flow_test ===== >> test_results.txt
flow_test.exe >> test_results.txt 2>&1
echo exit code: %ERRORLEVEL% >> test_results.txt
echo. >> test_results.txt

echo ===== renderer_test (needs a GPU; "SKIPPED" without one) ===== >> test_results.txt
renderer_test.exe >> test_results.txt 2>&1
echo exit code: %ERRORLEVEL% >> test_results.txt
echo. >> test_results.txt

echo ===== video_io_test ===== >> test_results.txt
video_io_test.exe --assets assets --out video_io_test_out >> test_results.txt 2>&1
echo exit code: %ERRORLEVEL% >> test_results.txt

type test_results.txt
echo.
echo Finished. The results were saved in test_results.txt - please send that file.
echo The re-encoded videos are in the folder video_io_test_out - please try to play two of them.
pause
