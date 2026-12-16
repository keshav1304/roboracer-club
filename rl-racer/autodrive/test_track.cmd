@echo off
rem Tests a model on one track from PowerShell or cmd: test_track TRACK [gui|headless] [EPISODES] [MODEL]
rem Runs test_track.bash with Git Bash (plain "bash" in PowerShell is WSL, which does not work here).
"C:\Program Files\Git\bin\bash.exe" "%~dp0test_track.bash" %*
