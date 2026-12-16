# Free run by default: both cars keep racing. Press F in the window to switch
# to the short test clips, and F again to come back. Close the window to stop.
$ErrorActionPreference = "Stop"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here "gym-two-car-reactive\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing $py. The Gym environment is not installed." }
Set-Location (Join-Path $here "overtaking-models")
& $py run_handoff_demo.py --speed 2 --demo-count 4 @args
exit $LASTEXITCODE
