# Live Windows demo of AUnknownZ's Stage 4 overtaking controller.
# Opens an F1TENTH Gym window and loops the four published encounters.
# Close the window to stop. RViz path overlays need macOS/Pixi and are not started here.
$ErrorActionPreference = "Stop"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here "gym-two-car-reactive\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing $py. The Gym environment is not installed." }
Set-Location (Join-Path $here "overtaking-models")
& $py ros_visualization\gym_source.py --stage 4 --speed 1 --demo-count 4 --response-experiment artifacts\hybrid_corridor_demo_20261114 @args
exit $LASTEXITCODE
