# Live Windows demo of the Decision Models prototype (Angad).
# Default: RaceDecider-XS picks the behaviour, the teacher's executors drive, Spielberg, 90 s.
# Pass --model none to watch the rule-based teacher instead.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here "..\gym-two-car-reactive\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing $py. The Gym environment is not installed." }
$model = "models\race_decider_xs.pt"
$forward = @()
foreach ($arg in $args) {
    if ($arg -eq "--teacher") { $model = $null }
    else { $forward += $arg }
}
Set-Location $here
if ($null -eq $model) {
    & $py run_teacher.py --render --seconds 90 @forward
} else {
    & $py run_teacher.py --render --seconds 90 --model $model @forward
}
exit $LASTEXITCODE
