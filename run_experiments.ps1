$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython download.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$crossAssets = @()
foreach ($ticker in @('QQQ', 'IWM', 'TLT', 'GLD', 'USO', 'UUP', '^VIX')) {
    $crossAssets += @('--cross', "$ticker=data/$ticker.csv")
}
& $projectPython experiment.py --ticker SPY --csv data/SPY.csv --output results/spy @crossAssets
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $projectPython experiment.py --ticker '^NSEBANK' --csv 'data/^NSEBANK.csv' --output results/nifty_bank
exit $LASTEXITCODE

