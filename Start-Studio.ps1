Set-Location -LiteralPath $PSScriptRoot
$env:TORCHINDUCTOR_CACHE_DIR = "$PSScriptRoot\runs\torch-cache"
& .\.phase0\Scripts\python.exe -m pixelart.studio
