param([string]$TectonicPath = 'tectonic')

$ErrorActionPreference = 'Stop'

$taskRoot = $PSScriptRoot
$compiler = Get-Command $TectonicPath -ErrorAction SilentlyContinue
if ($compiler) {
    $compilerPath = $compiler.Source
}
else {
    $compilerPath = Join-Path $taskRoot 'HW-1\tools\tectonic\tectonic.exe'
    if (-not (Test-Path -LiteralPath $compilerPath)) {
        throw 'Install Tectonic on PATH or pass -TectonicPath with its executable path.'
    }
}
$previousCachePath = $env:TECTONIC_CACHE_DIR
try {
    $localCache = Join-Path $taskRoot 'HW-1\work\tectonic-cache'
    if (-not (Test-Path -LiteralPath $localCache)) {
        $localCache = Join-Path $taskRoot 'work\tectonic-cache'
    }
    $env:TECTONIC_CACHE_DIR = $localCache
    foreach ($number in 1..3) {
        $labPath = Join-Path $taskRoot "Lab$number"
        $sourcePath = Join-Path $labPath 'report.tex'
        $buildPath = Join-Path $labPath 'work\build'
        New-Item -ItemType Directory -Path $buildPath -Force | Out-Null
        & $compilerPath --keep-logs --keep-intermediates --outdir $buildPath $sourcePath
        if ($LASTEXITCODE -ne 0) {
            throw "Lab$number compilation failed with exit code $LASTEXITCODE."
        }
        $finalName = if ($number -eq 1) { 'Lab1-report.pdf' } else { 'report.pdf' }
        Copy-Item -LiteralPath (Join-Path $buildPath 'report.pdf') -Destination (Join-Path $labPath $finalName) -Force
        Write-Output (Join-Path $labPath $finalName)
    }
}
finally {
    $env:TECTONIC_CACHE_DIR = $previousCachePath
}
