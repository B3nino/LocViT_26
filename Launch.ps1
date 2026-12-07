$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try {
    . (Join-Path $PSScriptRoot 'Bootstrap.ps1')
    $taskPython = Initialize-Lvt
    if (-not $taskPython) { exit 0 }
    & $taskPython (Join-Path $PSScriptRoot 'run.py')
    if ($LASTEXITCODE -ne 0) { throw "Application exited with code $LASTEXITCODE. Check workspace/startup-error.txt." }
} catch {
    Write-Host $_ -ForegroundColor Red
    try { [void][System.Windows.Forms.MessageBox]::Show($_.ToString(),'Local Vision Trainer setup') } catch {}
    Read-Host 'Press Enter to close'
}

