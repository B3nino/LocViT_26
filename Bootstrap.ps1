# Native Windows/.NET bootstrap, available even when Python is missing.
Add-Type -AssemblyName System.Windows.Forms
function Test-LvtPython([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        & $Path -c "import struct,sys; assert struct.calcsize('P')==8 and (3,10)<=sys.version_info[:2]<(3,14)" 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}
function Find-LvtPython($Config) {
    $taskCandidates = @($Config.ui_python,(Join-Path $PSScriptRoot 'workspace/ui-env/Scripts/python.exe'))
    foreach ($taskVersion in @('Python312','Python313','Python311','Python310')) {
        $taskCandidates += (Join-Path $env:LOCALAPPDATA "Programs/Python/$taskVersion/python.exe")
    }
    $taskPy = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($taskPy) {
        try { $taskCandidates += (& $taskPy.Source -3.12 -c "import sys; print(sys.executable)" 2>$null) } catch {}
    }
    foreach ($taskCandidate in $taskCandidates) { if (Test-LvtPython $taskCandidate) { return $taskCandidate } }
    return $null
}
function Select-LvtPython {
    $taskForm = New-Object System.Windows.Forms.Form
    $taskForm.Text = 'Local Vision Trainer - Python setup'
    $taskForm.Size = New-Object System.Drawing.Size(650,330)
    $taskForm.StartPosition = 'CenterScreen'
    $taskForm.FormBorderStyle = 'FixedDialog'
    $taskForm.MaximizeBox = $false
    $taskLabel = New-Object System.Windows.Forms.Label
    $taskLabel.Text = 'A standard 64-bit Python 3.12 installation is recommended. Install using Windows Package Manager, select an existing compatible Python, or open the official downloads page. The install button downloads Python and accepts package/source terms. Training libraries are checked inside the app.'
    $taskLabel.SetBounds(24,24,590,130)
    $taskForm.Controls.Add($taskLabel)
    $taskX = 24
    foreach ($taskChoice in @(@('Install Python 3.12','install',180),@('Choose installed Python','choose',200),@('Official downloads','download',175))) {
        $taskButton=New-Object System.Windows.Forms.Button
        $taskButton.Text=$taskChoice[0];$taskButton.Tag=$taskChoice[1]
        $taskButton.SetBounds($taskX,175,$taskChoice[2],36)
        $taskButton.Add_Click({ $this.FindForm().Tag=$this.Tag; $this.FindForm().Close() })
        $taskForm.Controls.Add($taskButton);$taskX += $taskChoice[2]+8
    }
    [void]$taskForm.ShowDialog()
    $taskResult=$taskForm.Tag
    $taskForm.Dispose()
    if ($taskResult -eq 'install') {
        $taskWinget=Get-Command winget.exe -ErrorAction SilentlyContinue
        if (-not $taskWinget) {
            [void][System.Windows.Forms.MessageBox]::Show('Windows Package Manager is unavailable. Use the official download page.','Python setup')
            Start-Process 'https://www.python.org/downloads/windows/' -WindowStyle Hidden
            return $null
        }
        & $taskWinget.Source install --exact --id Python.Python.3.12 --source winget --scope user --architecture x64 --accept-source-agreements --accept-package-agreements --disable-interactivity | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'Python installation failed. Review the installer output or use the official installer.' }
        return Find-LvtPython @{}
    }
    if ($taskResult -eq 'choose') {
        $taskPicker=New-Object System.Windows.Forms.OpenFileDialog
        $taskPicker.Title='Select a 64-bit Python executable'
        $taskPicker.Filter='Python executable|python.exe'
        if ($taskPicker.ShowDialog() -eq 'OK') { return $taskPicker.FileName }
    }
    if ($taskResult -eq 'download') { Start-Process 'https://www.python.org/downloads/windows/' -WindowStyle Hidden }
    return $null
}
function Initialize-Lvt {
    $taskConfigFile=Join-Path $PSScriptRoot 'runtime.local.json'
    $taskConfig=@{}
    if (Test-Path -LiteralPath $taskConfigFile) {
        $taskParsed=Get-Content -LiteralPath $taskConfigFile -Raw | ConvertFrom-Json
        foreach ($taskProp in $taskParsed.PSObject.Properties) { $taskConfig[$taskProp.Name]=$taskProp.Value }
    }
    $taskPython=Find-LvtPython $taskConfig
    if (-not $taskPython) { $taskPython=Select-LvtPython }
    if (-not $taskPython) { return $null }
    if (-not (Test-LvtPython $taskPython)) { throw 'Select 64-bit Python 3.10-3.13; Python 3.12 is recommended.' }
    if ($taskPython -eq $taskConfig.ui_python) {
        if ($taskConfig.tcl_library) { $env:TCL_LIBRARY=$taskConfig.tcl_library }
        if ($taskConfig.tk_library) { $env:TK_LIBRARY=$taskConfig.tk_library }
    } else {
        $taskConfig.Remove('tcl_library');$taskConfig.Remove('tk_library')
        Remove-Item Env:TCL_LIBRARY -ErrorAction SilentlyContinue
        Remove-Item Env:TK_LIBRARY -ErrorAction SilentlyContinue
    }
    & $taskPython -c "import tkinter; root=tkinter.Tk(); root.withdraw(); root.update(); root.destroy()" 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Tkinter cannot start. Install standard 64-bit Python with Tcl/Tk support, then select its executable.' }
    & $taskPython -c "from PIL import Image,ImageTk" 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        $taskAnswer=[System.Windows.Forms.MessageBox]::Show('Pillow is missing or broken. Create an isolated UI environment and install requirements-ui.txt? This downloads packages without changing the selected Python installation.','Install UI requirements','YesNo')
        if ($taskAnswer -ne 'Yes') { return $null }
        $taskUI=Join-Path $PSScriptRoot 'workspace/ui-env'
        & $taskPython -m venv $taskUI | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'UI environment creation failed. Use a full python.org installation with pip/venv.' }
        $taskPython=Join-Path $taskUI 'Scripts/python.exe'
        & $taskPython -m pip install -r (Join-Path $PSScriptRoot 'requirements-ui.txt') | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'UI library installation failed; review the pip output.' }
        $taskConfig.Remove('tcl_library');$taskConfig.Remove('tk_library')
        Remove-Item Env:TCL_LIBRARY -ErrorAction SilentlyContinue
        Remove-Item Env:TK_LIBRARY -ErrorAction SilentlyContinue
    }
    $taskConfig.ui_python=$taskPython
    $taskConfig | ConvertTo-Json | Set-Content -LiteralPath $taskConfigFile -Encoding UTF8
    return $taskPython
}

