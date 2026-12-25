$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$env:PYINSTALLER_CONFIG_DIR = Join-Path $PSScriptRoot 'work\pyi'
$env:TEMP = Join-Path $PSScriptRoot 'work\tmp_pyi'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
& $python -m PyInstaller --noconfirm --windowed --onedir --name 'Light AI' `
    --icon (Resolve-Path -LiteralPath 'src\light.ico').Path `
    --paths src `
    --distpath work\dist --workpath work\build --specpath work `
    --add-data '..\src\profiles.npz;.' `
    --add-data '..\src\paired.npz;.' `
    --add-data '..\models;models' `
    --add-data '..\assets\watermarks;assets\watermarks' `
    --collect-binaries rawpy `
    --collect-binaries onnxruntime `
    --hidden-import onnxruntime `
    --hidden-import masking `
    --hidden-import wic_raw `
    --hidden-import smart_cull `
    --hidden-import preset_learner `
    --hidden-import face_strip `
    --exclude-module tkinter --exclude-module matplotlib --exclude-module scipy --exclude-module pandas `
    src\app.py
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }


# 始终在独立目录构建，避免 PyInstaller 删除正在使用的版本、会话和预设。
$appDir = Join-Path $PSScriptRoot 'work\dist\Light AI'
Get-ChildItem -LiteralPath (Join-Path $appDir '_internal') -Recurse -File -Filter 'opencv_videoio_ffmpeg*.dll' | Remove-Item -Force
Write-Host "构建完成：$appDir\Light AI.exe"
