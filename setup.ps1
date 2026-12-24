<#
.SYNOPSIS
    tas-proto 横展開用セットアップスクリプト（Windows PowerShell 5.1 / 7+ 対応）

.DESCRIPTION
    スクリプト自身の配置ディレクトリ（$PSScriptRoot）を基準に相対パスで環境を構築します。
    1. 前提ツール確認（uv, ffmpeg, ffprobe, nvidia-smi / ドライバ版）
    2. キャッシュ・一時フォルダをプロジェクト配下（.cache）へ固定（Cドライブ消費抑制）
    3. uv sync --frozen で固定版仮想環境を構築
    4. scripts/fetch_models.py で公式モデル重みを取得・SHA256照合
    5. scripts/smoke_test.py で GPU E2E 疎通テストを実行

.PARAMETER VenvDir
    仮想環境の作成先（既定: <repo>\.venv）

.PARAMETER ModelsDir
    モデル重みの保存先（既定: <repo>\models）

.PARAMETER CacheDir
    uvキャッシュおよび一時領域の保存先（既定: <repo>\.cache）

.PARAMETER SkipModelFetch
    モデル取得をスキップする（既に ModelsDir に配置済みの場合など）

.PARAMETER SkipSmokeTest
    スモークテスト実行をスキップする
#>
[CmdletBinding()]
param(
    [string]$VenvDir = "",
    [string]$ModelsDir = "",
    [string]$CacheDir = "",
    [switch]$SkipModelFetch,
    [switch]$SkipSmokeTest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host " $Message" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
}

function Assert-CommandExists {
    param(
        [string]$Name,
        [string]$InstallHint
    )
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($null -eq $cmd) {
        Write-Host "[ERROR] 必須コマンド '$Name' が PATH に見つかりません。" -ForegroundColor Red
        Write-Host "        対処: $InstallHint" -ForegroundColor Yellow
        exit 1
    }
    return $cmd.Source
}

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($VenvDir)) {
    $VenvDir = Join-Path $RepoRoot ".venv"
}
if ([string]::IsNullOrWhiteSpace($ModelsDir)) {
    $ModelsDir = Join-Path $RepoRoot "models"
}
if ([string]::IsNullOrWhiteSpace($CacheDir)) {
    $CacheDir = Join-Path $RepoRoot ".cache"
}

$UvCacheDir = Join-Path $CacheDir "uv"
$UvPythonDir = Join-Path $CacheDir "uv-python"
$PipCacheDir = Join-Path $CacheDir "pip"
$XdgCacheDir = Join-Path $CacheDir "xdg"
$TmpDir = Join-Path $CacheDir "tmp"

Write-Step "1. 前提環境チェック（uv / ffmpeg / NVIDIA ドライバ）"
Write-Host "RepoRoot  : $RepoRoot"
Write-Host "VenvDir   : $VenvDir"
Write-Host "ModelsDir : $ModelsDir"
Write-Host "CacheDir  : $CacheDir"

$uvPath = Assert-CommandExists -Name "uv" -InstallHint "PowerShell で 'irm https://astral.sh/uv/install.ps1 | iex' 等で uv を導入してください。"
$ffmpegPath = Assert-CommandExists -Name "ffmpeg" -InstallHint "winget install Gyan.FFmpeg 等で FFmpeg を導入し PATH を通してください。"
$ffprobePath = Assert-CommandExists -Name "ffprobe" -InstallHint "FFmpeg と同封の ffprobe に PATH を通してください。"
$nvidiaSmiPath = Assert-CommandExists -Name "nvidia-smi" -InstallHint "CUDA 13.0 以上対応の最新 NVIDIA Windows ドライバを導入してください。"

$uvVer = (& $uvPath --version) 2>&1
if ($LASTEXITCODE -ne 0) { throw "uv --version failed: $uvVer" }
Write-Host "[OK] uv       : $uvVer"

# Select-Object -First は途中でパイプラインを止め、ffmpeg の終了コードが -1 になるため、全出力を受け取ってから先頭行を使う
$ffmpegOut = @(& $ffmpegPath -version)
if ($LASTEXITCODE -ne 0) { throw "ffmpeg -version failed" }
$ffmpegVer = $ffmpegOut | Select-Object -First 1
Write-Host "[OK] ffmpeg   : $ffmpegVer"
Write-Host "[OK] ffprobe  : $ffprobePath"

$gpuCsv = (& $nvidiaSmiPath --query-gpu=name,driver_version,memory.total --format=csv,noheader)
if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed" }
$smiText = (& $nvidiaSmiPath) -join "`n"
$cudaVer = "unknown"
if ($smiText -match "CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+\.[0-9]+)") {
    $cudaVer = $Matches[1]
}
Write-Host "[OK] GPU      : $($gpuCsv -join '; ') (CUDA UMD: $cudaVer)"
if ($cudaVer -ne "unknown") {
    $cudaMajor = [int]($cudaVer.Split('.')[0])
    if ($cudaMajor -lt 13) {
        Write-Host "[WARN] CUDA UMD が $cudaVer です。onnxruntime-gpu 1.30.0 は CUDA 13.0+ 対応ドライバが必要です。" -ForegroundColor Yellow
        Write-Host "       RTX 5080 等の場合は最新の Game Ready / Studio ドライバへ更新してください。" -ForegroundColor Yellow
    }
}

Write-Step "2. キャッシュ・一時フォルダをローカル配下へ固定"
$dirsToCreate = @($CacheDir, $UvCacheDir, $UvPythonDir, $PipCacheDir, $XdgCacheDir, $TmpDir, $ModelsDir)
foreach ($d in $dirsToCreate) {
    if (-not (Test-Path -LiteralPath $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

$env:UV_CACHE_DIR = $UvCacheDir
$env:PIP_CACHE_DIR = $PipCacheDir
$env:XDG_CACHE_HOME = $XdgCacheDir
$env:TEMP = $TmpDir
$env:TMP = $TmpDir
$env:UV_PROJECT_ENVIRONMENT = $VenvDir
$env:TAS_MODELS_DIR = $ModelsDir

# 既設のベース Python 3.12（仮想環境は除外）があれば再利用し、未導入の場合のみローカル .cache\uv-python へ取得する
$existingPy = $null
try {
    $found = & $uvPath python find 3.12 --no-python-downloads --system 2>$null
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($found)) {
        $existingPy = ($found | Select-Object -First 1).Trim()
    }
} catch {
    $existingPy = $null
}

if ([string]::IsNullOrWhiteSpace($existingPy)) {
    $env:UV_PYTHON_INSTALL_DIR = $UvPythonDir
    Write-Host "[OK] UV_PYTHON_INSTALL_DIR  = $env:UV_PYTHON_INSTALL_DIR (新規 Python 3.12 をローカル取得)"
} else {
    Write-Host "[OK] Existing Python 3.12   = $existingPy (既設を再利用)"
}

Write-Host "[OK] UV_CACHE_DIR           = $env:UV_CACHE_DIR"
Write-Host "[OK] TEMP / TMP             = $env:TEMP"
Write-Host "[OK] UV_PROJECT_ENVIRONMENT = $env:UV_PROJECT_ENVIRONMENT"

Write-Step "3. Python 仮想環境の同期（uv sync --frozen）"
if (-not [string]::IsNullOrWhiteSpace($existingPy)) {
    & $uvPath sync --frozen --project $RepoRoot --python $existingPy
} else {
    & $uvPath sync --frozen --project $RepoRoot
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] uv sync --frozen に失敗しました（終了コード: $LASTEXITCODE）。" -ForegroundColor Red
    exit $LASTEXITCODE
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "[ERROR] 仮想環境の Python が見つかりません: $VenvPython" -ForegroundColor Red
    exit 1
}
$pyVer = (& $VenvPython --version)
Write-Host "[OK] Venv Python: $VenvPython ($pyVer)"

if (-not $SkipModelFetch) {
    Write-Step "4. モデル重みの取得・SHA256 検証"
    Write-Host "[注意] RTMPose-m Body7 重みはローカル検証限定です。本番運用や再配布には、その用途で利用できるモデルを選んでください。" -ForegroundColor Yellow
    $fetchScript = Join-Path $RepoRoot "scripts\fetch_models.py"
    $manifestPath = Join-Path $RepoRoot "models\manifest.json"
    & $VenvPython $fetchScript --manifest $manifestPath --models-dir $ModelsDir --temp-dir $TmpDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] モデル取得または SHA256 検証に失敗しました。" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Step "4. モデル重み取得（-SkipModelFetch 指定によりスキップ）"
}

if (-not $SkipSmokeTest) {
    Write-Step "5. GPU スモークテスト実行（10 秒ダミー動画 E2E）"
    $smokeScript = Join-Path $RepoRoot "scripts\smoke_test.py"
    $manifestPath = Join-Path $RepoRoot "models\manifest.json"
    & $VenvPython $smokeScript --manifest $manifestPath --models-dir $ModelsDir --temp-dir $TmpDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] スモークテストに失敗しました。上記エラーと Hint を確認してください。" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Step "5. GPU スモークテスト（-SkipSmokeTest 指定によりスキップ）"
}

# 一時フォルダ内の中間ファイルを清掃
Get-ChildItem -LiteralPath $TmpDir -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Step "セットアップ完了"
Write-Host "仮想環境 : $VenvDir" -ForegroundColor Green
Write-Host "モデル先 : $ModelsDir" -ForegroundColor Green
Write-Host "今後の実行例:"
Write-Host "  & `"$VenvPython`" `"$(Join-Path $RepoRoot 'scripts\smoke_test.py')`" --models-dir `"$ModelsDir`""
