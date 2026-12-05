# One-shot setup for Windows. From anywhere, run:
#   powershell -ExecutionPolicy Bypass -File D:\cocktail-ASR\cocktail-asr\scripts\setup_windows.ps1
#
# What it does (safe to run again; finished steps are skipped):
#   1. find a Python >= 3.10 on this machine
#   2. create .venv inside the repo (does not touch other projects)
#   3. install the repo and its dependencies into .venv
#   4. run a small self-test on fake audio (about 1 minute)
# Everything is also written to setup.log next to this repo.

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Log = Join-Path $Repo "setup.log"
"=== setup $(Get-Date) ===" | Out-File $Log
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Step($n, $total, $msg) { Write-Host "`n[$n/$total] $msg" -ForegroundColor Cyan }
function Ok($msg)   { Write-Host "    OK  $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "    !!  $msg" -ForegroundColor Yellow }
function Fail($msg) {
    Write-Host "`n    LOI: $msg" -ForegroundColor Red
    Write-Host "    Gui file $Log cho Claude de xem chi tiet." -ForegroundColor Red
    exit 1
}
function Run($exe, [string[]]$argv) {
    # run a native command, append its output to the log, return its exit code.
    # ErrorAction must be Continue here: pip/tqdm write progress to stderr, which
    # Windows PowerShell would otherwise turn into a terminating error.
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    "`n>>> $exe $($argv -join ' ')" | Out-File $Log -Append
    $global:LASTEXITCODE = 0
    try {
        & $exe @argv *>> $Log
        $code = $LASTEXITCODE
    } catch {
        # e.g. "blocked by an Application Control policy": the program never ran
        $_ | Out-String | Out-File $Log -Append
        $code = 9009
    }
    $ErrorActionPreference = $old
    return $code
}

$Total = 4

# ---------------------------------------------------------------- 1. Python
Step 1 $Total "Tim Python >= 3.10"
$PyExe = $null; $PyArgs = @()
$ErrorActionPreference = "Continue"
foreach ($v in "3.12", "3.11", "3.10") {
    try {
        & py "-$v" -c "import sys" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $PyExe = "py"; $PyArgs = @("-$v"); break }
    } catch {}
}
if (-not $PyExe) {
    try {
        $ver = & python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
        if ($ver -and [version]$ver -ge [version]"3.10") { $PyExe = "python" }
    } catch {}
}
$ErrorActionPreference = "Stop"
if (-not $PyExe) { Fail "Khong tim thay Python 3.10+. Cai Python 3.11 tu python.org (tick 'Add python.exe to PATH') roi chay lai." }
$PyVer = & $PyExe @PyArgs -c "import sys; print(sys.version.split()[0])"
Ok "Python $PyVer"

# ---------------------------------------------------------------- 2. venv
Step 2 $Total "Tao moi truong rieng .venv trong repo"
$VPy = Join-Path $Repo ".venv\Scripts\python.exe"
if (Test-Path $VPy) {
    Ok ".venv da co san, dung lai"
} else {
    if ((Run $PyExe ($PyArgs + @("-m", "venv", ".venv"))) -ne 0) { Fail "Khong tao duoc .venv" }
    Ok "Da tao .venv"
}

# ---------------------------------------------------------------- 3. install
Step 3 $Total "Cai thu vien (PyTorch, pyannote, ...). Lan dau mat 5-15 phut, cu de no chay"
if ((Run $VPy @("-m", "pip", "install", "--upgrade", "pip")) -ne 0) { Fail "Khong nang cap duoc pip" }
if ((Run $VPy @("-m", "pip", "install", "-e", ".")) -ne 0) { Fail "pip install that bai" }
# Call the CLI as "python -m cocktail.cli": the cocktail.exe launcher that pip
# generates is unsigned and Smart App Control blocks it, python.exe is signed.
if ((Run $VPy @("-c", "import torch, pyannote.audio, cocktail.cli")) -ne 0) {
    Fail "Cai xong nhung khong import duoc torch/pyannote (co the Windows chan file DLL)"
}
Ok "Da cai xong, import torch + pyannote OK"

# ---------------------------------------------------------------- 4. self-test
Step 4 $Total "Chay thu tren du lieu gia (~1 phut)"
$T = Join-Path $Repo "_selftest"
if (Test-Path $T) { Remove-Item -Recurse -Force $T }
$checks = @(
    @("tao corpus gia",       $VPy, @("tests\make_dummy_corpus.py", "$T\corpus", "--speakers", "30", "--utts", "6")),
    @("prepare-manifest",     $VPy, @("-m", "cocktail.cli", "prepare-manifest", "--format", "folder", "--source", "$T\corpus", "--out", "$T\manifest.jsonl")),
    @("simulate (ViMix)",     $VPy, @("-m", "cocktail.cli", "simulate", "--manifest", "$T\manifest.jsonl", "--out", "$T\data", "--counts", "train:16,dev:4,test:4", "--duration", "20:40", "--workers", "2", "--save-sources")),
    @("export-pyannote",      $VPy, @("-m", "cocktail.cli", "export-pyannote", "--data", "$T\data")),
    @("run (pipeline)",       $VPy, @("-m", "cocktail.cli", "run", "--data", "$T\data", "--split", "test", "--diarizer", "oracle", "--separator", "identity", "--asr", "dummy", "--save-sep", "--out", "$T\run")),
    @("eval",                 $VPy, @("-m", "cocktail.cli", "eval", "--data", "$T\data", "--split", "test", "--hyp", "$T\run")),
    @("demo (giao dien, --fake)", $VPy, @("-m", "cocktail.cli", "demo", "--fake", "--selftest", "--work-dir", "$T\demo"))
)
foreach ($c in $checks) {
    if ((Run $c[1] $c[2]) -ne 0) { Fail "Buoc '$($c[0])' bi loi" }
    Ok $c[0]
}

# training reads audio through pyannote/torchcodec, which needs FFmpeg on Windows.
# Training normally runs on Kaggle, so a failure here is only a warning.
$code = Run $VPy @("-m", "cocktail.cli", "train-seg", "--database", "$T\data\pyannote\database.yml", "--init", "scratch",
                   "--out", "$T\seg", "--epochs", "1", "--batch-size", "8", "--num-workers", "0")
if ($code -eq 0) { Ok "train-seg (train thu 1 epoch)" }
else { Warn "train-seg khong chay duoc tren may nay (thuong do thieu FFmpeg). Khong sao: phan train se chay tren Kaggle." }

Write-Host "`n================ XONG ================" -ForegroundColor Green
Write-Host "Moi truong nam o: $Repo\.venv"
Write-Host "Cach goi lenh tren Windows (trong thu muc repo):"
Write-Host "    .\cocktail.cmd simulate ..." -ForegroundColor White
Write-Host "(khong can activate .venv; cocktail.cmd tu dung python trong .venv)"
Write-Host "Ket qua chay thu (bang danh gia): $T\run\eval.md"
