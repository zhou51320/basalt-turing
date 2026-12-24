param(
    [string]$Destination = (Join-Path (Get-Location).Path 'models\qwen4-q4xl'),
    [switch]$IncludeVision,
    [switch]$DownloadOnly,
    [switch]$ForceConvert
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$Destination = [System.IO.Path]::GetFullPath($Destination)
$Ready = Join-Path $Destination 'ubuntu-ready'
$ModelRepository = 'unsloth/Qwen4-35B-A3B-GGUF'
$PleRepository = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
$TokenizerRepository = 'Qwen/Qwen4-35B-A3B'
$ModelFiles = @(
    'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
    'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf',
    'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'
)
$TokenizerFiles = @('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.jinja')

if (-not $DownloadOnly -and (Test-Path -LiteralPath $Ready)) {
    if ((Test-Path -LiteralPath (Join-Path $Ready 'PREPARED.txt')) -and -not $ForceConvert) {
        Write-Host "Ubuntu-ready output already exists: $Ready"
        Write-Host 'Use -ForceConvert to rebuild it; the existing directory will be retained as a timestamped backup.'
        exit 0
    }
    if (-not $ForceConvert) {
        throw "An incomplete ubuntu-ready directory already exists at $Ready. Use -ForceConvert to rebuild it; the existing directory will be retained as a backup."
    }
}

New-Item -ItemType Directory -Force -Path $Destination | Out-Null

function Save-HuggingFaceFile {
    param(
        [Parameter(Mandatory = $true)][string]$Repository,
        [Parameter(Mandatory = $true)][string]$Path,
        [string]$LocalPath = $Path
    )

    $output = Join-Path $Destination ($LocalPath -replace '/', '\')
    $parent = Split-Path -Parent $output
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    if (Test-Path -LiteralPath $output -PathType Leaf) {
        Write-Host "Already present: $output"
        return
    }

    $partial = "$output.partial"
    $urls = @(
        "https://hf-mirror.com/$Repository/resolve/main/$Path",
        "https://huggingface.co/$Repository/resolve/main/$Path"
    )

    foreach ($url in $urls) {
        Write-Host "Downloading $Path"
        & curl.exe --fail --location --retry 8 --retry-delay 2 --retry-all-errors `
            --connect-timeout 30 --continue-at - --output $partial $url
        if ($LASTEXITCODE -eq 0) {
            Move-Item -LiteralPath $partial -Destination $output
            return
        }
        Write-Warning "Download failed from $url; trying the next source. Partial data is kept for resume."
    }

    throw "Could not download $Path. The partial file, if any, remains at $partial."
}

foreach ($file in $ModelFiles) {
    Save-HuggingFaceFile -Repository $ModelRepository -Path $file
}
Save-HuggingFaceFile -Repository $PleRepository -Path 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf'
foreach ($file in $TokenizerFiles) {
    Save-HuggingFaceFile -Repository $TokenizerRepository -Path "tokenizer-compat/$file" -LocalPath "tokenizer/$file"
}
if ($IncludeVision) {
    Save-HuggingFaceFile -Repository $ModelRepository -Path 'mmproj-F16.gguf'
}

$sourceFiles = @(
    (Join-Path $Destination 'UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'),
    (Join-Path $Destination 'UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf'),
    (Join-Path $Destination 'MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf'),
    (Join-Path $Destination 'ngram\Qwen4-35B-A3B-ngram-BF16.gguf')
)
foreach ($file in $TokenizerFiles) {
    $sourceFiles += (Join-Path $Destination "tokenizer\$file")
}
if ($IncludeVision) { $sourceFiles += (Join-Path $Destination 'mmproj-F16.gguf') }
foreach ($file in $sourceFiles) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Required download is missing: $file" }
}

$hashes = foreach ($file in $sourceFiles) {
    $relative = $file.Substring($Destination.Length).TrimStart([char[]]@(92, 47)) -replace '\\', '/'
    $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $relative"
}
$hashes | Set-Content -LiteralPath (Join-Path $Destination 'SOURCE_SHA256SUMS.txt') -Encoding Ascii
Write-Host "Source download hashes: $(Join-Path $Destination 'SOURCE_SHA256SUMS.txt')"

if ($DownloadOnly) {
    Write-Host "Downloads are ready in $Destination. Conversion was skipped by -DownloadOnly."
    exit 0
}

$baseVocabCandidates = @(
    (Join-Path (Split-Path -Parent $PSScriptRoot) 'src\models\qwen4exp\tp2\data\draft_vocab_en.bin'),
    (Join-Path (Split-Path -Parent $PSScriptRoot) 'data\draft_vocab_en.bin')
)
$baseVocab = $baseVocabCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $baseVocab) {
    throw 'Could not find draft_vocab_en.bin beside the repository or in data/. Run this script from a full checkout or the offline bundle.'
}

$basePython = $null
$basePythonPrefix = @()
if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3.12 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>$null
    if ($LASTEXITCODE -eq 0) {
        $basePython = 'py.exe'
        $basePythonPrefix = @('-3.12')
    }
}
if (-not $basePython -and (Get-Command python.exe -ErrorAction SilentlyContinue)) {
    & python.exe -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>$null
    if ($LASTEXITCODE -eq 0) { $basePython = 'python.exe' }
}
if (-not $basePython) {
    throw 'Python 3.12 or newer is required for conversion. Install Python 3.12 and rerun this script.'
}

$venv = Join-Path $Destination '.convert-venv'
$venvPython = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    & $basePython @basePythonPrefix -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the local conversion virtual environment.' }
}
& $venvPython -c 'import numpy' 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing NumPy into the destination-local conversion environment...'
    & $venvPython -m pip install --disable-pip-version-check numpy
    if ($LASTEXITCODE -ne 0) { throw 'Could not install NumPy into .convert-venv.' }
}

$convertDir = Join-Path $PSScriptRoot 'convert'
$modelShard1 = Join-Path $Destination 'UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
$modelShard2 = Join-Path $Destination 'UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf'
$mtpGguf = Join-Path $Destination 'MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf'
$pleGguf = Join-Path $Destination 'ngram\Qwen4-35B-A3B-ngram-BF16.gguf'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$staging = Join-Path $Destination ".ubuntu-ready-staging-$stamp"
New-Item -ItemType Directory -Path $staging | Out-Null

try {
    $draftVocab = Join-Path $staging 'draft_vocab.bin'
    Write-Host 'Building an English plus CJK MTP draft vocabulary...'
    & $venvPython (Join-Path $convertDir 'draft_vocab.py') `
        --gguf $modelShard1 --base $baseVocab --add cjk --out $draftVocab
    if ($LASTEXITCODE -ne 0) { throw 'draft_vocab.py failed.' }

    $native = Join-Path $staging 'split-native-q4xl-bf16ple.gguf'
    Write-Host 'Converting both Q4_K_XL GGUF shards and appending the BF16 PLE table...'
    & $venvPython (Join-Path $convertDir 'qwen4_split_native.py') `
        --gguf $modelShard1 --gguf-shard $modelShard2 --ple-gguf $pleGguf --out $native
    if ($LASTEXITCODE -ne 0) { throw 'qwen4_split_native.py failed.' }

    $mtpOut = Join-Path $staging 'mtp-bf16\rt-lr288-v2'
    Write-Host 'Converting the Q8_0 MTP checkpoint and copying draft_vocab.bin into its runtime directory...'
    & $venvPython (Join-Path $convertDir 'qwen4_mtp_lr288.py') `
        --gguf $mtpGguf --vocab $draftVocab --out $mtpOut
    if ($LASTEXITCODE -ne 0) { throw 'qwen4_mtp_lr288.py failed.' }
    foreach ($name in @('dense.bin', 'dense.txt', 'experts-q4_0.bin', 'experts.txt', 'draft_vocab.bin')) {
        if (-not (Test-Path -LiteralPath (Join-Path $mtpOut $name) -PathType Leaf)) {
            throw "MTP conversion did not produce $name."
        }
    }

    Copy-Item -LiteralPath (Join-Path $Destination 'tokenizer') -Destination (Join-Path $staging 'tokenizer') -Recurse
    if ($IncludeVision) {
        Copy-Item -LiteralPath (Join-Path $Destination 'mmproj-F16.gguf') -Destination (Join-Path $staging 'mmproj-F16.gguf')
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'run_qwen4_q4xl_tp2.sh') -Destination (Join-Path $staging 'run-tp2.sh')

    $includeVisionLine = if ($IncludeVision) { 'Optional vision projector: mmproj-F16.gguf is included.' } else { 'Vision projector: not included; use -IncludeVision to download it.' }
    @"
Basalt TP2 Qwen4-35B-A3B Q4_K_XL model directory

This directory was prepared on Windows for Ubuntu x86_64. Copy the whole ubuntu-ready
directory to Ubuntu. It contains the converted model weights and MTP runtime data;
the basalt-tp2 executable must be installed separately and available on PATH, or set
BASALT_TP2_BIN to its path.

Files:
  split-native-q4xl-bf16ple.gguf       Q4_K_XL trunk plus BF16 PLE table
  mtp-bf16/rt-lr288-v2/                MTP runtime files, including draft_vocab.bin
  tokenizer/                           Qwen tokenizer and chat template files
  run-tp2.sh                           Ubuntu launcher for basalt-tp2 --serve
  draft_vocab.bin                      English base plus CJK draft token IDs
  $includeVisionLine

Run on Ubuntu:
  chmod +x run-tp2.sh
  CUDA_VISIBLE_DEVICES=0,1 ./run-tp2.sh

The launcher defaults to a 1,048,576 token context, speculative depth 3, n-gram
lookup 15, 4096 MiB conversation cache, and batch size 1. Override these with
MAX_CONTEXT, SPEC, LOOKUP, CONVERSATION_CACHE_MIB, and BATCH environment variables.
Set ENABLE_VISION=1 to enable the TP2 vision protocol when using the vision sidecar.

The BF16 PLE table is appended to the split-native GGUF and is the highest precision
table supported by this TP2 engine. The MTP runtime includes a CJK-expanded draft
vocabulary so Chinese tokens can be proposed by MTP.
"@ | Set-Content -LiteralPath (Join-Path $staging 'README.txt') -Encoding UTF8

    @"
Prepared on: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')
Source: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL plus ISTA-DASLab BF16 PLE
Runtime: basalt-tp2 (sm_75), Qwen4-35B-A3B TP2
"@ | Set-Content -LiteralPath (Join-Path $staging 'PREPARED.txt') -Encoding UTF8
    $preparedHashLines = foreach ($file in Get-ChildItem -LiteralPath $staging -File -Recurse | Sort-Object FullName) {
        $relative = $file.FullName.Substring($staging.Length).TrimStart([char[]]@(92, 47)) -replace '\\', '/'
        $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $relative"
    }
    $preparedHashLines | Set-Content -LiteralPath (Join-Path $staging 'SHA256SUMS.txt') -Encoding Ascii

    if (Test-Path -LiteralPath $Ready) {
        $backup = Join-Path $Destination "ubuntu-ready.backup-$stamp"
        Move-Item -LiteralPath $Ready -Destination $backup
        Write-Host "Previous output retained at $backup"
    }
    Move-Item -LiteralPath $staging -Destination $Ready
    Write-Host "Ubuntu-ready model directory created: $Ready"
    Write-Host 'Copy that directory to Ubuntu, then run ./run-tp2.sh.'
}
catch {
    if (Test-Path -LiteralPath $staging) {
        $failed = Join-Path $Destination ".ubuntu-ready-failed-$stamp"
        Move-Item -LiteralPath $staging -Destination $failed
        Write-Warning "Incomplete conversion files were retained at $failed"
    }
    throw
}
