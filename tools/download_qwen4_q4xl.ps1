param(
    [string]$Destination = (Join-Path (Get-Location).Path 'models\qwen4-q4xl'),
    [switch]$IncludeVision
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$Destination = [System.IO.Path]::GetFullPath($Destination)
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

$ggufRepository = 'unsloth/Qwen4-35B-A3B-GGUF'
$modelFiles = @(
    'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
    'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf',
    'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'
)
if ($IncludeVision) {
    $modelFiles += 'mmproj-F16.gguf'
}

foreach ($file in $modelFiles) {
    Save-HuggingFaceFile -Repository $ggufRepository -Path $file
}

$pleRepository = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
Save-HuggingFaceFile -Repository $pleRepository -Path 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf'

$tokenizerRepository = 'Qwen/Qwen4-35B-A3B'
foreach ($file in @('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.jinja')) {
    Save-HuggingFaceFile -Repository $tokenizerRepository -Path "tokenizer-compat/$file" -LocalPath "tokenizer/$file"
}

$hashes = Get-ChildItem -LiteralPath $Destination -File -Recurse |
    Where-Object { $_.Name -ne 'SHA256SUMS.txt' -and $_.Name -notlike '*.partial' } |
    ForEach-Object {
        $relative = $_.FullName.Substring($Destination.Length).TrimStart([char[]]@(92, 47)) -replace '\', '/'
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $relative"
    }
$hashes | Set-Content -LiteralPath (Join-Path $Destination 'SHA256SUMS.txt') -Encoding Ascii

Write-Host "Q4_K_XL model and TP2 assets are ready in $Destination"
Write-Host 'SHA256SUMS.txt records local hashes for transfer checks.'
Write-Host 'The separate BF16 PLE table is the highest precision supported by this TP2 engine.'
Write-Host 'Convert the model and MTP with tools/convert before TP2 use.'
