# Packs the files the Colab notebook needs into .cache/zor-action-data.zip.
# Upload that zip to Google Drive at MyDrive/zor-action/.
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root '.cache\zor-action-data.zip'
New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
Compress-Archive -Force -DestinationPath $out -Path @(
    (Join-Path $root 'datasets\train.jsonl'),
    (Join-Path $root 'datasets\dev.jsonl'),
    (Join-Path $root 'schemas\system-prompt.txt')
)
Write-Output "wrote $out"
