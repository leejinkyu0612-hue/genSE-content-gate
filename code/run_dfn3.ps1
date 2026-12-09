# DeepFilterNet3 (deep-filter 0.5.6 binary, default settings) on the analysis subset
$data = $env:SE_DATA
$out = Join-Path $data 'enh_dfn3'
New-Item -ItemType Directory $out -Force | Out-Null
$sub = Get-Content (Join-Path $data 'subset.json') -Raw | ConvertFrom-Json
$files = $sub | ForEach-Object { Join-Path $data "inputs\$_" }
$t0 = Get-Date
for ($i = 0; $i -lt $files.Count; $i += 20) {
  $batch = $files[$i..([Math]::Min($i + 19, $files.Count - 1))]
  & (Join-Path $env:SE_TOOLS 'deep-filter.exe') -o $out @batch 2>&1 | Out-Null
}
"dfn3 done $((Get-ChildItem $out -Filter *.wav).Count) files in $(((Get-Date)-$t0).TotalSeconds) s" | Tee-Object (Join-Path $out '_timing.txt')

