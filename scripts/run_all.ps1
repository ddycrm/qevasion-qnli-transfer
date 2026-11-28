$ErrorActionPreference = "Stop"
$root = "E:\nlp_lab1_qevasion"
$py = "E:\venvs\nlp_lab1\Scripts\python.exe"
$env:HF_HOME = "E:\hf_cache"; $env:HF_HUB_OFFLINE = "1"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
# 保存上一次结果用于复现对比
$prev = Join-Path $root "outputs\run1_tables"
if (-not (Test-Path $prev)) { Copy-Item (Join-Path $root "outputs\tables") $prev -Recurse }
Remove-Item (Join-Path $root "outputs\cache") -Recurse -Force -ErrorAction SilentlyContinue
$t = [Diagnostics.Stopwatch]::StartNew()
foreach ($s in "run_phase1_classical.py", "run_phase2_pretrained.py", "run_phase3_finetune.py", "run_phase4_analysis.py") {
    cmd /c "$py $root\scripts\$s 2>nul" | Out-File -Append -Encoding utf8 (Join-Path $root "outputs\logs\rerun_full.log")
    if ($LASTEXITCODE -ne 0) { throw "$s failed" }
}
"TOTAL_SECONDS=$([math]::Round($t.Elapsed.TotalSeconds,1))" | Out-File -Append -Encoding utf8 (Join-Path $root "outputs\logs\rerun_full.log")
