<#
.SYNOPSIS
    1-Click Cross-Platform Live SC2 Engine Parity Check (Linux-trained checkpoint -> Windows SC2 5.0.16 + RTX 4070).
    Must be run in an interactive Windows desktop PowerShell (WinSta0\Default) so SC2_x64.exe can initialize D3D9.
#>
param(
    [int]$Repeats = 2,
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"
$RepoRoot = "D:\Binich\project\SC2BA-Lab"
$EnvRoot = "C:\Users\Binich\.conda\envs\smacv2"
$Py = Join-Path $EnvRoot "python.exe"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = $RepoRoot
$env:SC2PATH = "C:\Program Files (x86)\StarCraft II"
$env:PATH = "$EnvRoot;$EnvRoot\Library\bin;$EnvRoot\Scripts;$env:PATH"
Set-Location $RepoRoot

$OutDir = Join-Path $RepoRoot "hrl_v2\figures\mechanistic_v14_v15\win_live_sc2_parity"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Targets = @(
    @{ Id = "MMM_s303_dyim";    Ckpt = "hrl_v2\runs\v14_dyim_v3\arms\MMM\pool-all9\dyim-v3\seed_303\checkpoint_final.pt" },
    @{ Id = "2s3z_s202_dyim";   Ckpt = "hrl_v2\runs\v14_dyim_v3\arms\2s3z\pool-all9\dyim-v3\seed_202\checkpoint_final.pt" },
    @{ Id = "1c3s5z_s101_dyim"; Ckpt = "hrl_v2\runs\v14_dyim_v3\arms\1c3s5z\pool-all9\dyim-v3\seed_101\checkpoint_final.pt" }
)

$ProbeScript = Join-Path $RepoRoot "hrl_v2\mechanistic_kit\mechanistic_probe.py"
Write-Host "=== DyIM-CHRL Live Windows SC2 (5.0.16) Cross-Platform Frozen Eval ===" -ForegroundColor Cyan
foreach ($t in $Targets) {
    $ckptFull = Join-Path $RepoRoot $t.Ckpt
    Write-Host "`n>>> Probing $($t.Id) on Windows SC2 ($Device, repeats=$Repeats)..." -ForegroundColor Yellow
    & $Py $ProbeScript `
        --arm-id $t.Id --ckpt $ckptFull --out-dir $OutDir --repeats $Repeats --device $Device --expect-base-build 97425
    if ($LASTEXITCODE -ne 0) { throw "Failed on $($t.Id)" }
}
Write-Host "`n=== Completed live Windows SC2 cross-platform parity check -> $OutDir ===" -ForegroundColor Green
