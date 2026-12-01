param(
    [string]$RepoRoot = 'D:\Binich\project\SC2BA-Lab',
    [Parameter(Mandatory=$true)][string]$Commit,
    [ValidateRange(1,6)][int]$Workers = 6
)
$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
Set-Location -LiteralPath $RepoRoot
$head = (git rev-parse HEAD).Trim()
if ($Commit -notmatch '^[a-f0-9]{40}$' -or $Commit -ne $head -or (git branch --show-current).Trim() -ne 'codebook-ops-ablation') {
    throw 'Expected the verified full commit on codebook-ops-ablation.'
}
$batch = Join-Path $RepoRoot 'hrl_v2/runs/v18_codebook_ops_ablation'
$versions = Get-Content -LiteralPath (Join-Path $batch 'reproducibility/code_versions.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($versions.feature_branch_commit -ne $Commit -or $versions.live_origin_heads.'refs/heads/codebook-ops-ablation' -ne $Commit) {
    throw 'The GitHub branch and verified local release must match before launch.'
}
foreach ($node in 'cpu','gpu') {
    if (-not $versions.verified_mirrors.$node.EndsWith($Commit)) {throw "Missing Git readback for $node"}
}
$envRoot = 'C:\Users\Binich\.conda\envs\smacv2'
$python = Join-Path $envRoot 'python.exe'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'; $env:PYTHONDONTWRITEBYTECODE='1'
$env:SC2PATH='C:\Program Files (x86)\StarCraft II'
$env:PATH="$envRoot;$envRoot\Library\bin;$envRoot\Scripts;$env:PATH"
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$check = powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoRoot 'bch/run_v11.ps1') -CheckOnly
if ($LASTEXITCODE -ne 0) {throw 'Interactive desktop preflight failed.'}
$desktop = ($check -join "`n") | ConvertFrom-Json
if ($desktop.station -ne 'WinSta0' -or $desktop.desktop -ne 'Default' -or $desktop.input_desktop -ne 'Default') {
    throw 'An interactive WinSta0\Default desktop is required.'
}
$statusPath = Join-Path $batch 'windows_night_status.json'
if (Test-Path -LiteralPath $statusPath) {
    $previous = Get-Content -LiteralPath $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $existing = Get-CimInstance Win32_Process -Filter "ProcessId=$($previous.pid)" -ErrorAction SilentlyContinue
    if ($existing -and $existing.CommandLine.Contains('mechanistic_kit.windows_night_queue queue')) {
        if ($previous.commit -ne $Commit) {throw 'Another release is already training.'}
        Write-Output "Night queue already active, PID $($previous.pid)"
        return
    }
}
$releaseRoot = Join-Path $batch '_deployment/windows'
$snapshot = Join-Path $releaseRoot $Commit
$stamp = Join-Path $snapshot '.source_commit'
if (-not (Test-Path -LiteralPath $stamp)) {
    $null = New-Item -ItemType Directory -Force -Path $releaseRoot
    if (Test-Path -LiteralPath $snapshot) {throw "Incomplete earlier source extraction: $snapshot"}
    $archive = Join-Path $releaseRoot "$Commit.zip"
    $files = @(git ls-tree -r --name-only $Commit | Where-Object {
        $_ -match '^hrl_v2/[^/]+\.py$|^hrl_v2/mechanistic_kit/[^/]+\.py$|^bch/[^/]+\.py$|^bch/(lower_action|upper_state)/.*\.py$|^bch/configs/v10_all13\.json$|^sc2ba/.*\.(py|yaml|yml)$'
    })
    git archive --format=zip "--output=$archive" $Commit -- $files
    if ($LASTEXITCODE -ne 0) {throw 'git archive failed'}
    Expand-Archive -LiteralPath $archive -DestinationPath $snapshot
    $models = Join-Path $RepoRoot 'sc2ba/enemycontrol/models'
    if (-not (Test-Path -LiteralPath $models -PathType Container)) {throw 'Opponent model directory missing'}
    $null = New-Item -ItemType Junction -Path (Join-Path $snapshot 'sc2ba/enemycontrol/models') -Target $models
    [IO.File]::WriteAllText($stamp,$Commit)
}
if ([IO.File]::ReadAllText($stamp).Trim() -ne $Commit) {throw 'Pinned source mismatch'}
$env:PYTHONPATH="$snapshot;$RepoRoot"
$env:HRL_V2_SOURCE_COMMIT=$Commit
$tag=Get-Date -Format yyyyMMdd-HHmmss
$argsList=@('-B','-u','-m','hrl_v2.mechanistic_kit.windows_night_queue','queue','--root',"`"$RepoRoot`"",
            '--snapshot',"`"$snapshot`"",'--commit',$Commit,'--workers',$Workers)
$p=Start-Process -FilePath $python -ArgumentList $argsList -WorkingDirectory $snapshot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $batch "windows_night_$tag.log") -RedirectStandardError (Join-Path $batch "windows_night_$tag.err")
Write-Output "Night supervisor PID $($p.Id), workers $Workers, source $Commit"
