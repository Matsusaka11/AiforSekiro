param(
    [string]$Game = $env:SEKIRO_GAME_DIR,
    [string]$Tools = "$PSScriptRoot\..\.build\weapon-tools"
)
$ErrorActionPreference = 'Stop'
if (-not $Game) {
    $Game = Join-Path -Path ${env:ProgramFiles(x86)} -ChildPath 'Steam\steamapps\common\Sekiro'
}
$work = Join-Path $PSScriptRoot ("..\.build\pose-capture\build-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$sf = Join-Path $Tools 'SoulsFormats.dll'
if ((Get-FileHash -LiteralPath $sf).Hash -ne 'F0C76D4102F7C1164346CF124B3BC8CF90666299C3DCDB953D4C0160B3DEBC24') {
    throw 'This build expects the local Yabber 1.3.1 SoulsFormats library.'
}
if (!(Test-Path -LiteralPath "$Game\oo2core_6_win64.dll")) { throw 'Missing game directory or decoder.' }
$indexes = Get-ChildItem -LiteralPath $Tools -Filter 'Data?.index' -File
if ($indexes.Count -ne 5) { throw 'Five local archive indexes are required.' }
$work = (New-Item -ItemType Directory -Path $work).FullName
Copy-Item -LiteralPath $sf -Destination $work
$indexes | Copy-Item -Destination $work
$oldPath = $env:PATH
function Confirm-PoseCommand {
    if ($LASTEXITCODE -ne 0) { throw "Build or verification failed in $work (exit $LASTEXITCODE)." }
}
try {
    $env:PATH = "$Game;" + $oldPath
    $compilerArgs = @('/nologo','/platform:x64',"/r:$work\SoulsFormats.dll",'/r:System.Numerics.dll')
    & $csc @compilerArgs "/out:$work\Extract.exe" "$Tools\Extract.cs"
    Confirm-PoseCommand
    & "$work\Extract.exe" $Game $work "$PSScriptRoot\assets.txt"
    Confirm-PoseCommand
    $sources = (Get-ChildItem -LiteralPath $PSScriptRoot -File -Filter '*.cs').FullName
    & $csc @compilerArgs "/out:$work\Build.exe" @sources
    Confirm-PoseCommand
    $dest = Join-Path $work 'release'
    & "$work\Build.exe" "$work\original" "$PSScriptRoot\markers.csv" $dest
    Confirm-PoseCommand
    foreach ($name in @('Play.cmd','Play-Rig.cmd','markers.csv')) {
        Copy-Item -LiteralPath "$PSScriptRoot\$name" -Destination $dest
    }
    foreach ($test in @('CheckWolf','CheckCharacters')) {
        & $csc @compilerArgs "/out:$work\$test.exe" "$PSScriptRoot\tests\$test.cs"
        Confirm-PoseCommand
    }
    & "$work\CheckWolf.exe" "$work\original" "$dest\package" "$dest\rig"
    Confirm-PoseCommand
    & "$work\CheckCharacters.exe" "$work\original" $dest
    Confirm-PoseCommand
    & "$work\Build.exe" --check-views $dest "$dest\markers.csv" | Set-Content -Encoding ascii "$dest\views.csv"
    Confirm-PoseCommand
    Write-Host "Validated packages in $dest"
} finally {
    $env:PATH = $oldPath
}
