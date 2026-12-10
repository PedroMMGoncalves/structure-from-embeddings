<#
.SYNOPSIS
Installs the Python environment of structure-from-embeddings with uv and the release lock file.

.DESCRIPTION
Creates <Target>\venv with Python 3.13 (uv fetches it when the machine has
none), installs torch (the CPU or the CUDA build of one pinned version), the
pinned dependencies of the lock file and the package itself, checks that the
package starts, and prints the python.exe to pick in the toolbox tool 0.1 Check Settings.
Running it again updates the same environment. Nothing is installed into
ArcGIS Pro's own Python.

.PARAMETER Target
Folder of the environment, which goes to <Target>\venv. Default:
%LOCALAPPDATA%\structure-from-embeddings, where tool 0.1 looks for it.

.PARAMETER Device
cpu (default) or cuda: the build of torch to install.

.PARAMETER Lock
The lock file of the release. Default: requirements-lock.txt beside this
script, else in the folder above it.

.PARAMETER Package
The wheel of the package, or its source folder. Default: the newest
structure_from_embeddings-*.whl beside this script, else the folder above it.

.PARAMETER Torch
The version of torch, the same for the CPU and the CUDA build. Default: 2.11.0.

.PARAMETER TorchIndex
The package index of the torch build. Default: the CPU or CUDA 12.8 index of
download.pytorch.org.

.PARAMETER DryRun
Print the commands without running them.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File install.ps1 -Device cuda
#>
param(
    [string]$Target = "",
    [ValidateSet("cpu", "cuda")][string]$Device = "cpu",
    [string]$Lock = "",
    [string]$Package = "",
    [string]$Python = "3.13",
    [string]$Torch = "2.11.0",
    [string]$TorchIndex = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$above = Split-Path -Parent $here

if (-not $Target) {
    if (-not $env:LOCALAPPDATA) { throw "LOCALAPPDATA is not set: give -Target" }
    $Target = Join-Path $env:LOCALAPPDATA "structure-from-embeddings"
}
if (-not $Lock) {
    $Lock = @((Join-Path $here "requirements-lock.txt"), (Join-Path $above "requirements-lock.txt")) |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $Lock) { throw "No requirements-lock.txt beside this script or above it: give -Lock" }
}
if (-not $Package) {
    $wheel = Get-ChildItem -Path $here -Filter "structure_from_embeddings-*.whl" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $Package = if ($wheel) { $wheel.FullName } else { $above }
}
if (-not $TorchIndex) {
    $TorchIndex = if ($Device -eq "cuda") { "https://download.pytorch.org/whl/cu128" } else { "https://download.pytorch.org/whl/cpu" }
}
$venv = Join-Path $Target "venv"
$py = Join-Path $venv "Scripts\python.exe"

function Invoke-Step([string]$What, [string[]]$Command) {
    Write-Host "== $What"
    Write-Host ("> " + ($Command -join " "))
    if ($DryRun) { return }
    & $Command[0] $Command[1..($Command.Length - 1)]
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    $hint = 'Install uv first (https://docs.astral.sh/uv/), for example: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    if ($DryRun) { Write-Host "uv: not found. $hint" } else { throw "uv was not found. $hint" }
}

Write-Host "Environment: $venv (Python $Python, torch $Torch for $Device)"
Write-Host "Lock file:   $Lock"
Write-Host "Package:     $Package"
Invoke-Step "Python environment" @("uv", "venv", "--python", $Python, "--allow-existing", $venv)
# torch first: the lock file holds packages that depend on it and must keep this build
Invoke-Step "torch $Torch ($Device)" @("uv", "pip", "install", "--python", $py, "torch==$Torch", "--index-url", $TorchIndex)
Invoke-Step "Pinned dependencies" @("uv", "pip", "install", "--python", $py, "-r", $Lock)
Invoke-Step "Package" @("uv", "pip", "install", "--python", $py, "--no-deps", "--reinstall-package", "structure-from-embeddings", $Package)
Invoke-Step "Check" @($py, "-m", "structure_from_embeddings.cli", "version")

Write-Host ""
Write-Host "Python environment: $py"
Write-Host "In ArcGIS Pro, run 0.1 Check Settings with this python.exe."
