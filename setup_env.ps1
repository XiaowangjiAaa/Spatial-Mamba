param(
    [string]$Distro = 'Ubuntu-22.04',
    [switch]$WithOpenMMLab,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw 'WSL is unavailable. Install WSL2 and Ubuntu 22.04 first.'
}
$project = $PSScriptRoot
# --exec bypasses the Linux shell, which otherwise treats Windows backslashes
# as escape characters. Forward slashes also avoid native argument ambiguity.
$portableProject = $project.Replace('\', '/')
$linuxProject = (& wsl.exe -d $Distro --exec wslpath -a -u $portableProject | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxProject) { throw 'Cannot access the selected WSL distribution.' }
$script = Join-Path $project 'setup_env_wsl.sh'
if (-not (Test-Path -LiteralPath $script)) { throw "Missing: $script" }
$mode = 'base'
if ($WithOpenMMLab) { $mode = 'openmmlab' }
if ($CheckOnly) { $mode = 'check' }
# Normalize CRLF in a temporary Linux file and preserve stdin for sudo prompts.
$launcher = @'
import pathlib, subprocess, sys, tempfile, os
project, mode = sys.argv[1:]
data = (pathlib.Path(project) / 'setup_env_wsl.sh').read_bytes().replace(bytes([13, 10]), bytes([10]))
fd, name = tempfile.mkstemp(prefix='spatial-mamba-', suffix='.sh')
try:
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
    result = subprocess.call(['bash', name, project, mode])
finally:
    os.unlink(name)
sys.exit(result)
'@
& wsl.exe -d $Distro --exec python3 -c $launcher $linuxProject $mode
if ($LASTEXITCODE -ne 0) { throw 'Environment setup failed. See Spatial-Mamba/setup-logs for details.' }
