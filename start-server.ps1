param(
    [string]$BindAddress = "0.0.0.0",
    [ValidateRange(1, 65535)]
    [int]$Port = 8005
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$app = Join-Path $root "app.py"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project Python not found: $python"
}

function Get-LaunchSetting([string]$Name, [string]$Default) {
    $explicit = [Environment]::GetEnvironmentVariable($Name)
    if ($explicit) { return $explicit }
    $settingsFile = Join-Path $root "server-settings.json"
    if (Test-Path -LiteralPath $settingsFile) {
        $settings = Get-Content -LiteralPath $settingsFile -Raw | ConvertFrom-Json
        $property = $settings.PSObject.Properties[$Name]
        if ($property -and $property.Value) { return [string]$property.Value }
    }
    $envFile = Join-Path $root ".env"
    if (Test-Path -LiteralPath $envFile) {
        foreach ($line in Get-Content -LiteralPath $envFile) {
            if ($line -match ("^\s*" + [regex]::Escape($Name) + "\s*=(.*)$")) {
                return $Matches[1].Trim().Trim('"', "'")
            }
        }
    }
    return $Default
}

function Convert-WslPath([string]$Value) {
    if ($Value -match '^/mnt/([a-zA-Z])/(.*)$') {
        $candidate = $Matches[1].ToUpper() + ':\' + $Matches[2].Replace('/', '\')
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    return $Value
}

# Translate equivalent WSL paths only when the caller did not set a launch override.
foreach ($name in @("HF_HOME", "OLLAMA_MODELS_DIR")) {
    if (-not [Environment]::GetEnvironmentVariable($name)) {
        $value = Get-LaunchSetting $name ""
        $translated = Convert-WslPath $value
        if ($translated -ne $value) { [Environment]::SetEnvironmentVariable($name, $translated) }
    }
}

$threeDUrl = Get-LaunchSetting "THREED_SERVER_URL" "http://127.0.0.1:8768"
$localThreeD = $threeDUrl.TrimEnd('/') -eq "http://127.0.0.1:8768"
$threeDPython = Join-Path $env:LOCALAPPDATA "PrivateAI\TripoSR\runtime\Scripts\python.exe"
$threeDSource = Join-Path $env:LOCALAPPDATA "PrivateAI\TripoSR\source"
$threeDService = Join-Path $root "scripts\triposr-service.py"
$threeDLog = Join-Path $env:LOCALAPPDATA "PrivateAI\TripoSR\service.log"
$threeDModel = ""
$manifest = Join-Path $root "models_manifest.json"
if ($localThreeD -and (Test-Path -LiteralPath $manifest)) {
    $entries = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
    $entry = $entries.PSObject.Properties["stabilityai/TripoSR"]
    if ($entry -and $entry.Value.local_path) { $threeDModel = [string]$entry.Value.local_path }
}
$threeDHome = Convert-WslPath (Get-LaunchSetting "HF_HOME" (Join-Path $HOME "ai-server-models"))
if ($localThreeD -and -not $threeDModel) {
    $snapshots = Join-Path $threeDHome "hub\models--stabilityai--TripoSR\snapshots"
    if (Test-Path -LiteralPath $snapshots) {
        $snapshot = Get-ChildItem -LiteralPath $snapshots -Directory |
            Where-Object { (Test-Path -LiteralPath (Join-Path $_.FullName "config.yaml")) -and
                           (Test-Path -LiteralPath (Join-Path $_.FullName "model.ckpt")) } |
            Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($snapshot) { $threeDModel = $snapshot.FullName }
    }
}
$threeDInstalled = $localThreeD -and (Test-Path -LiteralPath $threeDPython -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $threeDSource "run.py") -PathType Leaf) -and
    $threeDModel -and (Test-Path -LiteralPath (Join-Path $threeDModel "config.yaml") -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $threeDModel "model.ckpt") -PathType Leaf)
$threeDRunning = $false
if ($threeDInstalled) {
    $threeDListeners = @(Get-NetTCPConnection -LocalPort 8768 -State Listen -ErrorAction SilentlyContinue)
    if ($threeDListeners.Count) {
        foreach ($listener in $threeDListeners) {
            $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
            if (-not $owner -or -not $owner.CommandLine -or -not $owner.CommandLine.Contains($threeDService)) {
                throw "Port 8768 is owned by an unrelated process; no process was stopped."
            }
        }
        try {
            $threeDHealth = Invoke-RestMethod -Uri "http://127.0.0.1:8768/health" -TimeoutSec 5
            if ($threeDHealth.detail -ne "ready") { throw "Unexpected 3D service health response." }
            if ($null -eq $threeDHealth.busy) {
                throw "The 3D service does not report activity; stop the old service before restarting."
            }
            if ($threeDHealth.busy) { throw "The 3D service is processing an image." }
            $threeDRunning = $true
        } catch {
            throw "The existing 3D service is not ready; no process was stopped. $($_.Exception.Message)"
        }
    }
}

$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count -gt 0) {
    $processIds = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($processId in $processIds) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $processId"
        if (-not $process -or -not $process.CommandLine -or
            -not $process.CommandLine.Contains($app)) {
            throw "Port $Port is owned by process $processId, which is not identifiable as this project's server. No process was stopped."
        }
    }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
    } catch {
        throw "Cannot check server activity on port $Port; no process was stopped. $($_.Exception.Message)"
    }
    if ($health.infer_active -or $health.scene_evaluation_active -or $health.pipeline_active -or $health.downloads_active -gt 0 -or $health.downloads_queued -gt 0) {
        throw "Server has active inference, 3D pipelines, evaluations or pull jobs; wait for them before restarting."
    }
    foreach ($processId in $processIds) {
        Stop-Process -Id $processId
    }
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 500
    }
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $Port did not become available."
    }
}

$arguments = @("`"$app`"", "--host", $BindAddress, "--port", "$Port")
$server = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru
$deadline = (Get-Date).AddSeconds(120)
$serverReady = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
        if ($health.status) {
            Write-Host "Server ready on $BindAddress`:$Port (PID $($server.Id); health: $($health.status))."
            $serverReady = $true
            break
        }
    } catch {
        if ($server.HasExited) { throw "Server process exited before becoming ready." }
    }
}
if (-not $serverReady) { throw "Server did not become healthy within 120 seconds; inspect the server logs." }

if (-not $localThreeD) {
    Write-Host "Using configured image-to-3D service: $threeDUrl"
} elseif (-not $threeDInstalled) {
    Write-Warning "TripoSR runtime or pulled snapshot not found; image-to-3D is unavailable."
} elseif ($threeDRunning) {
    Write-Host "TripoSR service already running on 127.0.0.1:8768."
} else {
    $oldHfHome = $env:HF_HOME
    try {
        $env:HF_HOME = $threeDHome
        $threeDArguments = @("`"$threeDService`"", "--source", "`"$threeDSource`"", "--model",
                             "`"$threeDModel`"", "--port", "8768", "--log-file", "`"$threeDLog`"")
        $threeDProcess = Start-Process -FilePath $threeDPython -ArgumentList $threeDArguments `
            -WorkingDirectory $root -WindowStyle Hidden -PassThru
    } finally {
        $env:HF_HOME = $oldHfHome
    }
    $deadline = (Get-Date).AddSeconds(30)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 1
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:8768/health" -TimeoutSec 2
            if ($health.detail -eq "ready") { $ready = $true; break }
        } catch {
            if ($threeDProcess.HasExited) { throw "TripoSR service exited; inspect $threeDLog." }
        }
    }
    if (-not $ready) { throw "TripoSR service did not become ready; inspect $threeDLog." }
    Write-Host "TripoSR service ready on 127.0.0.1:8768 (PID $($threeDProcess.Id))."
}
