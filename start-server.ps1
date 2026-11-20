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
    if ($health.infer_active -or $health.scene_evaluation_active -or $health.downloads_active -gt 0 -or $health.downloads_queued -gt 0) {
        throw "Server has active inference, 3D evaluations or pull jobs; wait for them before restarting."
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
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
        if ($health.status) {
            Write-Host "Server ready on $BindAddress`:$Port (PID $($server.Id); health: $($health.status))."
            return
        }
    } catch {
        if ($server.HasExited) { throw "Server process exited before becoming ready." }
    }
}
throw "Server did not become healthy within 120 seconds; inspect the server logs."
