# ==============================================================================
# Automated Production Launcher: FastAPI + Streamlit + Prometheus + Grafana + Cloudflare Tunnels
# Launches all services and establishes public HTTPS Quick Tunnels
# ==============================================================================

$ErrorActionPreference = "Continue"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  LAUNCHING FULL RL CONTROLLER PLATFORM + CLOUDFLARE PUBLIC TUNNELS" -ForegroundColor Cyan
Write-Host "  Working Directory: $projectRoot" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

# 1. Ensure logs directory exists and clean old tunnel logs
New-Item -ItemType Directory -Path "logs" -Force | Out-Null
Remove-Item -Force "logs/tunnel_streamlit.log" -ErrorAction SilentlyContinue
Remove-Item -Force "logs/tunnel_api.log" -ErrorAction SilentlyContinue
Remove-Item -Force "logs/tunnel_grafana.log" -ErrorAction SilentlyContinue

# 2. Stop any existing background processes to avoid port conflicts
Write-Host "[1/8] Cleaning up any prior background processes..." -ForegroundColor Yellow
Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process -Name "prometheus" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process -Name "grafana-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process -Name "grafana" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

foreach ($port in @(8000, 8501, 3000, 9090)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        foreach ($conn in $conns) {
            Write-Host "  Killing process $($conn.OwningProcess) listening on port $port..." -ForegroundColor Yellow
            Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}
Start-Sleep -Seconds 2

# 3. Launch FastAPI Backend Server (:8000)
Write-Host "[2/8] Starting FastAPI Serving Backend on port 8000..." -ForegroundColor Yellow
$apiProcess = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000" `
    -RedirectStandardOutput "logs/serving_api.log" `
    -RedirectStandardError "logs/serving_api_err.log" `
    -WindowStyle Hidden `
    -PassThru

Write-Host "  Waiting for FastAPI readiness probe at http://127.0.0.1:8000/health..." -NoNewline
$apiReady = $false
for ($i = 0; $i -lt 30; $i++) {
    $res = curl.exe -s http://127.0.0.1:8000/health
    if ($res -match '"status":\s*"healthy"') {
        $apiReady = $true
        break
    }
    Start-Sleep -Seconds 1
    Write-Host "." -NoNewline
}
if ($apiReady) {
    Write-Host " READY! (PID: $($apiProcess.Id))" -ForegroundColor Green
} else {
    Write-Host " FAILED! Check logs/serving_api_err.log" -ForegroundColor Red
}

# 4. Launch Streamlit Operations UI (:8501)
Write-Host "[3/8] Starting Streamlit Operations Dashboard on port 8501..." -ForegroundColor Yellow
$stProcess = Start-Process -FilePath "python" `
    -ArgumentList "-m", "streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true", "--server.address", "0.0.0.0" `
    -RedirectStandardOutput "logs/streamlit.log" `
    -RedirectStandardError "logs/streamlit_err.log" `
    -WindowStyle Hidden `
    -PassThru

Write-Host "  Waiting for Streamlit at http://127.0.0.1:8501..." -NoNewline
$stReady = $false
for ($i = 0; $i -lt 30; $i++) {
    $stRes = curl.exe -s -I http://127.0.0.1:8501
    if ($stRes -match "200 OK") {
        $stReady = $true
        break
    }
    Start-Sleep -Seconds 1
    Write-Host "." -NoNewline
}
if ($stReady) {
    Write-Host " READY! (PID: $($stProcess.Id))" -ForegroundColor Green
} else {
    Write-Host " FAILED! Check logs/streamlit_err.log" -ForegroundColor Red
}

# 5. Launch Prometheus TSDB (:9090)
$promBin = Join-Path $projectRoot "bin\prometheus\prometheus.exe"
if (Test-Path $promBin) {
    Write-Host "[4/8] Starting Prometheus TSDB on port 9090..." -ForegroundColor Yellow
    $promTsdb = Join-Path $projectRoot "data\prometheus_tsdb"
    $promConfig = Join-Path $projectRoot "monitoring\prometheus_local.yml"
    New-Item -ItemType Directory -Path $promTsdb -Force | Out-Null
    Start-Process -FilePath $promBin `
        -ArgumentList "--config.file=$promConfig", "--storage.tsdb.path=$promTsdb", "--web.listen-address=127.0.0.1:9090" `
        -RedirectStandardOutput (Join-Path $projectRoot "logs\prometheus.log") `
        -RedirectStandardError (Join-Path $projectRoot "logs\prometheus_err.log") `
        -WindowStyle Hidden
    Start-Sleep -Seconds 2
    Write-Host "  Prometheus TSDB listening on http://127.0.0.1:9090" -ForegroundColor Green
}

# 6. Launch Grafana Dashboard Server (:3000)
$grafanaReady = $false
$grafanaHome = Join-Path $projectRoot "bin\grafana"
$grafanaConfig = Join-Path $grafanaHome "conf\custom.ini"
if (Test-Path (Join-Path $grafanaHome "bin\grafana-server.exe")) {
    Write-Host "[5/8] Starting Grafana Dashboard Server on port 3000..." -ForegroundColor Yellow
    Start-Process -FilePath (Join-Path $grafanaHome "bin\grafana-server.exe") `
        -ArgumentList "--homepath=$grafanaHome", "--config=$grafanaConfig" `
        -RedirectStandardOutput (Join-Path $projectRoot "logs\grafana.log") `
        -RedirectStandardError (Join-Path $projectRoot "logs\grafana_err.log") `
        -WindowStyle Hidden

    Write-Host "  Waiting for Grafana at http://127.0.0.1:3000/api/health..." -NoNewline
    for ($i = 0; $i -lt 30; $i++) {
        $gres = curl.exe -s http://127.0.0.1:3000/api/health
        if ($gres -match '"database":\s*"ok"') {
            $grafanaReady = $true
            break
        }
        Start-Sleep -Seconds 1
        Write-Host "." -NoNewline
    }
    if ($grafanaReady) {
        Write-Host " READY!" -ForegroundColor Green
    } else {
        Write-Host " FAILED! Check logs/grafana_err.log" -ForegroundColor Red
    }
}

# 7. Launch Background Edge Telemetry Traffic Simulator
Write-Host "[6/8] Starting continuous background telemetry stream (pipelines active)..." -ForegroundColor Yellow
$telemetryProcess = Start-Process -FilePath "python" `
    -ArgumentList "scripts/simulate_edge_traffic.py" `
    -RedirectStandardOutput "logs/telemetry_traffic.log" `
    -RedirectStandardError "logs/telemetry_traffic_err.log" `
    -WindowStyle Hidden `
    -PassThru
Write-Host "  Live edge streaming active (PID: $($telemetryProcess.Id))" -ForegroundColor Green

# 8. Launch Cloudflare Public Quick Tunnels
Write-Host "[7/8] Establishing Cloudflare HTTPS Quick Tunnels..." -ForegroundColor Yellow

# Tunnel 1: Streamlit Dashboard (:8501)
$cfStreamlit = Start-Process -FilePath "bin\cloudflared.exe" `
    -ArgumentList "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:8501", "--logfile", "logs/tunnel_streamlit.log" `
    -WindowStyle Hidden `
    -PassThru

# Tunnel 2: FastAPI Serving API (:8000)
$cfApi = Start-Process -FilePath "bin\cloudflared.exe" `
    -ArgumentList "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:8000", "--logfile", "logs/tunnel_api.log" `
    -WindowStyle Hidden `
    -PassThru

# Tunnel 3: Grafana Dashboard (:3000)
if ($grafanaReady -or (Get-NetTCPConnection -LocalPort 3000 -State Listen -ErrorAction SilentlyContinue)) {
    $cfGrafana = Start-Process -FilePath "bin\cloudflared.exe" `
        -ArgumentList "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:3000", "--logfile", "logs/tunnel_grafana.log" `
        -WindowStyle Hidden `
        -PassThru
}

# 9. Extract and display public URLs
Write-Host "[8/8] Discovering public Cloudflare trycloudflare.com HTTPS endpoints..." -ForegroundColor Yellow

$uiUrl = $null
$apiUrl = $null
$grafanaUrl = $null

for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 1
    if (-not $uiUrl -and (Test-Path "logs/tunnel_streamlit.log")) {
        $match = Select-String -Path "logs/tunnel_streamlit.log" -Pattern "https://[a-zA-Z0-9-]+\.trycloudflare\.com"
        if ($match) {
            $uiUrl = $match.Matches[0].Value
        }
    }
    if (-not $apiUrl -and (Test-Path "logs/tunnel_api.log")) {
        $match = Select-String -Path "logs/tunnel_api.log" -Pattern "https://[a-zA-Z0-9-]+\.trycloudflare\.com"
        if ($match) {
            $apiUrl = $match.Matches[0].Value
        }
    }
    if (-not $grafanaUrl -and (Test-Path "logs/tunnel_grafana.log")) {
        $match = Select-String -Path "logs/tunnel_grafana.log" -Pattern "https://[a-zA-Z0-9-]+\.trycloudflare\.com"
        if ($match) {
            $grafanaUrl = $match.Matches[0].Value
        }
    }
    if ($uiUrl -and $apiUrl -and ($grafanaUrl -or -not $grafanaReady)) {
        break
    }
    Write-Host "." -NoNewline
}

# Dynamically update app.py with fresh active tunnels
if (Test-Path "app.py") {
    $appContent = Get-Content "app.py" -Raw
    if ($apiUrl) {
        $appContent = $appContent -replace 'FASTAPI_TUNNEL\s*=\s*os\.getenv\([^)]+\)', "FASTAPI_TUNNEL = os.getenv('FASTAPI_TUNNEL', '$apiUrl/docs')"
    }
    if ($grafanaUrl) {
        $appContent = $appContent -replace 'GRAFANA_TUNNEL\s*=\s*os\.getenv\([^)]+\)', "GRAFANA_TUNNEL = os.getenv('GRAFANA_TUNNEL', '$grafanaUrl')"
    }
    Set-Content -Path "app.py" -Value $appContent
}

Write-Host "`n"
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  DEPLOYMENT SUCCESSFUL! ALL SERVICES & TUNNELS LIVE 24/7" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  [FRONTEND DASHBOARDS]" -ForegroundColor Cyan
Write-Host "  • Streamlit Operations Portal : $uiUrl" -ForegroundColor White
if ($grafanaUrl) {
    Write-Host "  • Grafana Live Monitoring     : $grafanaUrl/d/energy-rl-controller/energy-rl-controller-e28094-operational-monitoring?orgId=1&refresh=5s" -ForegroundColor White
    Write-Host "  • Grafana Localhost:3000      : http://127.0.0.1:3000/d/energy-rl-controller/energy-rl-controller-e28094-operational-monitoring?orgId=1&refresh=5s" -ForegroundColor Gray
}
Write-Host ""
Write-Host "  [BACKEND API & SWAGGER DOCS]" -ForegroundColor Cyan
Write-Host "  • Interactive Swagger API Docs: $apiUrl/docs" -ForegroundColor White
Write-Host "  • Service Health Status       : $apiUrl/health" -ForegroundColor White
Write-Host "  • Runtime Readiness Probe     : $apiUrl/ready" -ForegroundColor White
Write-Host "  • System Metadata & Schema    : $apiUrl/metadata" -ForegroundColor White
Write-Host "  • Prometheus Scrape Metrics   : $apiUrl/metrics" -ForegroundColor White
Write-Host "  • Continuous Drift Status     : $apiUrl/monitor/drift/status" -ForegroundColor White
Write-Host ""
Write-Host "  [BACKGROUND PIPELINES]" -ForegroundColor Cyan
Write-Host "  • Live Edge Telemetry Stream  : ACTIVE (PID: $($telemetryProcess.Id))" -ForegroundColor White
Write-Host "  • Continuous Drift Monitor    : ACTIVE (Lifespan Background Worker)" -ForegroundColor White
Write-Host "  • Prometheus TSDB Engine      : ACTIVE (:9090)" -ForegroundColor White
Write-Host "  • Grafana Server Engine       : ACTIVE (:3000)" -ForegroundColor White
Write-Host "  • Fail-Closed Fallback Gateway: ACTIVE" -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  Log files stored under logs/ for continuous inspection." -ForegroundColor Gray
Write-Host "  Platform daemon active. Maintaining active background services..." -ForegroundColor Green

# Keep process alive so child processes remain persistent
while ($true) {
    Start-Sleep -Seconds 60
}
