# ==============================================================================
# Graceful Shutdown Script for Background Services and Cloudflare Tunnels
# ==============================================================================
$ErrorActionPreference = "SilentlyContinue"

Write-Host "Stopping Cloudflare Tunnels and background platform services..." -ForegroundColor Yellow

# Stop Cloudflare, Prometheus, Grafana
Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process -Name "prometheus" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process -Name "grafana-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

# Stop services on port 8000 (FastAPI), 8501 (Streamlit), 3000 (Grafana), 9090 (Prometheus)
foreach ($port in @(8000, 8501, 3000, 9090)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        foreach ($conn in $conns) {
            Write-Host "  Stopping PID $($conn.OwningProcess) on port $port..."
            Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}

# Stop telemetry simulator
Get-WmiObject Win32_Process | Where-Object { $_.CommandLine -like "*simulate_edge_traffic.py*" } | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

Write-Host "All background services and tunnels have been stopped cleanly." -ForegroundColor Green

