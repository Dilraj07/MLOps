#!/usr/bin/env bash
# ==============================================================================
# Automated Background Service Setup for 24/7 Operations (Option B)
# Automatically boots Docker Compose Stack, Cloudflare Tunnels, and Prefect Worker.
# ==============================================================================
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

echo "======================================================================"
echo "  SETTING UP AUTOMATED 24/7 SERVICES (OPTION B)"
echo "  Working Directory: $DIR"
echo "======================================================================"

# 1. Start Docker Compose Stack (5 microservices)
echo "[1/4] Starting Docker Compose production stack..."
docker compose up -d

# 2. Verify controller-api health
echo "[2/4] Verifying controller-api readiness on :8000..."
until curl -sf http://localhost:8000/ready > /dev/null 2>&1; do
    printf '.'
    sleep 2
done
echo " Controller API is healthy!"

# 3. Register & Start Prefect Cloud Scheduled Worker
echo "[3/4] Ensuring Prefect Cloud automated monitoring deployments are active..."
if [ -f .env ]; then
    export PREFECT_API_KEY=$(grep PREFECT_API_KEY .env | cut -d '=' -f2 | tr -d ' ')
    export PREFECT_API_URL=$(grep PREFECT_API_URL .env | cut -d '=' -f2 | tr -d ' ')
    .venv/bin/python scripts/deploy_prefect_monitoring.py
fi

# 4. Launch Cloudflare Quick Tunnels
echo "[4/4] Launching Cloudflare public HTTPS tunnels..."
mkdir -p logs
nohup bin/cloudflared tunnel --url http://localhost:8501 > logs/tunnel_streamlit.log 2>&1 &
nohup bin/cloudflared tunnel --url http://localhost:3000 > logs/tunnel_grafana.log 2>&1 &
nohup bin/cloudflared tunnel --url http://localhost:8000 > logs/tunnel_api.log 2>&1 &

sleep 6
echo "======================================================================"
echo "  ALL SERVICES AND AUTOMATIONS SUCCESSFULLY STARTED IN BACKGROUND!"
echo "======================================================================"
echo "  • Streamlit Tunnel Log: logs/tunnel_streamlit.log"
echo "  • Grafana Tunnel Log:   logs/tunnel_grafana.log"
echo "  • FastAPI Tunnel Log:   logs/tunnel_api.log"
echo "======================================================================"

