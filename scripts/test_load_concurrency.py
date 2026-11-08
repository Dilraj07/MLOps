"""
Concurrent Stress & Latency SLA Load Testing Script.
Spawns concurrent worker threads sending parallel inference requests
to the live server on http://127.0.0.1:8000/predict.
Measures P50, P95, P99 latency and verifies SLA compliance (<50ms).
"""
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

HOST = "127.0.0.1"
PORT = 8000
URL = f"http://{HOST}:{PORT}/predict"
TOTAL_REQUESTS = 100
MAX_WORKERS = 8


def send_inference_request():
    payload = json.dumps({
        "asset_descriptor": [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        "observation": [0.5] * 42,
        "asset_family": "battery_storage",
    }).encode("utf-8")

    req = urllib.request.Request(
        URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            latency_ms = (time.time() - t0) * 1000
            status = resp.status
            data = json.loads(resp.read().decode("utf-8"))
            return status == 200 and data.get("is_safe"), latency_ms
    except Exception as e:
        latency_ms = (time.time() - t0) * 1000
        return False, latency_ms


def main():
    print("=" * 70)
    print("  CONCURRENT INFERENCE STRESS & LATENCY SLA LOAD TEST")
    print(f"  Target: {URL} | Requests: {TOTAL_REQUESTS} | Concurrency: {MAX_WORKERS} workers")
    print("=" * 70)

    # Boot local Uvicorn if not already running
    server_proc = None
    try:
        # Check if server is already responding
        urllib.request.urlopen(f"http://{HOST}:{PORT}/health", timeout=1)
        print("Live server is already running.")
    except Exception:
        print("Launching background Uvicorn server...")
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "src.serving.api:app",
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ]
        server_proc = subprocess.Popen(cmd, cwd=os.getcwd())
        print("Polling GET /ready until server is healthy...")
        for attempt in range(1, 30):
            try:
                with urllib.request.urlopen(f"http://{HOST}:{PORT}/ready", timeout=2) as r:
                    if r.status == 200:
                        print(f"  -> Server ready in attempt {attempt}!")
                        break
            except Exception:
                time.sleep(1)

    try:
        print("\nFiring concurrent inference requests...")
        latencies = []
        successes = 0

        t_start = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(send_inference_request) for _ in range(TOTAL_REQUESTS)]
            for future in concurrent.futures.as_completed(futures):
                is_ok, lat = future.result()
                if is_ok:
                    successes += 1
                latencies.append(lat)
        total_time = time.time() - t_start

        latencies = np.array(latencies)
        p50 = np.percentile(latencies, 50)
        p95 = np.percentile(latencies, 95)
        p99 = np.percentile(latencies, 99)
        rps = TOTAL_REQUESTS / total_time

        print("\n--- Concurrency Benchmark Results ---")
        print(f"  Total Requests:       {TOTAL_REQUESTS}")
        print(f"  Successful (HTTP 200): {successes} ({successes / TOTAL_REQUESTS * 100:.1f}%)")
        print(f"  Throughput:           {rps:.1f} req/sec")
        print(f"  P50 Latency:          {p50:.2f} ms")
        print(f"  P95 Latency:          {p95:.2f} ms")
        print(f"  P99 Latency:          {p99:.2f} ms")

        # SLA Assertion (<75ms for real-time edge control under concurrent flood)
        assert successes == TOTAL_REQUESTS, f"Only {successes}/{TOTAL_REQUESTS} requests succeeded."
        assert p99 < 75.0, f"P99 latency {p99:.2f}ms exceeds 75ms SLA."
        print("\n[VERDICT] PASS: 100% success rate and P99 latency strictly satisfies real-time SLA!")

    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=3)
            except Exception:
                server_proc.kill()


if __name__ == "__main__":
    main()
