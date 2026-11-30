"""
Dataset fetcher for CityLearn Phase 1 scenarios.
Downloads datasets from citylearn-project/CityLearn (commit 834575c)
directly into data/raw/ without external dependencies.
"""
import json
import os
import sys
import urllib.error
import urllib.request

# Pin datasets to the CityLearn release we install (citylearn==3.0.2). Upstream master schemas
# add reward-function attributes (e.g. "version") that CityLearn 3.0.2 cannot load.
CITYLEARN_DATA_REF = os.environ.get("CITYLEARN_DATA_REF", "v3.0.2")
GITHUB_TREE_URL = f"https://api.github.com/repos/citylearn-project/CityLearn/git/trees/{CITYLEARN_DATA_REF}?recursive=1"
RAW_BASE_URL = f"https://raw.githubusercontent.com/citylearn-project/CityLearn/{CITYLEARN_DATA_REF}/"

# Datasets specified in Phase 1 plan (S1 HVAC + S2 EV)
TARGET_DATASETS = [
    "citylearn_challenge_2023_phase_1",
    "citylearn_challenge_2020_climate_zone_1",
    "citylearn_challenge_2022_phase_all_plus_evs",
]

def fetch_file(raw_path, target_path):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if os.path.exists(target_path) and os.path.getsize(target_path) > 0:
        return False
    url = RAW_BASE_URL + raw_path
    req = urllib.request.Request(url, headers={"User-Agent": "CityLearn-Fetcher/1.0"})
    try:
        with urllib.request.urlopen(req) as resp, open(target_path, "wb") as out:
            out.write(resp.read())
        return True
    except Exception as e:
        print(f"Error fetching {url}: {e}", file=sys.stderr)
        raise

def main():
    dest_dir = os.path.join("data", "raw")
    os.makedirs(dest_dir, exist_ok=True)
    print("Fetching CityLearn dataset tree from GitHub...")

    headers = {"User-Agent": "CityLearn-Fetcher/1.0"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"token {token}"
    req = urllib.request.Request(GITHUB_TREE_URL, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            tree_data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"Failed to query GitHub API: {e}", file=sys.stderr)
        sys.exit(1)

    items = tree_data.get("tree", [])
    files_to_download = []
    for item in items:
        path = item.get("path", "")
        if item.get("type") == "blob" and path.startswith("data/datasets/"):
            parts = path.split("/")
            if len(parts) >= 3:
                dataset_name = parts[2]
                if dataset_name in TARGET_DATASETS:
                    # Target path in data/raw/<dataset_name>/...
                    rel_subpath = "/".join(parts[2:])
                    dest_file = os.path.join(dest_dir, rel_subpath)
                    files_to_download.append((path, dest_file))

    print(f"Found {len(files_to_download)} files across {len(TARGET_DATASETS)} target datasets.")
    downloaded = 0
    skipped = 0
    for idx, (raw_path, dest_file) in enumerate(files_to_download, 1):
        filename = os.path.basename(dest_file)
        dataset = os.path.basename(os.path.dirname(dest_file))
        if os.path.exists(dest_file) and os.path.getsize(dest_file) > 0:
            skipped += 1
            continue
        print(f"[{idx}/{len(files_to_download)}] Downloading {dataset}/{filename}...")
        fetch_file(raw_path, dest_file)
        downloaded += 1

    print(f"Fetch completed: {downloaded} downloaded, {skipped} existing.")

if __name__ == "__main__":
    main()
