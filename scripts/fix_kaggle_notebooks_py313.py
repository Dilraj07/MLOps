"""
Fix Kaggle notebooks for Python 3.13 compatibility (avoiding scikit-learn source compilation failure).
"""
import json
import shutil

# --- 1. Fix Phase 2 Notebook ---
p2_path = "notebooks/kaggle_phase2_generalist_transfer.ipynb"
with open(p2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)

cell_1_p2 = """import os
import sys
import time
import warnings
import json

warnings.filterwarnings('ignore')

print(f"Python Version: {sys.version}")

# Kaggle has torch, numpy, pandas, scikit-learn, matplotlib, seaborn pre-installed.
# Install gymnasium and stable-baselines3 with Python 3.13+ wheel support:
if sys.version_info >= (3, 12):
    !pip install -q --no-cache-dir "gymnasium" "stable-baselines3"
else:
    !pip install -q "gymnasium==0.28.1" "stable-baselines3==2.0.0"

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch Version: {torch.__version__} | Device: {device}")
print(f"gymnasium: {gym.__version__}")
print("ALL CORE PACKAGES LOADED SUCCESSFULLY IN SECONDS!")
"""

nb2["cells"][1]["source"] = cell_1_p2.splitlines(keepends=True)

with open(p2_path, "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=1)

# --- 2. Fix Phase 1 Notebook ---
p1_path = "notebooks/kaggle_phase1_run.ipynb"
with open(p1_path, "r", encoding="utf-8") as f:
    nb1 = json.load(f)

cell_1_p1 = """import os
import sys
import time
import warnings

# Clean suppression of legacy Gym notices
warnings.filterwarnings('ignore', category=UserWarning, module='gym')
warnings.filterwarnings('ignore', message='.*Gym has been unmaintained.*')
warnings.filterwarnings('ignore', message='.*lz4 not available.*')

print(f"Python Version: {sys.version}")

# Universal Dependency Setup for Kaggle (Python 3.10 to 3.13+):
if sys.version_info >= (3, 12):
    !pip install -q --no-cache-dir "gymnasium" "stable-baselines3" "lz4" "simplejson"
    !pip install -q --no-deps "citylearn==3.0.2"
else:
    !pip install -q "numpy==1.26.4" "scikit-learn<=1.2.2" "gymnasium==0.28.1" "stable-baselines3==2.0.0" "simplejson" "pyyaml" "matplotlib" "seaborn" "lz4"
    !pip install -q --no-deps "citylearn==3.0.2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import citylearn
import gymnasium
import sklearn
from stable_baselines3 import SAC

print(f"citylearn: {citylearn.__version__}")
print(f"gymnasium: {gymnasium.__version__}")
print(f"numpy:     {np.__version__}")
print(f"sklearn:   {sklearn.__version__}")
print("ALL CORE PACKAGES LOADED SUCCESSFULLY!")
"""

nb1["cells"][1]["source"] = cell_1_p1.splitlines(keepends=True)

with open(p1_path, "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=1)

# --- 3. Sync updated notebooks directly to Desktop ---
shutil.copyfile(p2_path, "C:/Users/Dillu/Desktop/kaggle_phase2_generalist_transfer.ipynb")
shutil.copyfile(p1_path, "C:/Users/Dillu/Desktop/kaggle_phase1_run.ipynb")

print("SUCCESS: Both notebooks updated for Kaggle Python 3.13 compatibility and synced to Desktop!")

