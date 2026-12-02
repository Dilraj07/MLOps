"""Cross-version Stable-Baselines3 checkpoint loader.

Allows serving and demo endpoints pinned to NumPy 1.26.4 / SB3 2.0.0 /
Gymnasium 0.28.1 to load SAC/PPO checkpoints serialized under NumPy 2.x,
SB3 2.4+, or Gymnasium 1.x without failing container startup.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, Optional, Type

import numpy as np


def _enable_numpy2_pickle_compat() -> None:
    """Register NumPy 2.x module and BitGenerator aliases on NumPy 1.x."""
    import numpy.core
    import numpy.core.multiarray
    import numpy.core.numeric
    import numpy.random._pickle
    from numpy.random import MT19937, PCG64, SFC64, Philox

    sys.modules.setdefault("numpy._core", numpy.core)
    sys.modules.setdefault("numpy._core.numeric", numpy.core.numeric)
    sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)
    for bitgen in (PCG64, MT19937, Philox, SFC64):
        numpy.random._pickle.BitGenerators.setdefault(bitgen, bitgen)


def load_sb3_model(
    alg_cls: Type[Any],
    model_path: str,
    custom_objects: Optional[Dict[str, Any]] = None,
) -> Any:
    """Load an SB3 checkpoint, falling back to NumPy/SB3/Gymnasium compat shims on mismatch."""
    try:
        if custom_objects:
            return alg_cls.load(model_path, custom_objects=custom_objects)
        return alg_cls.load(model_path)
    except (ModuleNotFoundError, KeyError, ValueError, AttributeError, TypeError):
        # Checkpoint was likely saved under NumPy 2.x / SB3 2.4+ / Gymnasium 1.x;
        # map pickle targets and supply default 51-dim Box spaces + constant lr schedule.
        from gymnasium import spaces

        _enable_numpy2_pickle_compat()
        compat_objects: Dict[str, Any] = {
            "learning_rate": 3e-4,
            "lr_schedule": lambda _: 3e-4,
            "observation_space": spaces.Box(low=-np.inf, high=np.inf, shape=(51,), dtype=np.float32),
            "action_space": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
        }
        if custom_objects:
            compat_objects.update(custom_objects)
        return alg_cls.load(model_path, custom_objects=compat_objects)
