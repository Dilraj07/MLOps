"""
Train the generalist SAC policy for one seed and evaluate it with the fixed KPI evaluator.

Writes models/generalist_<tag>_s<seed>.zip and models/generalist_<tag>_s<seed>_eval.json.
Nothing is registered or promoted; promotion stays a human decision (AGENTS.md §8.6).

Usage:
    python scripts/train_generalist_seeds.py --seed 11 --steps 200000 --tag v3 --buffer 300000 --batch 256 --learning-starts 5000
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import torch  # noqa: E402

from src.assets.schema import AssetDescriptor  # noqa: E402
from src.registry.gate import PromotionGate  # noqa: E402
from src.serving import demo  # noqa: E402
from src.training.train_generalist_runner import evaluate_generalist_kpis, train_and_save_generalist  # noqa: E402


def main() -> None:
    """Train one seed, then record gate KPIs and simulator replays as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--buffer", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--learning-starts", type=int, default=100)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if sys.platform == "win32":
        # Ask Windows not to idle-sleep while this process runs; released automatically on exit.
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    name = f"generalist_{args.tag}_s{args.seed}"
    model_path = f"models/{name}.zip"
    t0 = time.time()
    train_and_save_generalist(total_timesteps=args.steps, output_path=model_path, seed=args.seed,
                              buffer_size=args.buffer, batch_size=args.batch,
                              learning_starts=args.learning_starts)
    train_secs = time.time() - t0

    kpis = evaluate_generalist_kpis(model_path, n_eval_episodes=4, steps_per_episode=48, seed=123)
    audit = PromotionGate(registry_file=f"models/{name}_gate_scratch.json").evaluate_candidate(name, kpis)

    from stable_baselines3 import SAC
    policy = demo.make_policy_fn(SAC.load(model_path))
    battery = AssetDescriptor.load_yaml("configs/descriptors/residential_battery_10kwh.yaml")
    replays = {
        sc: {k: v["summary"] for k, v in demo.replay_storage(battery, sc, policy)["controllers"].items()}
        for sc in demo.SCENARIOS
    }
    ev = {}
    for label, ov in [("fleet_ev_7kw", None), ("unseen_ev_40kwh_11kw", {"capacity": 40, "power_limit": 11})]:
        d, _ = demo.build_descriptor("configs/descriptors/fleet_ev_charger_7kw.yaml", ov)
        ev[label] = {k: v["summary"] for k, v in demo.replay_ev(d, policy)["controllers"].items()}

    out = {
        "seed": args.seed, "steps": args.steps, "train_secs": round(train_secs),
        "sac": {"buffer_size": args.buffer, "batch_size": args.batch, "learning_starts": args.learning_starts},
        "model_path": model_path, "gate_decision": audit["decision"], "violations": audit["violations"],
        "kpis": kpis, "battery_replays": replays, "ev_replays": ev,
    }
    with open(f"models/{name}_eval.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    os.remove(f"models/{name}_gate_scratch.json")
    print(f"DONE {args.tag} seed={args.seed} gate={audit['decision']} train_secs={round(train_secs)}", flush=True)


if __name__ == "__main__":
    main()
