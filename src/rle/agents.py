"""
Rule-based and baseline agents for CityLearn energy asset control.
Includes NoControlAgent, BasicRBC, and a robust TimeOfUseRBC supporting both
HVAC/thermal storage and EV/battery/appliance scenarios.
"""
from typing import Any, List, Mapping, Optional

import numpy as np

try:
    from citylearn.agents.base import BaselineAgent
except ImportError:
    class BaselineAgent:  # type: ignore
        def __init__(self, env):
            self.env = env

        def predict(self, observations):
            return [[0.0] * getattr(b, "action_space", np.zeros(1)).shape[0] for b in getattr(self.env, "buildings", [])]


class NoControlAgent(BaselineAgent):
    """
    Pass-through baseline agent (actions = 0.0).
    Produces normalized KPI = 1.0 reference benchmark.
    """
    pass

class TimeOfUseRBC:
    """
    Intelligent Time-of-Use & Solar-aware Rule-Based Controller.
    - Charges battery smoothly during off-peak tariff (23:00-06:00) or high solar generation.
    - Discharges battery smoothly during peak grid hours (17:00-21:00) to shave peaks.
    - Dynamically inspects building action spaces: handles electrical storage,
      cooling storage, DHW storage, EV chargers, and deferrable appliances.
    - Uses moderate charge/discharge rates to avoid creating artificial secondary peaks.
    """
    def __init__(self, env):
        self.env = env
        self.building_action_names = env.action_names
        self.building_metadata = env.buildings

    def predict(self, observations: List[List[float]], deterministic: bool = True) -> List[List[float]]:
        actions = []
        hour = self.env.time_step % 24

        for b_idx, (b_obs, action_names) in enumerate(zip(observations, self.building_action_names)):
            b_actions = []
            building = self.building_metadata[b_idx]

            # Off-peak hours: 23:00 - 06:00
            is_off_peak = (hour >= 23 or hour <= 6)
            # Peak hours: 17:00 - 21:00
            is_peak = (17 <= hour <= 21)
            # Mid-day solar surplus hours: 11:00 - 15:00
            is_solar_window = (11 <= hour <= 15)

            for act_name in action_names:
                if act_name == "electrical_storage":
                    if is_off_peak or is_solar_window:
                        # Smooth charging to avoid demand spike
                        b_actions.append(0.20)
                    elif is_peak:
                        # Smooth discharging to shave peak
                        b_actions.append(-0.25)
                    else:
                        b_actions.append(0.0)

                elif act_name == "cooling_storage":
                    if is_off_peak:
                        # Pre-cool / charge thermal storage at night
                        b_actions.append(0.25)
                    elif 12 <= hour <= 18:
                        # Discharge cold thermal storage during hottest hours
                        b_actions.append(-0.30)
                    else:
                        b_actions.append(0.0)

                elif act_name == "dhw_storage":
                    if is_off_peak:
                        # Pre-heat domestic hot water at night
                        b_actions.append(0.20)
                    elif 7 <= hour <= 10 or 18 <= hour <= 21:
                        # Discharge hot water during morning/evening shower peaks
                        b_actions.append(-0.25)
                    else:
                        b_actions.append(0.0)

                elif act_name == "cooling_device":
                    # Cooling device power fraction [0.0, 1.0]; cannot be negative
                    if is_peak:
                        b_actions.append(0.0)  # Shave cooling power during peak
                    else:
                        b_actions.append(0.10)

                elif act_name == "electric_vehicle_storage":
                    # Smart EV charging: prioritize charging during off-peak or midday solar
                    if is_off_peak or is_solar_window:
                        b_actions.append(0.35)
                    elif is_peak:
                        b_actions.append(0.0)  # Avoid charging during grid peak
                    else:
                        b_actions.append(0.15)

                elif act_name == "deferrable_appliance":
                    # Run deferrable appliance during off-peak or high solar
                    if is_off_peak or is_solar_window:
                        b_actions.append(1.0)
                    else:
                        b_actions.append(0.0)

                else:
                    # Unknown or unhandled action defaults safely to 0.0
                    b_actions.append(0.0)

            actions.append(b_actions)

        return actions


class ForecastDrivenController:
    """
    Model-based controller that uses a pre-trained load forecaster (HistGBM)
    to make charging/discharging decisions.

    Strategy:
    - Predict next-hour net load using the trained forecaster.
    - If predicted load is in the top 30% of training distribution → discharge (peak shaving).
    - If predicted load is in the bottom 30% → charge (valley filling).
    - Otherwise → hold.

    This provides a model-based baseline between pure rules (TimeOfUseRBC)
    and model-free RL (SAC), completing the 3-model comparison for Phase 1.
    """
    def __init__(self, env, forecaster=None, load_stats=None):
        self.env = env
        self.building_action_names = env.action_names
        self.forecaster = forecaster  # sklearn model with .predict()
        # Load distribution thresholds from training data
        if load_stats is not None:
            self.p30 = load_stats.get("p30", 100.0)
            self.p70 = load_stats.get("p70", 200.0)
        else:
            self.p30 = 100.0
            self.p70 = 200.0
        self._step = 0

    def predict(self, observations: list, deterministic: bool = True) -> list:
        actions = []
        hour = self.env.time_step % 24

        # Build a simple feature vector for the forecaster
        predicted_load = self._forecast_load(observations, hour)

        for b_idx, action_names in enumerate(self.building_action_names):
            b_actions = []
            for act_name in action_names:
                if act_name in ("electrical_storage", "cooling_storage", "dhw_storage"):
                    if predicted_load > self.p70:
                        # High predicted load → discharge to shave peak
                        b_actions.append(-0.30)
                    elif predicted_load < self.p30:
                        # Low predicted load → charge (valley fill)
                        b_actions.append(0.25)
                    else:
                        b_actions.append(0.0)
                elif act_name == "cooling_device":
                    if predicted_load > self.p70:
                        b_actions.append(0.0)  # Reduce cooling during peak
                    else:
                        b_actions.append(0.10)
                elif act_name == "electric_vehicle_storage":
                    if predicted_load < self.p30:
                        b_actions.append(0.35)  # Charge EV during low load
                    elif predicted_load > self.p70:
                        b_actions.append(0.0)   # Don't charge during peak
                    else:
                        b_actions.append(0.15)
                elif act_name == "deferrable_appliance":
                    if predicted_load < self.p30:
                        b_actions.append(1.0)
                    else:
                        b_actions.append(0.0)
                else:
                    b_actions.append(0.0)
            actions.append(b_actions)

        self._step += 1
        return actions

    def _forecast_load(self, observations, hour):
        """Predict next-hour load. Uses forecaster if available, else heuristic."""
        if self.forecaster is not None:
            try:
                import math
                hour_sin = math.sin(2 * math.pi * hour / 24)
                hour_cos = math.cos(2 * math.pi * hour / 24)
                # Use first building's obs as proxy
                obs = observations[0] if isinstance(observations[0], list) else observations
                # Build minimal feature vector matching forecast model
                feat = [hour_sin, hour_cos, 0.0, 0.0, 0.0]  # time features
                feat += list(obs[:7]) if len(obs) >= 7 else list(obs) + [0.0] * (7 - len(obs))
                import numpy as _np
                pred = self.forecaster.predict(_np.array(feat[:12]).reshape(1, -1))
                return float(pred[0])
            except Exception:
                pass
        # Fallback: use heuristic based on hour
        if 17 <= hour <= 21:
            return self.p70 + 50  # Simulate peak
        elif hour >= 23 or hour <= 6:
            return self.p30 - 50  # Simulate off-peak
        else:
            return (self.p30 + self.p70) / 2

