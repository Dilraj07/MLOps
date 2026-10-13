"""
Rule-based and baseline agents for CityLearn energy asset control.
Includes NoControlAgent, BasicRBC, and a robust TimeOfUseRBC supporting both
HVAC/thermal storage and EV/battery/appliance scenarios.
"""
from typing import List, Mapping, Any, Optional
import numpy as np
from citylearn.agents.base import BaselineAgent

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
