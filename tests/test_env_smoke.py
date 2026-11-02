"""
Smoke tests for CityLearn environment initialization, stepping,
action spaces, and district KPI computation.
"""
import pytest

pytest.importorskip("citylearn")

from src.rle.agents import NoControlAgent, TimeOfUseRBC
from src.rle.common import district_kpis, make_env


def test_smoke_2023_no_control_simulation():
    """Test 24-hour smoke simulation on 2023 HVAC dataset with NoControlAgent."""
    env = make_env("smoke_2023", start=0, end=24)
    agent = NoControlAgent(env)

    obs, _ = env.reset()
    assert len(obs) == len(env.buildings), "Observation per building"

    done = False
    step_count = 0
    while not done:
        actions = agent.predict(obs)
        obs, rewards, terminated, truncated, _ = env.step(actions)
        done = terminated or truncated
        step_count += 1

    assert step_count >= 20, f"Must step at least 20 hours (got {step_count})"
    kpis = district_kpis(env)
    assert "cost_total" in kpis
    assert "carbon_emissions_total" in kpis
    assert "daily_peak_average" in kpis
    # No control reference should be ~1.0
    assert abs(kpis["cost_total"] - 1.0) < 1e-3

def test_smoke_2023_tou_rbc_simulation():
    """Test TimeOfUseRBC generates valid bounded actions."""
    env = make_env("smoke_2023", start=0, end=24)
    agent = TimeOfUseRBC(env)

    obs, _ = env.reset()
    actions = agent.predict(obs)

    assert len(actions) == len(env.buildings)
    for b_actions in actions:
        for a in b_actions:
            assert -1.0 <= a <= 1.0, f"Action {a} must be bounded in [-1.0, 1.0]"

def test_ev_2022_env_initialization():
    """Test EV 2022 dataset environment initializes and TimeOfUseRBC handles EV actions."""
    env = make_env("ev_2022", start=0, end=24)
    agent = TimeOfUseRBC(env)

    obs, _ = env.reset()
    actions = agent.predict(obs)

    assert len(actions) == len(env.buildings)
    obs, rewards, terminated, truncated, _ = env.step(actions)
    assert not terminated, "Should not terminate on step 1"
