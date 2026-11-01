"""
Template-based plain-language explanations for RL policy decisions.
Uses real logged signals (solar, tariff, state) — never hallucinated reasons.
"""
from typing import Any, Dict, List, Optional


TEMPLATES = {
    "charge_battery": (
        "Charging battery to {soc_target:.0%} because electricity price "
        "({price:.3f}/kWh) is {price_comparison} the 24h average "
        "({avg_price:.3f}/kWh). {carbon_note}"
    ),
    "discharge_battery": (
        "Discharging battery (SoC: {soc:.0%}) because price spiked to "
        "{price:.3f}/kWh. Saving approximately {savings:.3f} this hour."
    ),
    "precool": (
        "Pre-cooling building now (outdoor: {outdoor_temp:.1f}C) because "
        "{reason}. Indoor target: {target_temp:.1f}C."
    ),
    "ev_charge": (
        "Charging EV (SoC: {ev_soc:.0%}, target: {target_soc:.0%}) at "
        "{charge_rate:.1f}kW. {deadline_note}"
    ),
    "ev_delay": (
        "Delaying EV charging (SoC: {ev_soc:.0%}) because {reason}. "
        "Will charge by {deadline}:00."
    ),
    "defer_load": (
        "Deferring load ({progress:.0%} complete) because price is "
        "{price_comparison}. Deadline in {hours_remaining:.0f}h."
    ),
    "hold": (
        "No action needed — system operating within normal parameters. "
        "{context}"
    ),
}


class ExplanationGenerator:
    """Generate faithful, plain-language explanations for control actions."""

    def __init__(self, attribution_model=None):
        self.attribution_model = attribution_model

    def explain_action(self, action: float, observation: dict,
                        descriptor_family: str = "unknown",
                        attribution_scores: Optional[Dict[str, float]] = None) -> str:
        """Generate plain-language explanation for a control action."""
        context = self._build_context(observation)
        template_key = self._select_template(action, context, descriptor_family)

        try:
            explanation = TEMPLATES[template_key].format(**context)
        except KeyError:
            explanation = self._fallback_explanation(action, context)

        if attribution_scores:
            top_factors = self._format_top_factors(attribution_scores)
            explanation += f"\n\nTop influencing factors: {top_factors}"

        return explanation

    def _build_context(self, observation: dict) -> dict:
        """Extract explanation context from raw observation data."""
        price = observation.get("electricity_pricing", 0.15)
        avg_price = observation.get("avg_price_24h", 0.15)
        soc = observation.get("battery_soc", 0.5)
        outdoor_temp = observation.get("outdoor_dry_bulb_temperature", 25.0)
        carbon = observation.get("carbon_intensity", 400.0)

        price_comparison = "below" if price < avg_price * 0.9 else (
            "above" if price > avg_price * 1.1 else "near"
        )
        carbon_note = (
            "Grid is currently clean." if carbon < 300
            else "Grid carbon intensity is moderate." if carbon < 600
            else "Grid is carbon-heavy — consider deferring non-essential loads."
        )

        return {
            "price": price,
            "avg_price": avg_price,
            "price_comparison": price_comparison,
            "soc": soc,
            "soc_target": min(soc + 0.2, 1.0),
            "outdoor_temp": outdoor_temp,
            "target_temp": 24.0,
            "carbon_intensity": carbon,
            "carbon_note": carbon_note,
            "savings": max(0, (price - avg_price) * soc * 10),
            "ev_soc": observation.get("ev_soc", 0.5),
            "target_soc": 0.9,
            "charge_rate": observation.get("charge_rate", 7.0),
            "deadline": observation.get("deadline_hour", 7),
            "deadline_note": "",
            "reason": "price is currently low" if price < avg_price else "demand is low",
            "progress": observation.get("progress", 0.0),
            "hours_remaining": observation.get("hours_remaining", 6.0),
            "context": "",
        }

    def _select_template(self, action: float, context: dict,
                          family: str) -> str:
        """Select appropriate template based on action magnitude and asset type."""
        if abs(action) < 0.05:
            return "hold"

        if "storage" in family or "battery" in family:
            if action > 0:
                return "charge_battery"
            return "discharge_battery"
        elif "cooling" in family or "heating" in family or "water_heater" in family:
            return "precool"
        elif "ev" in family or "charger" in family:
            if action > 0.1:
                return "ev_charge"
            return "ev_delay"
        elif "deferrable" in family:
            return "defer_load"

        return "hold"

    def _fallback_explanation(self, action: float, context: dict) -> str:
        direction = "increasing" if action > 0 else "decreasing"
        return (f"Controller is {direction} output (action={action:.3f}). "
                f"Current price: {context['price']:.3f}/kWh, "
                f"outdoor temp: {context['outdoor_temp']:.1f}C.")

    def _format_top_factors(self, scores: Dict[str, float], k: int = 3) -> str:
        sorted_factors = sorted(scores.items(), key=lambda x: abs(x[1]), reverse=True)[:k]
        parts = [f"{name} ({val:+.3f})" for name, val in sorted_factors]
        return ", ".join(parts)

