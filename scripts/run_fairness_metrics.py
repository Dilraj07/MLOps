"""Print IBM AIF360 fairness metrics from the repository root."""

import argparse

import numpy as np
import pandas as pd

from src.governance.fairness import run_aif360_bias_audit


def show_classification_demo() -> None:
    """Demonstrate odds metrics on explicitly synthetic paired labels."""
    from aif360.datasets import BinaryLabelDataset
    from aif360.metrics import ClassificationMetric

    example = pd.DataFrame({
        "group": [0] * 6 + [1] * 6,
        "outcome": [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0],
    })
    observed = BinaryLabelDataset(df=example, label_names=["outcome"], protected_attribute_names=["group"])
    predicted = observed.copy(deepcopy=True)
    predicted.labels = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0], dtype=float).reshape(-1, 1)
    metric = ClassificationMetric(
        observed, predicted, unprivileged_groups=[{"group": 0}], privileged_groups=[{"group": 1}],
    )
    print("\nSynthetic classification demo (12 rows with paired observed and predicted labels)")
    print(f"  SPD  Statistical parity difference: {metric.statistical_parity_difference():+.4f}")
    print(f"  EOD  Equal opportunity difference:  {metric.equal_opportunity_difference():+.4f}")
    selection_rates = [metric.selection_rate(privileged=value) for value in (False, True)]
    print(f"  SD   Standard deviation of group rates: {np.std(selection_rates):.4f}")
    print(f"       Equalized odds difference:    {metric.equalized_odds_difference():.4f}")


def main() -> None:
    """Print project outcome metrics and optionally demonstrate classification metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Also demonstrate EOD on synthetic paired labels.")
    args = parser.parse_args()

    report = run_aif360_bias_audit()
    if report.get("library") != "IBM AI Fairness 360 (aif360)":
        parser.exit(1, "IBM AIF360 could not run. Install or repair the project's aif360 dependency.\n")
    print(report["library"])
    print(f"EnergyRL outcome audit: {report['data_source']}")
    for key, title in (("before", "Original sample"), ("after", "Reweighted sample")):
        metrics = report[key]
        rates = [metrics["unprivileged_positive_rate"], metrics["privileged_positive_rate"]]
        spd = metrics["statistical_parity_difference"] + 0.0
        print(title)
        print(f"  SPD  Statistical parity difference:    {spd:+.4f}")
        print("  EOD  Equal opportunity difference:     N/A")
        print(f"  SD   Standard deviation of group rates: {np.std(rates):.4f}")
        print(f"  DI   Disparate impact:                  {metrics['disparate_impact']:.4f}")
    print("Project EOD requires paired observed and predicted labels.")
    if args.demo:
        show_classification_demo()


if __name__ == "__main__":
    main()
