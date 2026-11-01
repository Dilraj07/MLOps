"""Generate human-readable compatibility assessment reports."""
from src.compatibility.checker import CompatibilityReport


def format_report(report: CompatibilityReport) -> str:
    """Format a CompatibilityReport as readable text."""
    lines = [
        f"=== Compatibility Assessment: {report.target_asset.asset_id} ===",
        f"Family: {report.target_asset.family}",
        f"Verdict: {report.verdict.value}",
        f"Overall Score: {report.overall_score:.2f}",
        "",
        "Dimension Scores:",
    ]
    for dim, score in report.dimension_scores.items():
        bar = "█" * int(score * 10) + "░" * (10 - int(score * 10))
        lines.append(f"  {dim:15s} [{bar}] {score:.2f}")

    if report.warnings:
        lines.append("\nWarnings:")
        for w in report.warnings:
            lines.append(f"  ⚠ {w}")

    if report.recommendations:
        lines.append("\nRecommendations:")
        for r in report.recommendations:
            lines.append(f"  → {r}")

    lines.append(f"\nNearest training asset: {report.nearest_train_asset}")
    return "\n".join(lines)

