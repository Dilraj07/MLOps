"""Exact group Shapley values for small sets of policy inputs."""

from collections.abc import Callable, Sequence
from math import comb

import numpy as np


def group_shapley_values(
    predict: Callable[[np.ndarray], np.ndarray],
    observations: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Explain scalar predictions using the observation batch as empirical background.

    Evaluate every subset of feature groups. For each observation, take the
    included groups from that observation and average predictions over all
    background rows for the remaining groups. Ungrouped columns must be fixed.
    Return the mean background prediction, predictions, and signed contributions.
    """
    count, width = observations.shape
    group_count = len(groups)
    subset_count = 1 << group_count
    hybrid = np.broadcast_to(observations, (subset_count, count, count, width)).copy()
    for subset in range(1, subset_count):
        for group, columns in enumerate(groups):
            if subset & (1 << group):
                hybrid[subset][:, :, columns] = observations[:, None, columns]

    predictions = predict(hybrid.reshape(-1, width))
    values = np.asarray(predictions, dtype=np.float64).reshape(subset_count, count, count).mean(axis=2)
    contributions = np.zeros((count, group_count))
    for subset in range(subset_count - 1):
        weight = 1 / (group_count * comb(group_count - 1, subset.bit_count()))
        for group in range(group_count):
            bit = 1 << group
            if not subset & bit:
                contributions[:, group] += weight * (values[subset | bit] - values[subset])
    return float(values[0, 0]), values[-1], contributions
