"""Distance metrics between asset descriptors for compatibility assessment."""
import numpy as np

from src.assets.schema import AssetDescriptor


def euclidean_distance(d1: AssetDescriptor, d2: AssetDescriptor) -> float:
    """Euclidean distance between two descriptor vectors."""
    v1 = np.array(d1.to_vector())
    v2 = np.array(d2.to_vector())
    return float(np.linalg.norm(v1 - v2))


def cosine_similarity(d1: AssetDescriptor, d2: AssetDescriptor) -> float:
    """Cosine similarity between two descriptor vectors."""
    v1 = np.array(d1.to_vector())
    v2 = np.array(d2.to_vector())
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


def action_space_overlap(d1: AssetDescriptor, d2: AssetDescriptor) -> float:
    """Fraction of action space overlap between two descriptors."""
    overlap_low = max(d1.action_min, d2.action_min)
    overlap_high = min(d1.action_max, d2.action_max)
    if overlap_high <= overlap_low:
        return 0.0
    union_range = max(d1.action_max, d2.action_max) - min(d1.action_min, d2.action_min)
    if union_range == 0:
        return 1.0
    return (overlap_high - overlap_low) / union_range

