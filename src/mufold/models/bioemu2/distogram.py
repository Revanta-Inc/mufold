import numpy as np

DISTOGRAM_GRID = "empirical_uniform_2_to_22"


def distogram_boundaries(n_bins: int = 64) -> np.ndarray:
    """The provisional K-1 interior thresholds in Angstroms, including 2 and 22."""
    if n_bins < 3:
        raise ValueError("the BioEmu2 2-22 Angstrom grid requires at least three bins")
    return np.linspace(2.0, 22.0, n_bins - 1, dtype=np.float32)


def distogram_bin_centers(n_bins: int = 64) -> np.ndarray:
    """Finite representatives, with internal midpoints and extrapolated end bins."""
    boundaries = distogram_boundaries(n_bins)
    half_width = (22.0 - 2.0) / (2 * (n_bins - 2))
    return np.concatenate(
        [[max(0.0, 2.0 - half_width)], (boundaries[:-1] + boundaries[1:]) / 2, [22.0 + half_width]]
    ).astype(np.float32)
