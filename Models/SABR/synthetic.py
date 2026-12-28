import numpy as np
from model import SABRParams, hagan_implied_vol

def generate_smile(F :float, strikes: np.ndarray, T:float, true_params:SABRParams, noise_std:float = 0.0, seed: int |None = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic implied vols """
    rng = np.random.default_rng(seed)
    clean_vols = hagan_implied_vol(F, strikes, T, true_params)

    if noise_std <= 0.0:
        return clean_vols, clean_vols.copy()
    noisy_vols = np.maximum(clean_vols + rng.normal(0.0, noise_std, size = clean_vols.shape), 1e-4)
    return noisy_vols, clean_vols

