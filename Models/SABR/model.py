# model.py

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu : float

def hagan_implied_vol(F:float, K: np.ndarray, T: float, p: SABRParams)-> np.ndarray:
    """Vectorized Hagan 2002 lognormal IV approximation"""
    K = np.asarray(K, dtype=float)
    eps = 1e-12
    fk = F*K
    log_fk = np.log(np.maximum(F,eps) / np.maximum(K,eps))
    fb_mid = np.power(np.maximum(fk,eps), 0.5 * (1-p.beta))