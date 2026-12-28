# model.py

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu : float

def hagan_implied_vol(F:float, K: np.ndarray, T: float, params: SABRParams)-> np.ndarray:
    """Vectorized Hagan 2002 lognormal IV approximation"""
    K_arr = np.asarray(K, dtype=float)
    eps = 1e-12

    F_safe = max(float(F), eps)
    K_safe = np.maximum(K_arr, eps)
    alpha = max(float(params.alpha), eps)
    beta = float(params.beta)
    rho = float(np.clip(params.rho, -0.999, 0.999))
    nu = max(float(params.nu), 0.0)
    T_safe = max(float(T), 0.0)

    fk = F_safe * K_safe
    log_fk = np.log(F_safe/ K_safe)
    one_m_beta = 1.0 - beta

    fk_pow_half = np.power(fk, 0.5*one_m_beta)
    fk_pow_full =  np.power(fk, one_m_beta)

    #Term 1 : backbone + polynomial logmoneyness correction
    denom_poly = (1.0 + (one_m_beta**2/24.0) * log_fk**2  +  (one_m_beta**4/1920.0)* log_fk**4)
    term1 = alpha / (fk_pow_half * denom_poly)

    # Term 2 : z/x(z) with smooth ATM taylor expansion
    if nu<eps:
        term2 = np.ones_like(K_arr, dtype=float)
    else:
        z = (nu/alpha) * fk_pow_half * log_fk
        disc = np.maximum(1.0-2.0*rho*z +z*z, eps)
        sqrt_disc = np.sqrt(disc)
        numer = sqrt_disc + z- rho
        denom = max(1.0-rho, eps)
        x_z = np.log(np.maximum(numer/denom, eps))

        near_atm = np.abs(z)<1e-7
        # Series exapsnions of z/x(z) around z = 0
        taylor_z_over_xz = (
            1.0
            + 0.5 * rho * z
            + ((2.0 - 3.0 * rho * rho) / 12.0) * (z * z)
        )
        safe_xz = np.where(np.abs(x_z) < eps, 1.0, x_z)
        term2 = np.where(near_atm, taylor_z_over_xz, z / safe_xz)
    
    #Term 3 : O(T) correction
    corr_t = (
        (one_m_beta**2 / 24.0) * (alpha * alpha / np.maximum(fk_pow_full, eps))
        + 0.25 * rho * beta * nu * alpha / np.maximum(fk_pow_half, eps)
        + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
    )
    term3 = 1.0 + corr_t * T_safe

    return np.maximum(term1 * term2 * term3, eps)