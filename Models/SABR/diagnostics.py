from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from model import SABRParams, hagan_implied_vol


@dataclass
class ProfilePoint:
    nu: float
    rmse: float
    params: SABRParams
    condition_number: float


def jacobian_singular_values(
    F: float, strikes: np.ndarray, T: float, params: SABRParams, eps: float = 1e-6
) -> np.ndarray:
    """Finite-difference Jacobian singular values w.r.t. (alpha, beta, rho, nu)."""
    base = np.array([params.alpha, params.beta, params.rho, params.nu], dtype=float)
    v0 = hagan_implied_vol(F, strikes, T, params)
    cols = []
    for i in range(4):
        pert = base.copy()
        h = eps * max(abs(pert[i]), 1.0)
        pert[i] += h
        p_pert = SABRParams(*pert)
        v1 = hagan_implied_vol(F, strikes, T, p_pert)
        cols.append((v1 - v0) / h)
    J = np.column_stack(cols)
    return np.linalg.svd(J, compute_uv=False)


def profile_nu_rmse(
    F: float,
    strikes: np.ndarray,
    T: float,
    target_vols: np.ndarray,
    nu_grid: np.ndarray,
    beta_fixed: float = 0.5,
) -> list[ProfilePoint]:
    """Fix nu (and beta), refit (alpha, rho), and measure fit quality + conditioning."""
    points: list[ProfilePoint] = []
    x_prev = np.array([np.log(0.25), 0.0], dtype=float)

    for nu in nu_grid:
        nu_val = float(nu)

        def residuals(x: np.ndarray) -> np.ndarray:
            alpha = float(np.exp(np.clip(x[0], -12.0, 5.0)))
            rho = float(np.tanh(np.clip(x[1], -5.0, 5.0)))
            pred = hagan_implied_vol(F, strikes, T, SABRParams(alpha, beta_fixed, rho, nu_val))
            return pred - target_vols

        res = least_squares(residuals, x_prev, method="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12)
        x_prev = res.x
        alpha_fit = float(np.exp(res.x[0]))
        rho_fit = float(np.tanh(res.x[1]))
        rmse = float(np.sqrt(np.mean(res.fun**2)))

        sv = np.linalg.svd(res.jac, compute_uv=False) if res.jac.size else np.array([1.0])
        cond = float(sv[0] / max(sv[-1], 1e-15))

        points.append(
            ProfilePoint(
                nu=nu_val,
                rmse=rmse,
                params=SABRParams(alpha_fit, beta_fixed, rho_fit, nu_val),
                condition_number=cond,
            )
        )
    return points