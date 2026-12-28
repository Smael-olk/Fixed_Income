from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from model import SABRParams, hagan_implied_vol


@dataclass
class CalibrationResult:
    params: SABRParams
    rmse: float
    success: bool
    nfev: int
    singular_values: np.ndarray


def _pack_theta(params: SABRParams, beta_bounds: tuple[float, float] = (0.0, 0.999)) -> np.ndarray:
    b_lo, b_hi = beta_bounds
    beta_unit = np.clip((params.beta - b_lo) / max(b_hi - b_lo, 1e-9), 1e-6, 1.0 - 1e-6)
    rho_unit = np.clip(0.5 * (params.rho + 1.0), 1e-6, 1.0 - 1e-6)
    return np.array([
        np.log(max(params.alpha, 1e-8)),
        np.log(beta_unit / (1.0 - beta_unit)),
        np.log(rho_unit / (1.0 - rho_unit)),
        np.log(max(params.nu, 1e-8)),
    ])


def _unpack_theta(theta: np.ndarray, beta_bounds: tuple[float, float] = (0.0, 0.999)) -> SABRParams:
    b_lo, b_hi = beta_bounds
    alpha = float(np.exp(np.clip(theta[0], -12.0, 5.0)))
    sig_beta = 1.0 / (1.0 + np.exp(-np.clip(theta[1], -20.0, 20.0)))
    beta = float(b_lo + (b_hi - b_lo) * sig_beta)
    sig_rho = 1.0 / (1.0 + np.exp(-np.clip(theta[2], -20.0, 20.0)))
    rho = float(2.0 * sig_rho - 1.0)
    nu = float(np.exp(np.clip(theta[3], -12.0, 5.0)))
    return SABRParams(alpha=alpha, beta=beta, rho=rho, nu=nu)


def fit_single_start(
    F: float,
    strikes: np.ndarray,
    T: float,
    target_vols: np.ndarray,
    init_params: SABRParams,
    beta_bounds: tuple[float, float] = (0.0, 0.999),
) -> CalibrationResult:
    """Fit all 4 SABR parameters in unconstrained transformed space."""
    x0 = _pack_theta(init_params, beta_bounds)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = _unpack_theta(x, beta_bounds)
        pred = hagan_implied_vol(F, strikes, T, p)
        return pred - target_vols

    res = least_squares(residuals, x0, method="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12)
    fitted = _unpack_theta(res.x, beta_bounds)
    rmse = float(np.sqrt(np.mean(res.fun**2)))
    sv = np.linalg.svd(res.jac, compute_uv=False) if res.jac.size else np.array([])
    return CalibrationResult(
        params=fitted,
        rmse=rmse,
        success=bool(res.success),
        nfev=int(res.nfev),
        singular_values=sv,
    )


def multi_start_calibrate(
    F: float,
    strikes: np.ndarray,
    T: float,
    target_vols: np.ndarray,
    n_starts: int = 40,
    seed: int = 123,
) -> list[CalibrationResult]:
    """Run multi-start calibrations to expose non-identifiable parameter scatter."""
    rng = np.random.default_rng(seed)
    results: list[CalibrationResult] = []
    for _ in range(n_starts):
        init = SABRParams(
            alpha=float(np.exp(rng.uniform(np.log(0.05), np.log(0.8)))),
            beta=float(rng.uniform(0.05, 0.95)),
            rho=float(rng.uniform(-0.85, 0.85)),
            nu=float(np.exp(rng.uniform(np.log(0.05), np.log(1.5)))),
        )
        results.append(fit_single_start(F, strikes, T, target_vols, init))
    results.sort(key=lambda r: r.rmse)
    return results