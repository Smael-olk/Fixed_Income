import numpy as np
from calibrate import multi_start_calibrate
from diagnostics import jacobian_singular_values, profile_nu_rmse
from model import SABRParams
from plots import (
    plot_multi_start_scatter,
    plot_profile_nu,
    plot_smile_overlays,
)
from synthetic import generate_smile


def main() -> None:
    F = 0.03
    T = 1.0
    strikes = np.linspace(0.015, 0.055, 17)
    truth = SABRParams(alpha=0.04, beta=0.5, rho=-0.35, nu=0.60)

    # Small realistic bid/ask noise (~1.5 bps)
    target_vols, _ = generate_smile(F, strikes, T, truth, noise_std=1.5e-4, seed=42)

    sv_truth = jacobian_singular_values(F, strikes, T, truth)
    print("True-point Jacobian singular values:", np.round(sv_truth, 6))

    results = multi_start_calibrate(F, strikes, T, target_vols, n_starts=50, seed=7)
    print(f"Best RMSE: {results[0].rmse*1e4:.3f} bps | params={results[0].params}")
    print(f"10th RMSE: {results[9].rmse*1e4:.3f} bps | params={results[9].params}")

    nu_grid = np.linspace(0.15, 1.35, 25)
    profile = profile_nu_rmse(F, strikes, T, target_vols, nu_grid, beta_fixed=truth.beta)

    plot_multi_start_scatter(results, truth, rmse_cutoff=3e-4)
    plot_profile_nu(profile)

    overlays = [("Best fit", results[0].params)]
    if len(results) > 10:
        overlays.append(("10th fit", results[9].params))
    overlays.append(("Profile nu=1.15", profile[-3].params))
    plot_smile_overlays(F, strikes, T, target_vols, overlays)


if __name__ == "__main__":
    main()