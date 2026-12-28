import matplotlib.pyplot as plt
import numpy as np
from calibrate import CalibrationResult
from diagnostics import ProfilePoint
from model import SABRParams, hagan_implied_vol


def plot_multi_start_scatter(
    results: list[CalibrationResult],
    truth: SABRParams,
    rmse_cutoff: float = 2e-4,
    out_path: str = "multistart_scatter.png",
) -> None:
    good = [r for r in results if r.rmse <= rmse_cutoff]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    if good:
        betas = [r.params.beta for r in good]
        nus = [r.params.nu for r in good]
        rhos = [r.params.rho for r in good]
        rmses_bps = [r.rmse * 1e4 for r in good]

        sc = axes[0].scatter(betas, nus, c=rmses_bps, cmap="viridis", alpha=0.85)
        axes[0].scatter([truth.beta], [truth.nu], c="red", marker="*", s=180, label="Truth")
        axes[0].set_xlabel("beta")
        axes[0].set_ylabel("nu")
        axes[0].set_title(f"Good-Fit Scatter (n={len(good)}, RMSE <= {rmse_cutoff*1e4:.1f} bps)")
        axes[0].legend()
        plt.colorbar(sc, ax=axes[0], label="RMSE (bps)")

        axes[1].scatter(rhos, nus, c=rmses_bps, cmap="viridis", alpha=0.85)
        axes[1].scatter([truth.rho], [truth.nu], c="red", marker="*", s=180, label="Truth")
        axes[1].set_xlabel("rho")
        axes[1].set_ylabel("nu")
        axes[1].set_title("rho vs. nu Trade-off")
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_profile_nu(points: list[ProfilePoint], out_path: str = "profile_nu.png") -> None:
    nus = [p.nu for p in points]
    rmses_bps = [p.rmse * 1e4 for p in points]
    rhos = [p.params.rho for p in points]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(nus, rmses_bps, "o-", color="tab:blue", label="RMSE (bps)")
    ax1.set_xlabel("Fixed nu")
    ax1.set_ylabel("RMSE (bps)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(nus, rhos, "s--", color="tab:orange", label="Refitted rho")
    ax2.set_ylabel("Refitted rho", color="tab:orange")

    plt.title("Profile Likelihood Over nu (beta fixed)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_smile_overlays(
    F: float,
    strikes: np.ndarray,
    T: float,
    target_vols: np.ndarray,
    candidates: list[tuple[str, SABRParams]],
    out_path: str = "smile_overlays.png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(strikes, target_vols * 100.0, "ko", label="Target / Truth")
    for label, p in candidates:
        vols = hagan_implied_vol(F, strikes, T, p) * 100.0
        ax.plot(strikes, vols, label=label)
    ax.set_xlabel("Strike K")
    ax.set_ylabel("Implied Volatility (%)")
    ax.set_title(f"Nearly Identical Smiles, Different Parameters (T={T}Y)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)