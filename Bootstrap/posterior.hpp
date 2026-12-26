#pragma once
#include <vector>
#include <cmath>
#include <algorithm>

struct CurvePosterior {
    std::vector<double> grid;
    std::vector<double> mean;
    std::vector<double> sd;
};

// Gaussian elimination with partial pivoting.
inline std::vector<double> solve(const std::vector<std::vector<double>>& A,
                                 const std::vector<double>& b) {
    size_t n = b.size();
    std::vector<std::vector<double>> a(n, std::vector<double>(n + 1));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) a[i][j] = A[i][j];
        a[i][n] = b[i];
    }

    for (size_t i = 0; i < n; ++i) {
        size_t pivot = i;
        for (size_t r = i + 1; r < n; ++r)
            if (std::fabs(a[r][i]) > std::fabs(a[pivot][i])) pivot = r;
        std::swap(a[i], a[pivot]);

        for (size_t j = i + 1; j < n; ++j) {
            double factor = a[j][i] / a[i][i];
            for (size_t c = i; c <= n; ++c) a[j][c] -= factor * a[i][c];
        }
    }

    std::vector<double> x(n, 0.0);
    for (size_t idx = n; idx-- > 0; ) {
        double sum = 0.0;
        for (size_t j = idx + 1; j < n; ++j) sum += a[idx][j] * x[j];
        x[idx] = (a[idx][n] - sum) / a[idx][idx];
    }
    return x;
}

inline CurvePosterior fit_curve(const std::vector<double>& grid,
                                const std::vector<double>& quote_maturities,
                                const std::vector<double>& quote_zeros,
                                double quote_error,
                                double prior_level, double prior_sd,
                                double length_scale) {
    size_t n = grid.size(), m = quote_maturities.size();

    auto kernel = [&](double a, double b) {
        double d = (a - b) / length_scale;
        return prior_sd * prior_sd * std::exp(-0.5 * d * d);
    };
    std::vector<std::vector<double>> K(n, std::vector<double>(n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            K[i][j] = kernel(grid[i], grid[j]);

    // H: a zero rate is the average of forwards up to it.
    std::vector<std::vector<double>> H(m, std::vector<double>(n, 0.0));
    for (size_t j = 0; j < m; ++j) {
        size_t count = 0;
        for (size_t i = 0; i < n; ++i)
            if (grid[i] <= quote_maturities[j] + 1e-12) ++count;
        count = std::max<size_t>(1, count);
        for (size_t i = 0; i < count; ++i) H[j][i] = 1.0 / count;
    }

    std::vector<std::vector<double>> KH(n, std::vector<double>(m, 0.0));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < m; ++j) {
            double s = 0.0;
            for (size_t l = 0; l < n; ++l) s += K[i][l] * H[j][l];
            KH[i][j] = s;
        }

    std::vector<std::vector<double>> S(m, std::vector<double>(m, 0.0));
    for (size_t a = 0; a < m; ++a)
        for (size_t b = 0; b < m; ++b) {
            double s = 0.0;
            for (size_t i = 0; i < n; ++i) s += H[a][i] * KH[i][b];
            if (a == b) s += quote_error * quote_error;
            S[a][b] = s;
        }

    std::vector<double> residual(m);
    for (size_t j = 0; j < m; ++j) {
        double pred = 0.0;
        for (size_t i = 0; i < n; ++i) pred += H[j][i] * prior_level;
        residual[j] = quote_zeros[j] - pred;
    }
    std::vector<double> alpha = solve(S, residual);

    std::vector<double> mean(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double s = prior_level;
        for (size_t j = 0; j < m; ++j) s += KH[i][j] * alpha[j];
        mean[i] = s;
    }

    std::vector<double> sd(n);
    for (size_t i = 0; i < n; ++i) {
        std::vector<double> row(m);
        for (size_t j = 0; j < m; ++j) row[j] = KH[i][j];
        std::vector<double> beta = solve(S, row);
        double reduction = 0.0;
        for (size_t j = 0; j < m; ++j) reduction += row[j] * beta[j];
        sd[i] = std::sqrt(std::max(0.0, K[i][i] - reduction));
    }

    return CurvePosterior{grid, mean, sd};
}