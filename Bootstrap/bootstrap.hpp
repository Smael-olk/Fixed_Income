#pragma once
#include "curve.hpp"

// Value of a par instrument's fixed leg plus redemption.
inline double par_bond_price(const Curve& curve, double maturity,
                             double rate, double freq) {
    size_t n = std::max<size_t>(1, (size_t)std::llround(maturity * freq));
    double accrual = 1.0 / freq;
    double pv = 0.0;
    for (size_t k = 1; k <= n; ++k) {
        double t = maturity - (double)(n - k) * accrual;
        pv += rate * accrual * curve.df(t);
    }
    return pv + curve.df(maturity);
}

// Set node k's yield, keeping the scheme's parametrisation consistent.
inline void set_node(Curve& curve, size_t k, double y) {
    curve.yields[k] = y;
    if (curve.interp == Interp::LinearForward) {
        curve.forwards[k] = (k == 0)
            ? y / curve.times[0]
            : 2.0 * (y - curve.yields[k - 1])
                  / (curve.times[k] - curve.times[k - 1])
                - curve.forwards[k - 1];
    }
}

// Re-solve one node against the rest of the curve as it now stands.
inline void resolve_node(Curve& curve, size_t k, double t, double rate, double freq) {
    if (t <= 1.0 / freq + 1e-12) {
        double df = 1.0 / (1.0 + rate * t);
        set_node(curve, k, -std::log(df));
        return;
    }
    double lo = -0.5 * t, hi = 2.0 * t;
    for (int iter = 0; iter < 200; ++iter) {
        double mid = 0.5 * (lo + hi);
        set_node(curve, k, mid);
        if (par_bond_price(curve, t, rate, freq) > 1.0) lo = mid;
        else hi = mid;
        if (hi - lo < 1e-14) break;
    }
    set_node(curve, k, 0.5 * (lo + hi));
}

// One sweep: solve each node in turn, left to right.
inline Curve single_pass(const std::vector<double>& tenors,
                         const std::vector<double>& par_rates,
                         double freq, Interp interp) {
    assert(tenors.size() == par_rates.size());
    Curve curve({}, {}, {}, interp);

    for (size_t k = 0; k < tenors.size(); ++k) {
        double t = tenors[k], rate = par_rates[k];
        curve.times.push_back(t);
        curve.yields.push_back(rate * t);
        curve.forwards.push_back(rate);

        if (t <= 1.0 / freq + 1e-12) {
            double df = 1.0 / (1.0 + rate * t);
            set_node(curve, k, -std::log(df));
            continue;
        }

        double lo = -0.5 * t, hi = 2.0 * t;
        for (int iter = 0; iter < 200; ++iter) {
            double mid = 0.5 * (lo + hi);
            set_node(curve, k, mid);
            if (par_bond_price(curve, t, rate, freq) > 1.0) lo = mid;
            else hi = mid;
            if (hi - lo < 1e-14) break;
        }
        set_node(curve, k, 0.5 * (lo + hi));
    }
    return curve;
}

inline Curve bootstrap_par(const std::vector<double>& tenors,
                           const std::vector<double>& par_rates,
                           double freq, Interp interp) {
    Curve curve = single_pass(tenors, par_rates, freq, interp);

    if (interp == Interp::MonotoneConvex) {
        for (int sweep = 0; sweep < 100; ++sweep) {
            auto before = curve.yields;
            for (size_t k = 0; k < curve.times.size(); ++k)
                resolve_node(curve, k, tenors[k], par_rates[k], freq);
            double moved = 0.0;
            for (size_t i = 0; i < curve.yields.size(); ++i)
                moved = std::max(moved, std::fabs(curve.yields[i] - before[i]));
            if (moved < 1e-15) break;
        }
    }
    return curve;
}

// One snapshot per instrument, then one per monotone-convex sweep.
inline std::vector<Curve> bootstrap_par_stages(
        const std::vector<double>& tenors,
        const std::vector<double>& par_rates,
        double freq, Interp interp) {
    std::vector<Curve> stages;

    for (size_t k = 1; k <= tenors.size(); ++k) {
        std::vector<double> t(tenors.begin(), tenors.begin() + k);
        std::vector<double> r(par_rates.begin(), par_rates.begin() + k);
        stages.push_back(bootstrap_par(t, r, freq, interp));
    }

    if (interp == Interp::MonotoneConvex) {
        Curve curve = single_pass(tenors, par_rates, freq, interp);
        stages.push_back(curve);
        for (int sweep = 0; sweep < 8; ++sweep) {
            auto before = curve.yields;
            for (size_t k = 0; k < curve.times.size(); ++k)
                resolve_node(curve, k, tenors[k], par_rates[k], freq);
            stages.push_back(curve);
            double moved = 0.0;
            for (size_t i = 0; i < curve.yields.size(); ++i)
                moved = std::max(moved, std::fabs(curve.yields[i] - before[i]));
            if (moved < 1e-12) break;
        }
    }
    return stages;
}