// main.cpp
#include "curve.hpp"
#include "bootstrap.hpp"
#include "swap.hpp"
#include "daycount.hpp"
#include "posterior.hpp"
#include <cassert>
#include <iostream>

void test_the_stages_end_where_the_bootstrap_does();
void test_adding_an_instrument_moves_the_curve_already_built();
void test_only_the_non_local_scheme_needs_sweeping();

int main() {
    // Treasury Par Rates
    const std::vector<double> TENORS = {1.0/12, 1.5/12, 2.0/12, 3.0/12, 4.0/12, 6.0/12,
    1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0
    };
    const std::vector<double> RATES = {0.0435, 0.0444, 0.0448, 0.0446, 0.0457, 0.0466, 0.0477,
    0.0485, 0.0485, 0.0486, 0.0493, 0.0504, 0.0546, 0.0543
};

    // --- every scheme reprices every input ---
    for (Interp interp : {Interp::LinearZero, Interp::LinearLogDf,
                          Interp::LinearForward, Interp::MonotoneConvex}) {
        Curve c = bootstrap_par(TENORS, RATES, 2.0, interp);
        for (size_t k = 0; k < TENORS.size(); ++k) {
            double t = TENORS[k], r = RATES[k];
            double price = (t <= 0.5) ? c.df(t) * (1.0 + r * t)
                                      : par_bond_price(c, t, r, 2.0);
            assert(std::fabs(price - 1.0) < 1e-9);
        }
    }
    std::cout << "[ok] every scheme reprices every input\n";

    // --- monotone convex forwards continuous ---
    Curve mc = bootstrap_par(TENORS, RATES, 2.0, Interp::MonotoneConvex);
    for (double t : TENORS) {
        double before = mc.inst_forward(t - 1e-7);
        double after  = mc.inst_forward(t + 1e-7);
        assert(std::fabs(before - after) < 1e-5);
    }
    std::cout << "[ok] monotone convex has continuous forwards\n";

    // --- linear zero forwards jump at nodes ---
    Curve lz = bootstrap_par(TENORS, RATES, 2.0, Interp::LinearZero);
    {
        double before = lz.inst_forward(10.0 - 1e-7);
        double after  = lz.inst_forward(10.0 + 1e-7);
        assert(std::fabs(after - before) > 1e-3);
    }
    std::cout << "[ok] linear zero forwards jump at nodes\n";

    // --- monotone convex does not overshoot linear forwards ---
    {
        auto range = [](const Curve& c) {
            double lo = std::numeric_limits<double>::max();
            double hi = std::numeric_limits<double>::lowest();
            for (int i = 0; i < 3000; ++i) {
                double f = c.inst_forward(i * 0.01);
                lo = std::min(lo, f); hi = std::max(hi, f);
            }
            return std::pair<double,double>{lo, hi};
        };
        double mc_high = range(mc).second;
        Curve lf = bootstrap_par(TENORS, RATES, 2.0, Interp::LinearForward);
        double lf_high = range(lf).second;
        assert(mc_high < lf_high - 0.005);
        assert(mc_high < 0.065);
    }
    std::cout << "[ok] monotone convex does not overshoot\n";

    // --- monotone convex is not local ---
    {
        std::vector<double> bumped = RATES;
        bumped[7] += 0.0010;
        auto reach = [&](Interp interp) {
            Curve base  = bootstrap_par(TENORS, RATES,  2.0, interp);
            Curve moved = bootstrap_par(TENORS, bumped, 2.0, interp);
            return std::fabs(moved.inst_forward(9.0) - base.inst_forward(9.0));
        };
        assert(reach(Interp::LinearLogDf) < 1e-12);
        assert(reach(Interp::MonotoneConvex) > 1e-5);
    }
    std::cout << "[ok] monotone convex is not local\n";

    // --- the disagreement grows with each derivative ---
    {
        std::vector<Curve> curves;
        for (Interp i : {Interp::LinearZero, Interp::LinearLogDf,
                         Interp::LinearForward, Interp::MonotoneConvex})
            curves.push_back(bootstrap_par(TENORS, RATES, 2.0, i));

        auto spread_bp = [&](auto f) {
            double lo = std::numeric_limits<double>::max();
            double hi = std::numeric_limits<double>::lowest();
            for (const auto& c : curves) {
                double v = f(c);
                lo = std::min(lo, v); hi = std::max(hi, v);
            }
            return (hi - lo) * 1e4;
        };
        double worst_zero = 0.0, worst_forward = 0.0;
        for (int i = 1; i <= 600; ++i) {
            double t = i * 0.05;
            worst_zero    = std::max(worst_zero,    spread_bp([t](const Curve& c){ return c.zero(t); }));
            worst_forward = std::max(worst_forward, spread_bp([t](const Curve& c){ return c.inst_forward(t); }));
        }
        assert(worst_forward > 3.0 * worst_zero);
    }
    std::cout << "[ok] the disagreement grows with each derivative\n";

    // --- swap tests ---
    {
        Swap s;
        for (int i = 1; i <= 5; ++i) {
            s.fixed_times.push_back(i);
            s.fixed_accruals.push_back(1.0);
            s.float_times.push_back(i);
            s.float_accruals.push_back(1.0);
        }
        auto curve = [](double t) {
            return std::exp(-(0.02 * t + 0.004 * t * t / (1.0 + t)));
        };
        std::function<double(double)> disc = curve;
        double explicit_ = s.floating_leg_from_forwards(disc);
        double shortcut  = s.floating_leg_telescoped(disc);
        assert(std::fabs(explicit_ - shortcut) < 1e-14);
        double rate = s.par_rate(disc);
        double value = explicit_ - rate * s.annuity(disc);
        assert(std::fabs(value) < 1e-14);
        assert(rate > 0.015 && rate < 0.035);
    }
    std::cout << "[ok] swap telescoping and par rate\n";

    // --- day count tests ---
    {
        Date from{2026, 1, 15}, to{2026, 7, 15};
        double act360 = year_fraction(DayCount::Act360, from, to);
        double act365 = year_fraction(DayCount::Act365, from, to);
        double thirty = year_fraction(DayCount::Thirty360, from, to);
        assert(actual_days(from, to) == 181);
        assert(std::fabs(act360 - 181.0/360.0) < 1e-12);
        assert(std::fabs(act365 - 181.0/365.0) < 1e-12);
        assert(std::fabs(thirty - 0.5) < 1e-12);
        double gap = 10000.0 * 0.05 * (act360 - thirty);
        assert(std::fabs(gap - 1.39) < 0.01);
    }
    std::cout << "[ok] day count conventions disagree by more than a spread\n";

    // --- posterior tests ---
    {
        std::vector<double> g;
        for (int i = 1; i <= 120; ++i) g.push_back(i * 0.25);
        std::vector<double> qm = {2.0, 5.0, 10.0};
        std::vector<double> qz = {0.040, 0.042, 0.044};
        auto p = fit_curve(g, qm, qz, 1e-4, 0.04, 0.02, 3.0);
        auto at = [&](double t) {
            for (size_t i = 0; i < g.size(); ++i)
                if (std::fabs(g[i] - t) < 1e-9) return p.sd[i];
            return 0.0;
        };
        assert(at(1.0) < at(2.0) / 5.0);
        assert(at(30.0) > at(10.0) * 1.9);
        assert(std::fabs(at(30.0) - 0.02) < 1e-6);
    }
    std::cout << "[ok] posterior band tightest between quotes\n";

    // --- stage tests (separate TU) ---
    test_the_stages_end_where_the_bootstrap_does();
    test_adding_an_instrument_moves_the_curve_already_built();
    test_only_the_non_local_scheme_needs_sweeping();

    std::cout << "all tests passed\n";
    return 0;
}