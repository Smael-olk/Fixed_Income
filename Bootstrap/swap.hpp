// swaps.hpp
#pragma once
#include <vector>
#include <functional>
#include <cassert>

struct Swap {
    std::vector<double> fixed_times;
    std::vector<double> fixed_accruals;
    std::vector<double> float_times;
    std::vector<double> float_accruals;
    double start = 0.0;

    // The annuity: fixed leg's value per unit of rate.
    double annuity(std::function<double(double)> discount) const {
        double total = 0.0;
        for (size_t i = 0; i < fixed_times.size(); ++i)
            total += fixed_accruals[i] * discount(fixed_times[i]);
        return total;
    }

    // Floating leg from the forward rates the curve implies -- deliberately
    // NOT the telescoping shortcut, so the shortcut can be tested against it.
    double floating_leg_from_forwards(std::function<double(double)> discount) const {
        double total = 0.0;
        double previous = start;
        for (size_t i = 0; i < float_times.size(); ++i) {
            double t = float_times[i], d = float_accruals[i];
            double forward = (discount(previous) / discount(t) - 1.0) / d;
            total += d * forward * discount(t);
            previous = t;
        }
        return total;
    }

    double floating_leg_telescoped(std::function<double(double)> discount) const {
        assert(!float_times.empty());
        return discount(start) - discount(float_times.back());
    }

    double par_rate(std::function<double(double)> discount) const {
        return floating_leg_telescoped(discount) / annuity(discount);
    }
};