// stage_tests.cpp
#include "bootstrap.hpp"
#include <cassert>
#include <iostream>

static void market(std::vector<double>& t, std::vector<double>& r) {
    t = {1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0};
    r = {0.0412, 0.0408, 0.0406, 0.0411, 0.0421, 0.0435, 0.0477, 0.0488};
}

void test_the_stages_end_where_the_bootstrap_does() {
    std::vector<double> t, r; market(t, r);
    for (Interp interp : {Interp::LinearForward, Interp::MonotoneConvex}) {
        auto stages = bootstrap_par_stages(t, r, 2.0, interp);
        Curve finished = bootstrap_par(t, r, 2.0, interp);
        assert(!stages.empty());
        const Curve& last = stages.back();
        for (size_t i = 0; i < last.yields.size(); ++i)
            assert(std::fabs(last.yields[i] - finished.yields[i]) < 1e-10);
    }
    std::cout << "[ok] stages end where the bootstrap does\n";
}

void test_adding_an_instrument_moves_the_curve_already_built() {
    std::vector<double> t, r; market(t, r);
    auto stages = bootstrap_par_stages(t, r, 2.0, Interp::MonotoneConvex);

    auto full_area = [](const Curve& c) { return 3.0*c.zero(3.0) - 2.0*c.zero(2.0); };
    auto half_area = [](const Curve& c) { return 2.5*c.zero(2.5) - 2.0*c.zero(2.0); };
    double full_move = std::fabs(full_area(stages[5]) - full_area(stages[2]));
    double half_move = std::fabs(half_area(stages[5]) - half_area(stages[2]));
    assert(half_move > 40.0 * full_move);

    double zero_move = std::fabs(stages[2].zero(3.0) - stages[5].zero(3.0)) * 1e4;
    double fwd_move  = std::fabs(stages[2].inst_forward(3.0)
                               - stages[5].inst_forward(3.0)) * 1e4;
    assert(zero_move > 1e-4);
    assert(zero_move < 0.01);
    assert(fwd_move > 100.0 * zero_move);
    std::cout << "[ok] adding an instrument moves the curve already built\n";
}

void test_only_the_non_local_scheme_needs_sweeping() {
    std::vector<double> t, r; market(t, r);
    auto local    = bootstrap_par_stages(t, r, 2.0, Interp::LinearForward);
    auto nonlocal = bootstrap_par_stages(t, r, 2.0, Interp::MonotoneConvex);
    assert(local.size() == t.size());
    assert(nonlocal.size() > t.size());
    std::cout << "[ok] only the non-local scheme needs sweeping\n";
}