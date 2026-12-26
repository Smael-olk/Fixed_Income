#pragma once
#include <vector>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <limits>
#include <iostream>
#include <iomanip>

// What is interpolated between the curve's nodes.
enum class Interp {
    LinearZero,     // linear in zero rate -- forwards jump at nodes
    LinearLogDf,    // linear in ln P -- piecewise constant forwards
    LinearForward,  // piecewise linear forwards (continuous)
    MonotoneConvex  // Hagan-West; continuous, non-overshooting, non-local
};

// One bucket of the monotone convex construction, in local coord
// x = (t - start) / (end - start).
struct Bucket {
    double start = 0.0, end = 0.0;
    double discrete = 0.0;   // average forward over the bucket
    double g0 = 0.0, g1 = 0.0; // forward deviation from `discrete` at each end

    enum class RegionKind { Quadratic, FlatThenCurve, CurveThenFlat, Bowl };
    RegionKind kind = RegionKind::Quadratic;
    double eta = 0.0;   // where the pieces meet
    double a   = 0.0;   // common level for Bowl

    double g(double x) const {
        switch (kind) {
            case RegionKind::Quadratic:
                return g0 * (1.0 - 4.0*x + 3.0*x*x)
                     + g1 * (-2.0*x + 3.0*x*x);
            case RegionKind::FlatThenCurve: {
                if (x <= eta) return g0;
                double u = (x - eta) / (1.0 - eta);
                return g0 + (g1 - g0) * u * u;
            }
            case RegionKind::CurveThenFlat: {
                if (x >= eta) return g1;
                double u = (eta - x) / eta;
                return g1 + (g0 - g1) * u * u;
            }
            case RegionKind::Bowl: {
                if (x <= eta) {
                    double u = (eta - x) / eta;
                    return a + (g0 - a) * u * u;
                } else {
                    double u = (x - eta) / (1.0 - eta);
                    return a + (g1 - a) * u * u;
                }
            }
        }
        return 0.0;
    }

    double integral(double x) const {
        switch (kind) {
            case RegionKind::Quadratic:
                return g0 * (x - 2.0*x*x + x*x*x)
                     + g1 * (-(x*x) + x*x*x);
            case RegionKind::FlatThenCurve: {
                if (x <= eta) return g0 * x;
                double d = x - eta;
                return g0 * x + (g1 - g0) * d*d*d / (3.0 * (1.0-eta) * (1.0-eta));
            }
            case RegionKind::CurveThenFlat: {
                auto head = [&](double xx) {
                    double u = (eta - xx) / eta;
                    return g1 * xx + (g0 - g1) * eta / 3.0 * (1.0 - u*u*u);
                };
                if (x <= eta) return head(x);
                return head(eta) + g1 * (x - eta);
            }
            case RegionKind::Bowl: {
                auto head = [&](double xx) {
                    double u = (eta - xx) / eta;
                    return a * xx + (g0 - a) * eta / 3.0 * (1.0 - u*u*u);
                };
                if (x <= eta) return head(x);
                double d = x - eta;
                return head(eta) + a * d
                     + (g1 - a) * d*d*d / (3.0 * (1.0-eta) * (1.0-eta));
            }
        }
        return 0.0;
    }
};

// Classify a bucket into one of Hagan-West's four cases.
inline Bucket::RegionKind classify(double g0, double g1, double& out_eta, double& out_a) {
    const double TINY = 1e-12;
    out_eta = 0.0; out_a = 0.0;

    if ((g0 >= 0.0 && g1 >= 0.0) || (g0 <= 0.0 && g1 <= 0.0)) {
        double sum = g0 + g1;
        if (std::fabs(sum) < TINY) return Bucket::RegionKind::Quadratic;
        double eta = g1 / sum;
        if (!(eta > TINY && eta < 1.0 - TINY)) return Bucket::RegionKind::Quadratic;
        out_eta = eta;
        out_a   = -g0 * g1 / sum;
        return Bucket::RegionKind::Bowl;
    }

    double span = g1 - g0;
    if (std::fabs(span) < TINY) return Bucket::RegionKind::Quadratic;

    bool steep = (g0 < 0.0) ? (g1 > -2.0 * g0) : (g1 < -2.0 * g0);
    if (steep) {
        double eta = (g1 + 2.0 * g0) / span;
        if (eta > TINY && eta < 1.0 - TINY) {
            out_eta = eta;
            return Bucket::RegionKind::FlatThenCurve;
        }
        return Bucket::RegionKind::Quadratic;
    }

    bool shallow = (g0 > 0.0)
        ? (g1 > -0.5 * g0 && g1 < 0.0)
        : (g1 < -0.5 * g0 && g1 > 0.0);
    if (shallow) {
        double eta = 3.0 * g1 / span;
        if (eta > TINY && eta < 1.0 - TINY) {
            out_eta = eta;
            return Bucket::RegionKind::CurveThenFlat;
        }
    }

    return Bucket::RegionKind::Quadratic;
}

class Curve {
public:
    std::vector<double> times;
    std::vector<double> yields;
    std::vector<double> forwards;
    Interp interp = Interp::LinearZero;

    Curve() = default;
    Curve(std::vector<double> t, std::vector<double> y,
          std::vector<double> f, Interp i)
        : times(std::move(t)), yields(std::move(y)),
          forwards(std::move(f)), interp(i) {}

    std::vector<Bucket> buckets() const;
    double integrated(double t) const;
    double linear_zero(double t) const;

    double df(double t) const { return std::exp(-integrated(t)); }
    double zero(double t) const {
        if (t <= 0.0) return inst_forward(0.0);
        return integrated(t) / t;
    }
    double inst_forward(double t) const;
};

inline std::vector<Bucket> Curve::buckets() const {
    size_t n = times.size();
    if (n == 0) return {};

    std::vector<double> edges;
    edges.reserve(n + 1);
    edges.push_back(0.0);
    edges.insert(edges.end(), times.begin(), times.end());

    std::vector<double> discrete(n);
    for (size_t i = 0; i < n; ++i) {
        double previous = (i == 0) ? 0.0 : yields[i - 1];
        discrete[i] = (yields[i] - previous) / (edges[i + 1] - edges[i]);
    }

    std::vector<double> node(n + 1, 0.0);
    for (size_t j = 1; j < n; ++j) {
        double before = edges[j - 1], here = edges[j], after = edges[j + 1];
        double span = after - before;
        node[j] = (here - before) / span * discrete[j]
                + (after - here)  / span * discrete[j - 1];
    }
    if (n >= 1) {
        node[0] = discrete[0] - 0.5 * (node[std::min<size_t>(1, n)] - discrete[0]);
        node[n] = discrete[n - 1] - 0.5 * (node[n - 1] - discrete[n - 1]);
    }

    auto collar = [](double v, double limit) {
        return std::max(0.0, std::min(v, 2.0 * std::max(limit, 0.0)));
    };
    node[0] = collar(node[0], discrete[0]);
    node[n] = collar(node[n], discrete[n - 1]);
    for (size_t j = 1; j < n; ++j)
        node[j] = collar(node[j], std::min(discrete[j - 1], discrete[j]));

    std::vector<Bucket> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        double g0 = node[i]     - discrete[i];
        double g1 = node[i + 1] - discrete[i];
        Bucket b;
        b.start = edges[i];
        b.end   = edges[i + 1];
        b.discrete = discrete[i];
        b.g0 = g0; b.g1 = g1;
        b.kind = classify(g0, g1, b.eta, b.a);
        out.push_back(b);
    }
    return out;
}

inline double Curve::linear_zero(double t) const {
    size_t n = times.size();
    size_t i = std::lower_bound(times.begin(), times.end(), t) - times.begin();
    if (i == 0) return yields[0] / times[0];
    if (i >= n) return yields[n - 1] / times[n - 1];
    double t0 = times[i - 1], t1 = times[i];
    double z0 = yields[i - 1] / t0, z1 = yields[i] / t1;
    return z0 + (z1 - z0) * (t - t0) / (t1 - t0);
}

inline double Curve::integrated(double t) const {
    if (t <= 0.0) return 0.0;
    size_t n = times.size();
    if (n == 0) return 0.0;

    size_t i = std::lower_bound(times.begin(), times.end(), t) - times.begin();

    switch (interp) {
    case Interp::LinearZero:
        return t * linear_zero(t);

    case Interp::LinearLogDf: {
        if (i == 0) return t / times[0] * yields[0];
        if (i >= n) {
            size_t last = n - 1;
            double slope = (last == 0)
                ? yields[0] / times[0]
                : (yields[last] - yields[last - 1]) / (times[last] - times[last - 1]);
            return yields[last] + slope * (t - times[last]);
        }
        double t0 = times[i - 1], t1 = times[i];
        double y0 = yields[i - 1], y1 = yields[i];
        return y0 + (y1 - y0) * (t - t0) / (t1 - t0);
    }

    case Interp::LinearForward: {
        if (i == 0) return forwards[0] * t;
        if (i >= n) {
            size_t last = n - 1;
            return yields[last] + forwards[last] * (t - times[last]);
        }
        double t0 = times[i - 1], t1 = times[i];
        double f0 = forwards[i - 1], f1 = forwards[i];
        double h = t - t0;
        double slope = (f1 - f0) / (t1 - t0);
        return yields[i - 1] + f0 * h + 0.5 * slope * h * h;
    }

    case Interp::MonotoneConvex: {
        auto bs = buckets();
        if (bs.empty()) return 0.0;
        if (i >= n) {
            const Bucket& last = bs.back();
            double terminal = last.discrete + last.g1;
            return yields[n - 1] + terminal * (t - times[n - 1]);
        }
        const Bucket& b = bs[i];
        double width = b.end - b.start;
        double x = (t - b.start) / width;
        double before = (i == 0) ? 0.0 : yields[i - 1];
        return before + width * (b.discrete * x + b.integral(x));
    }
    }
    return 0.0;
}

inline double Curve::inst_forward(double t) const {
    size_t n = times.size();
    size_t i = std::lower_bound(times.begin(), times.end(), t) - times.begin();

    switch (interp) {
    case Interp::LinearZero: {
        double z = linear_zero(t);
        double zp = 0.0;
        if (i != 0 && i < n) {
            double t0 = times[i - 1], t1 = times[i];
            zp = (yields[i] / t1 - yields[i - 1] / t0) / (t1 - t0);
        }
        return z + t * zp;
    }

    case Interp::LinearLogDf: {
        if (i == 0) return yields[0] / times[0];
        if (i >= n) {
            size_t last = n - 1;
            return (last == 0)
                ? yields[0] / times[0]
                : (yields[last] - yields[last - 1]) / (times[last] - times[last - 1]);
        }
        return (yields[i] - yields[i - 1]) / (times[i] - times[i - 1]);
    }

    case Interp::LinearForward: {
        if (i == 0) return forwards[0];
        if (i >= n) return forwards[n - 1];
        double t0 = times[i - 1], t1 = times[i];
        double f0 = forwards[i - 1], f1 = forwards[i];
        return f0 + (f1 - f0) * (t - t0) / (t1 - t0);
    }

    case Interp::MonotoneConvex: {
        auto bs = buckets();
        if (bs.empty()) return 0.0;
        if (i >= n) {
            const Bucket& last = bs.back();
            return last.discrete + last.g1;
        }
        const Bucket& b = bs[i];
        double x = (t - b.start) / (b.end - b.start);
        return b.discrete + b.g(std::clamp(x, 0.0, 1.0));
    }
    }
    return 0.0;
}