// curve.hpp
// this code is heavily inspired by Sarthak Bagaria's rust implementation, an academic exercise
#pragma once
#include <vector>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <limits>
#include <optional>
#include <iostream>
#include <iomanip>

// What is interpolated between the curve's nodes.

enum class Interp {
    LinearZero, // linear in zero rate -- forwards jump at nodes
    LinearLogDf, // linear in ln P -- piecewise constant forwards
    LinearForward, // piecewise linear forward (continuous)
    MonotoneConvex
};

// One Bucket of the monotone convex construction, in local coord
// x = (t-start)/(end-start)

struct Bucket {
    double start, end;
    double discrete; // average forward over the bucket
    double g0, g1; // forward deviation from 'discrete' at each end

    // Which of Hagan-West's four cases this bucket falls in.
    enum class RegionKind {Quadratic, FlatThenCurve, CurveThenFlat, Bowl};
    RegionKind kind = RegionKind::Quadratic;
    double eta = 0.0; // where the pieces meet
    double a = 0.0; // common level for Bowl

    // g(x) :  deviation of the forward from the bucket average.
    double g(double x) const {
        switch(kind){
            
            case RegionKind::Quadratic: 
                return g0 * (1.0 - 4.0*x + 3.0*x*x) + g1 * (-2.0*x + 3.0*x*x); // standard quadratic basis 
            
                case RegionKind::FlatThenCurve: { // between 0 and eta : stepwise, 
                if(x<=eta) return g0;
                double u = (x-eta)/(1.0-eta);
                return g0 + (g1-g0)*u*u;
            }

            case RegionKind::CurveThenFlat: {
                if (x>= eta) return g1;
                double u = (eta-x)/eta;
                return g1 + (g0-g1)*u*u;
            }
            
            case RegionKind::Bowl:{
                if (x<= eta){
                    double u = (eta-x)/eta;
                    return a + (g0-a)*u*u;
                } else {
                    double u = (x-eta)/(1.0-eta);
                    return a + (g1-a) * u * u;
                }
            }
        }
        return 0.0; // unreachable
    }

    // integral of g from 0 to x, closed form. Analytic because the scheme's 
    // whole claim is exact repricing, quadrature would leave an error where the selling point is.
    double integral(double x) const {
        switch(kind){
            case RegionKind::Quadratic:
                return g0 * (x - 2.0 *x*x + x*x*x) + g1 * (-(x*x) + x*x*x);
            case RegionKind::FlatThenCurve: {
                if (x<=eta) return g0*x;
                double d = x-eta;
                return g0*x  + (g1-g0)*d*d*d / (3.0*(1.0-eta) * (1.0-eta));
            }
            case RegionKind::CurveThenFlat:{
                auto head = [&](double xx){
                    double u = (eta-xx)/eta;
                    return g1*xx + (g0-g1)*eta / 3.0*(1.0-u*u*u);
                };
                if (x<=eta) return head(x);
                return head(eta) + g1 *(x-eta);
            }
            case RegionKind::Bowl :{
                auto head = [&](double xx){
                    double u = (eta-xx)/eta;
                    return a*xx +(g0-a)*eta / 3.0 *(1.0-u*u*u);
                };
                if (x<=eta) return head(x);
                double d = x-eta;
                return head(eta) + a*d + (g1-a) *d*d*d /(3.0 * (1.0-eta) * (1-eta));
            }
        }
        return 0.0;
    }
};

// classify a bucket into one of Hagan-West's four cases.
static Bucket::RegionKind classify(double g0, double g1, double& out_eta, double& out_a){
    const double TINY = 1e-12;
    out_eta =0.0; out_a = 0.0;

    // Both ends on the same side of the average : the curve dips to a common
    //level in between and comes back(bowl)
    if ((g0 >=0.0 && g1 >= 0.0) || (g0<= 0.0 && g1<= 0.0)){
        double sum = g0+g1;
        if(std::fabs(sum)<TINY) return Bucket::RegionKind::Quadratic;
        double eta = g1/sum;
        if(!(eta>TINY && eta <1.0 - TINY)) return Bucket::RegionKind::Quadratic;
        out_eta = eta;
        out_a = -g0*g1 / sum;
        return Bucket::RegionKind::Bowl;
    }

    // Opposite signs from here on, so g1-g0 cannot vanish
    double span = g1-g0;
    if (std::fabs(span)<TINY) return Bucket::RegionKind::Quadratic;

    bool steep = (g0<0.0) ? (g1> -2.0 * g0) : (g1< -2.0 * g0);
    if(steep){
        double eta = (g1 + 2.0 * g0)/span;
        if(eta > TINY && eta < 1.0 - TINY){
            out_eta = eta;
            return Bucket::RegionKind::FlatThenCurve;
        }
        return Bucket::RegionKind::Quadratic;
    }

    bool shallow = (g0>0.0) ? (g1> -0.5 *g0 && g1 < 0.0) : (g1<-0.5*g0 && g1>0.0);
    if(shallow){
        double eta = 3.0 * g1/span;
        if(eta>TINY && eta <1.0 - TINY){
            out_eta = eta;
            return Bucket::RegionKind::CurveThenFlat;
        }
    }
    return Bucket::RegionKind::Quadratic;
}


class Curve {
    public :
        std::vector<double> times;
        std::vector<double> yields;
        std::vector<double> forwards;
        Interp interp = Interp::LinearZero;

        Curve() = default;
        Curve(std::vector<double> t, std::vector<double> y,std::vector<double> f, Interp i):
        times(std::move(t)), yields(std::move(y)), forwards(std::move(f)), interp(i) {}

        std::vector<Bucket> buckets() const;
        double integrated(double t) const;
        double linear_zero(double t) const;

        double df(double t) const {return std::exp(-integrated(t)); }
        double zero(double t) const  {
            if (t<=0) return inst_forward(0.0);
            return integrated(t)/t;
        }
        double inst_forward(double t) const;
        
};

inline std::vector<Bucket> Curve::buckets() const {
    size_t n = times.size();
    if (n==0) return {};

    std::vector<double> edges;
    edges.reserve(n+1);
    edges.push_back(0.0);
    edges.insert(edges.end(), times.begin(), times.end());

    std::vector<double> discrete(n);
    for(size_t i=0; i<n; ++i){
        double previous = (i==0) ? 0.0 : yields[i-1];
        discrete[i] = (yields[i] - previous) / (edges[i+1]-edges[i]);
    }

    std::vector<double> node(n+1, 0.0);
    for (size_t j =0; j<n; ++j) {
        double before = edges[j-1], here = edges[j], after = edges[j+1];
        double span = after - before;
        node[j] = (here-before) / span * discrete[j] + (after-here)/ span * discrete[j-1];
        
    }
    if (n>=1){
        node[0] = discrete[0] - 0.5* (node[std::min<size_t>(1,n)])-discrete[0];
        node[n] = discrete[n-1] -0.5*(node[n-1] - discrete[n-1]);
    }
    auto collar = [](double v, double limit){
        return std::max(0.0, std::min(v, 2.0 * std::max(limit, 0.0)));
    };
    node[0] = collar(node[0], discrete[0]);
    node[n] = collar(node[n])

}