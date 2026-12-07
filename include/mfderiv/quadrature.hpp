#pragma once
// Fixed quadrature for integrals inside Phi. An adaptive rule cannot take dual numbers, and limits and breakpoints
// that depend on x and chi must move with them. With the breakpoints as dual numbers the nodes move along, so the
// derivatives of the quadrature contain the boundary terms, which matter at kinks of the integrand such as Fermi
// surfaces at T = 0.

#include <cmath>
#include <vector>

#include "core.hpp"

namespace mfd {

// n-point Gauss-Legendre rule on [0, 1]
struct GaussLegendre {
    std::vector<double> t, w;
    explicit GaussLegendre(int n = 16) : t(n), w(n) {
        const double pi = 3.14159265358979323846;
        for (int i = 0; i < n; ++i) {
            double z = std::cos(pi * (i + 0.75) / (n + 0.5)), dp = 0.0;
            for (int it = 0; it < 100; ++it) {
                double p0 = 1.0, p1 = 0.0;
                for (int j = 1; j <= n; ++j) {
                    const double p2 = p1;
                    p1 = p0;
                    p0 = ((2.0 * j - 1.0) * z * p1 - (j - 1.0) * p2) / j;
                }
                dp = n * (z * p0 - p1) / (z * z - 1.0);
                const double dz = p0 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-16) break;
            }
            t[i] = 0.5 * (1.0 - z);
            w[i] = 1.0 / ((1.0 - z * z) * dp * dp);
        }
    }
};

// sum over the pieces [points[i], points[i + 1]] of the rule, with f(p) for p of type S
template <class S, class F>
S integrate(const F& f, const std::vector<S>& points, const GaussLegendre& rule = GaussLegendre()) {
    S total = S(0.0);
    for (std::size_t i = 0; i + 1 < points.size(); ++i) {
        const S L = points[i + 1] - points[i];
        for (std::size_t k = 0; k < rule.t.size(); ++k) total += (rule.w[k] * L) * f(S(points[i] + rule.t[k] * L));
    }
    return total;
}

// cuts of [a, b] whose spacing follows the local scale h(p), from both ends towards the middle
template <class H>
std::vector<double> graded_cuts(double a, double b, const H& h) {
    const double mid = 0.5 * (a + b);
    std::vector<double> left{a}, right{b};
    while (left.back() + h(left.back()) < mid) left.push_back(left.back() + h(left.back()));
    while (right.back() - h(right.back()) > mid) right.push_back(right.back() - h(right.back()));
    if (left.size() > 1 && mid - left.back() < 0.3 * h(left.back())) left.pop_back();
    if (right.size() > 1 && right.back() - mid < 0.3 * h(right.back())) right.pop_back();
    std::vector<double> cuts = left;
    cuts.push_back(mid);
    cuts.insert(cuts.end(), right.rbegin(), right.rend());
    return cuts;
}

}  // namespace mfd
