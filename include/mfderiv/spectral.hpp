#pragma once
// Traces of functions of symmetric matrices whose entries are nested dual numbers, for fermions with a quasiparticle
// Hamiltonian H (Dirac, Nambu-Gorkov), which enter the effective potential through sum_i g(lambda_i) = Tr g(H).
//
// The eigenvalues of a matrix of dual numbers are not differentiated one by one, which fails at the degeneracies that
// symmetries produce. Instead V^T H V = D + N, with D the eigenvalues of the primal matrix and N the dual parts in its
// eigenbasis, and Tr g(D + N) is expanded in N. The expansion needs divided differences of g', which stay finite at
// degeneracies. Tr |H| and the continued eigenvalues hold for any nesting depth. The thermal trace holds up to second
// derivatives of Phi, which newton and closed_form_derivatives up to order 2 need. The gap solver of derivatives()
// takes the Hessian one layer deeper, so at T > 0 derivatives() is limited to order 1.

#include <cmath>
#include <vector>

#include <Eigen/Eigenvalues>

#include "core.hpp"

namespace mfd {

// eigenvalues (ascending) and orthonormal eigenvectors (columns) of a symmetric matrix
struct Eigensystem {
    MatrixXd vectors;
    VectorXd values;
};

inline Eigensystem eigensystem(const MatrixXd& m) {
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(m);
    return {es.eigenvectors(), es.eigenvalues()};
}

// ln(1 + u) for nested dual numbers, which autodiff lacks
template <class S>
S log1p(const S& u) {
    if constexpr (!ad::is_dual_v<S>) {
        return std::log1p(u);
    } else {
        using I = ad::inner_t<S>;
        return ad::make<S>(log1p<I>(u.val), I(u.grad / (1.0 + u.val)));
    }
}

namespace detail {

template <class S>
MatrixX<S> zeros(Index n) {
    MatrixX<S> m(n, n);
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) m(i, j) = S(0.0);
    return m;
}

template <class S>
MatrixX<S> product(const MatrixX<S>& A, const MatrixX<S>& B) {
    const Index n = A.rows();
    MatrixX<S> C(n, n);
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) {
            S c = A(i, 0) * B(0, j);
            for (Index k = 1; k < n; ++k) c += A(i, k) * B(k, j);
            C(i, j) = c;
        }
    return C;
}

// V^T M V without its primal part
template <class S>
MatrixX<S> dual_part(const MatrixX<S>& M, const MatrixXd& V) {
    const Index n = M.rows();
    MatrixX<S> T(n, n), R(n, n);
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) {
            S t = M(i, 0) * V(0, j);
            for (Index k = 1; k < n; ++k) t += M(i, k) * V(k, j);
            T(i, j) = t;
        }
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) {
            S r = V(0, i) * T(0, j);
            for (Index k = 1; k < n; ++k) r += V(k, i) * T(k, j);
            R(i, j) = r - ad::primal(r);
        }
    return R;
}

// F = F0 + E for f piecewise constant with value c_i at the eigenvalue d_i, from F^2 = q F + (1 - q) (q = 0 for the
// sign, q = 1 for a projector), order by order in the dual layers
template <class S, class Same>
MatrixX<S> spectral_correction(const MatrixX<S>& N, const VectorXd& d, const std::vector<double>& c, double q,
                               Same same) {
    const Index n = N.rows();
    MatrixX<S> E = zeros<S>(n);
    for (int it = 0; it < ad::depth<S>(); ++it) {
        MatrixX<S> F(n, n);
        if (it == 0) {
            for (Index i = 0; i < n; ++i)
                for (Index j = 0; j < n; ++j)
                    F(i, j) = same(i, j) ? S(0.0) : S((c[i] - c[j]) * N(i, j) / (d(i) - d(j)));
        } else {
            const MatrixX<S> EN = product(E, N), NE = product(N, E), EE = product(E, E);
            for (Index i = 0; i < n; ++i)
                for (Index j = 0; j < n; ++j)
                    F(i, j) = same(i, j) ? S(-EE(i, j) / (c[i] + c[j] - q))
                                         : S(((c[i] - c[j]) * N(i, j) + EN(i, j) - NE(i, j)) / (d(i) - d(j)));
        }
        E = F;
    }
    return E;
}

// g(l, T) = 2 T ln(2 cosh(l / 2T)) = |l| + 2 T ln(1 + exp(-|l| / T)) and its derivatives
struct Thermal {
    double g, g_l, g_ll, g_T, g_lT, g_TT;
};

inline Thermal thermal(double l, double T) {
    const double u = std::abs(l) / T, e = std::exp(-u), sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e));
    Thermal r;
    r.g = std::abs(l) + 2.0 * T * std::log1p(e);
    r.g_l = std::tanh(0.5 * l / T);
    r.g_ll = 0.5 / T * sech2;
    r.g_T = 2.0 * std::log1p(e) + 2.0 * u * e / (1.0 + e);
    r.g_lT = -l / T * r.g_ll;
    r.g_TT = 0.5 * u * u / T * sech2;
    return r;
}

// (g_l(a) - g_l(b)) / (a - b), without cancellation for a close to b
inline double thermal_divided_difference(double a, double b, double T) {
    const double x = 0.5 * a / T, y = 0.5 * b / T, z = x - y, s = std::abs(x) + std::abs(y);
    const double den = (1.0 + std::exp(-2.0 * std::abs(x))) * (1.0 + std::exp(-2.0 * std::abs(y)));
    double sinhc_e;  // sinh(z) exp(-s) / z
    if (std::abs(z) < 1e-4)
        sinhc_e = (1.0 + z * z / 6.0) * std::exp(-s);
    else
        sinhc_e = 0.5 * (std::exp(std::abs(z) - s) - std::exp(-std::abs(z) - s)) / std::abs(z);
    return 2.0 / T * sinhc_e / den;
}

}  // namespace detail

// Tr |M| with the eigensystem e of the primal matrix, which must have no zero eigenvalue
template <class S>
S trace_abs(const MatrixX<S>& M, const Eigensystem& e) {
    const Index n = M.rows();
    S r = S(e.values.cwiseAbs().sum());
    if constexpr (ad::is_dual_v<S>) {
        const MatrixX<S> N = detail::dual_part(M, e.vectors);
        std::vector<double> s(n);
        for (Index i = 0; i < n; ++i) s[i] = e.values(i) >= 0.0 ? 1.0 : -1.0;
        const MatrixX<S> E =
            detail::spectral_correction(N, e.values, s, 0.0, [&](Index i, Index j) { return s[i] == s[j]; });
        for (Index i = 0; i < n; ++i) r += s[i] * N(i, i) + e.values(i) * E(i, i);
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) r += N(i, j) * E(j, i);
    }
    return r;
}

// the eigenvalue of M that continues the simple eigenvalue e.values(a) of the primal matrix
template <class S>
S eigenvalue(const MatrixX<S>& M, const Eigensystem& e, Index a) {
    const Index n = M.rows();
    S r = S(e.values(a));
    if constexpr (ad::is_dual_v<S>) {
        const MatrixX<S> N = detail::dual_part(M, e.vectors);
        std::vector<double> c(n, 0.0);
        c[a] = 1.0;
        const MatrixX<S> E =
            detail::spectral_correction(N, e.values, c, 1.0, [&](Index i, Index j) { return (i == a) == (j == a); });
        r += N(a, a);
        for (Index i = 0; i < n; ++i) r += e.values(i) * E(i, i);
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) r += N(i, j) * E(j, i);
    }
    return r;
}

// Tr g(M, T) with g(l, T) = 2 T ln(2 cosh(l / 2T)) for T > 0, up to second derivatives in M and T
template <class S>
S trace_thermal(const MatrixX<S>& M, const Eigensystem& e, const S& T) {
    static_assert(ad::depth<S>() <= 2, "mfd::trace_thermal holds up to second derivatives");
    const Index n = M.rows();
    const double T0 = ad::primal(T);
    std::vector<detail::Thermal> th(n);
    double g0 = 0.0;
    for (Index i = 0; i < n; ++i) {
        th[i] = detail::thermal(e.values(i), T0);
        g0 += th[i].g;
    }
    S r = S(g0);
    if constexpr (ad::is_dual_v<S>) {
        // Tr g(D + N, T0 + tau) = sum g + sum g_l N_ii + 1/2 sum g_l[d_i, d_j] N_ij N_ji + tau (sum g_T + sum g_lT N_ii)
        // + 1/2 tau^2 sum g_TT, with tau and N of first order
        const MatrixX<S> N = detail::dual_part(M, e.vectors);
        const S tau = T - T0;
        double gT = 0.0, gTT = 0.0;
        S lin = S(0.0), mixed = S(0.0), quad = S(0.0);
        for (Index i = 0; i < n; ++i) {
            gT += th[i].g_T;
            gTT += th[i].g_TT;
            lin += th[i].g_l * N(i, i);
            mixed += th[i].g_lT * N(i, i);
            for (Index j = 0; j < n; ++j) {
                const double dd = i == j ? th[i].g_ll : detail::thermal_divided_difference(e.values(i), e.values(j), T0);
                quad += dd * (N(i, j) * N(j, i));
            }
        }
        r += lin + 0.5 * quad + tau * (gT + mixed) + 0.5 * gTT * (tau * tau);
    }
    return r;
}

// the same with the eigensystem computed here (eigenvalues only for doubles)
template <class S>
S trace_abs(const MatrixX<S>& M) {
    if constexpr (ad::is_dual_v<S>) {
        return trace_abs(M, eigensystem(detail::primal(M)));
    } else {
        return Eigen::SelfAdjointEigenSolver<MatrixXd>(M, Eigen::EigenvaluesOnly).eigenvalues().cwiseAbs().sum();
    }
}

template <class S>
S trace_thermal(const MatrixX<S>& M, const S& T) {
    if constexpr (ad::is_dual_v<S>) {
        return trace_thermal(M, eigensystem(detail::primal(M)), T);
    } else {
        const VectorXd l = Eigen::SelfAdjointEigenSolver<MatrixXd>(M, Eigen::EigenvaluesOnly).eigenvalues();
        double r = 0.0;
        for (Index i = 0; i < l.size(); ++i) r += std::abs(l(i)) + 2.0 * T * std::log1p(std::exp(-std::abs(l(i)) / T));
        return r;
    }
}

}  // namespace mfd
