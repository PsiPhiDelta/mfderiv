// Traces of symmetric matrices of dual numbers, quadrature with moving breakpoints and spectral integrals, against
// closed forms evaluated with autodiff on scalar expressions, and a model with a pairing gap against finite
// differences of its pressure.

#include <cmath>
#include <string>
#include <type_traits>

#include <mfderiv/mfderiv.hpp>

#include "check.hpp"

namespace {

using D1 = autodiff::dual;
using D2 = autodiff::detail::Dual<D1, D1>;
const double pi = 3.14159265358979323846;

// second-order dual with tangent tx in the inner and ty in the outer layer
D2 seed(double v, double tx, double ty) {
    D2 r = v;
    r.val.grad = tx;
    r.grad.val = ty;
    return r;
}

void compare(const D2& value, const D2& expected, double rtol, const std::string& what) {
    check::close(value.val.val, expected.val.val, rtol, what + " value", 1e-14);
    check::close(value.val.grad, expected.val.grad, rtol, what + " d/dx", 1e-12);
    check::close(value.grad.val, expected.grad.val, rtol, what + " d/dy", 1e-12);
    check::close(value.grad.grad, expected.grad.grad, rtol, what + " d2/dxdy", 1e-11);
}

// R^T diag(h, h) R with h = [[a, b], [b, -a]] and a fixed rotation R that mixes the two copies, eigenvalues
// +-sqrt(a^2 + b^2), each twice
template <class S>
mfd::MatrixX<S> doublet(const S& a, const S& b) {
    mfd::MatrixXd R = mfd::MatrixXd::Identity(4, 4);
    const double c = std::cos(0.7), s = std::sin(0.7), c2 = std::cos(-1.3), s2 = std::sin(-1.3);
    mfd::MatrixXd G1 = mfd::MatrixXd::Identity(4, 4), G2 = mfd::MatrixXd::Identity(4, 4);
    G1(0, 2) = -s, G1(2, 0) = s, G1(0, 0) = G1(2, 2) = c;
    G2(1, 3) = -s2, G2(3, 1) = s2, G2(1, 1) = G2(3, 3) = c2;
    R = G1 * G2;
    mfd::MatrixX<S> h = mfd::detail::zeros<S>(4);
    h(0, 0) = a, h(1, 1) = -a, h(0, 1) = h(1, 0) = b;
    h(2, 2) = a, h(3, 3) = -a, h(2, 3) = h(3, 2) = b;
    mfd::MatrixX<S> m = mfd::detail::zeros<S>(4);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                for (int l = 0; l < 4; ++l) m(i, j) += R(k, i) * h(k, l) * R(l, j);
    return m;
}

void traces() {
    using std::cos;
    using std::exp;
    using std::log;
    using std::sqrt;
    const D2 x = seed(0.4, 1.0, 0.0), y = seed(-0.3, 0.0, 1.0);
    const D2 a = cos(x) + 0.3 * x * y, b = 0.5 + x * x * x - 0.2 * y, r = sqrt(a * a + b * b);
    const mfd::MatrixX<D2> M = doublet(a, b);
    compare(mfd::trace_abs(M), D2(4.0 * r), 1e-12, "Tr |H| with degenerate eigenvalues");

    // the continued eigenvalue needs a simple eigenvalue
    mfd::MatrixX<D2> h = mfd::detail::zeros<D2>(2);
    h(0, 0) = a, h(1, 1) = -a, h(0, 1) = h(1, 0) = b;
    compare(mfd::eigenvalue(h, mfd::eigensystem(mfd::detail::primal(h)), 1), r, 1e-12, "eigenvalue of a 2x2");

    const D2 T = 0.2 + 0.1 * x - 0.05 * y;
    const D2 g = r + 2.0 * T * log(1.0 + exp(-r / T));
    compare(mfd::trace_thermal(M, T), D2(4.0 * g), 1e-12, "Tr g(H, T) with degenerate eigenvalues");

    const D2 u = 0.3 * x;
    compare(mfd::log1p(u), D2(log(1.0 + u)), 1e-14, "log1p");
}

void quadrature() {
    // int_0^1 |p - c| dp = (c^2 + (1 - c)^2) / 2, whose second derivative is the jump of the slope at the kink
    const D2 c = seed(0.35, 1.0, 1.0);
    auto f = [&](const D2& p) { return mfd::ad::primal(p) < mfd::ad::primal(c) ? D2(c - p) : D2(p - c); };
    const D2 I = mfd::integrate(f, std::vector<D2>{D2(0.0), c, D2(1.0)});
    compare(I, D2(0.5 * (c * c + (1.0 - c) * (1.0 - c))), 1e-13, "kink at a moving breakpoint");
}

// H(p) = [[p - mu, D], [D, mu - p]], Tr g = 2 g(sqrt((p - mu)^2 + D^2))
template <class P, class S>
std::vector<mfd::MatrixX<P>> pairing(const P& p, const S& mu, const S& D) {
    P m, d;
    if constexpr (std::is_same_v<P, S>) {
        m = mu, d = D;
    } else {
        m = P(mfd::ad::primal(mu)), d = P(mfd::ad::primal(D));
    }
    mfd::MatrixX<P> h(2, 2);
    h(0, 0) = p - m, h(1, 1) = m - p, h(0, 1) = h(1, 0) = d;
    return {h};
}

// reference: composite Gauss-Legendre on many equal pieces with a breakpoint at mu
template <class F>
D2 reference(const F& f, double mu0, double L) {
    std::vector<D2> pts;
    for (int i = 0; i <= 4000; ++i) pts.push_back(D2(mu0 * i / 4000.0));
    for (int i = 1; i <= 4000; ++i) pts.push_back(D2(mu0 + (L - mu0) * i / 4000.0));
    return mfd::integrate(f, pts, mfd::GaussLegendre(8));
}

void spectral_integrals() {
    using std::abs;
    using std::exp;
    using std::log;
    using std::sqrt;
    const double L = 1.0;
    mfd::SpectralOptions opt;
    opt.scan_step = 2e-3, opt.scan_max = L, opt.piece = 0.05, opt.beyond = 0.2, opt.min_grading = 1e-4;
    auto w = [](const D2& p) { return D2(p * p); };

    // T = 0 without gap: 2 int_0^L p^2 |p - mu| = 2 (mu^4 / 6 + L^4 / 4 - mu L^3 / 3), the Fermi surface moves with mu
    {
        const D2 mu = seed(0.4, 1.0, 1.0), D = 0.0;
        auto plan_ham = [&](const auto& p) { return pairing(p, mu, D); };
        auto ham = [&](const D2& p) { return pairing(p, mu, D); };
        const mfd::SpectralIntegral I(plan_ham, {0.0, L}, 0.0, opt);
        const D2 exact = 2.0 * (mu * mu * mu * mu / 6.0 + L * L * L * L / 4.0 - mu * L * L * L / 3.0);
        compare(I(ham, D2(0.0), w), exact, 1e-12, "T = 0 Fermi surface");
    }
    // the vacuum subtracted at the same nodes, 2 int_0^L p^2 (|p - mu| - p) = 2 (mu^4 / 6 - mu L^3 / 3)
    {
        const D2 mu = seed(0.4, 1.0, 1.0), D = 0.0, zero = 0.0;
        auto plan_ham = [&](const auto& p) { return pairing(p, mu, D); };
        auto ham = [&](const D2& p) { return pairing(p, mu, D); };
        auto vacuum = [&](const auto& p) { return pairing(p, zero, zero); };
        const mfd::SpectralIntegral I(plan_ham, {0.0, L}, 0.0, opt, vacuum);
        const D2 exact = 2.0 * (mu * mu * mu * mu / 6.0 - mu * L * L * L / 3.0);
        compare(I(ham, D2(0.0), w, vacuum), exact, 1e-12, "T = 0 with the vacuum subtracted");
    }
    // T = 0 with a small gap, and T > 0 without gap, against fine quadratures of the closed-form integrands
    {
        const D2 mu = seed(0.4, 1.0, 0.0), D = seed(0.004, 0.0, 1.0);
        auto plan_ham = [&](const auto& p) { return pairing(p, mu, D); };
        auto ham = [&](const D2& p) { return pairing(p, mu, D); };
        const mfd::SpectralIntegral I(plan_ham, {0.0, L}, 0.0, opt);
        auto f = [&](const D2& p) { return D2(2.0 * p * p * sqrt((p - mu) * (p - mu) + D * D)); };
        compare(I(ham, D2(0.0), w), reference(f, 0.4, L), 1e-9, "T = 0 small gap");
    }
    {
        const D2 mu = seed(0.4, 1.0, 0.0), T = seed(0.01, 0.0, 1.0), D = 0.0;
        auto plan_ham = [&](const auto& p) { return pairing(p, mu, D); };
        auto ham = [&](const D2& p) { return pairing(p, mu, D); };
        const mfd::SpectralIntegral I(plan_ham, {0.0, L}, 0.01, opt);
        auto f = [&](const D2& p) {
            const D2 l = abs(p - mu);
            return D2(2.0 * p * p * (l + 2.0 * T * log(1.0 + exp(-l / T))));
        };
        compare(I(ham, T, w), reference(f, 0.4, L), 1e-9, "T > 0 Fermi surface");
    }
}

// one fermion with a pairing gap, Phi = D^2 / 4G - 1/pi^2 int_0^L dp p^2 g(E), E = sqrt((p - mu)^2 + D^2), with
// x = (T, mu), or x = (mu) at T = 0
struct Pairing {
    double L = 600.0, G = 6e-6;
    mfd::SpectralOptions opt;
    Pairing() { opt.scan_max = L; }
    template <class S>
    S operator()(const mfd::VectorX<S>& x, const mfd::VectorX<S>& chi) const {
        const bool thermal = x.size() == 2;
        const S T = thermal ? x(0) : S(0.0), mu = x(x.size() - 1), D = chi(0);
        auto plan_ham = [&](const auto& p) { return pairing(p, mu, D); };
        auto ham = [&](const S& p) { return pairing(p, mu, D); };
        const mfd::SpectralIntegral I(plan_ham, {0.0, L}, mfd::ad::primal(T), opt);
        return D * D / (4.0 * G) - I(ham, T, [](const S& p) { return S(p * p); }) / (2.0 * pi * pi);
    }
};

void model() {
    const Pairing phi;
    // T > 0: closed forms against finite differences of the pressure
    mfd::VectorXd x(2), chi0(1);
    x << 10.0, 400.0;
    chi0 << 40.0;
    const mfd::VectorXd chi = mfd::newton(phi, x, chi0).chi;
    check::truth(chi(0) > 1.0, "nonzero gap at T > 0");
    const auto c = mfd::closed_form_derivatives(phi, x, chi, 2);
    const auto r = mfd::derivatives(phi, x, chi, 1);
    for (int a = 0; a < 2; ++a) check::close(r.dP(a), c.dP(a), 1e-10, "densities, " + std::to_string(a));
    auto P = [&](const mfd::VectorXd& y) { return mfd::pressure(phi, y, chi); };
    auto second = [&](int a, int b, double h) {
        const mfd::VectorXd ea = mfd::VectorXd::Unit(2, a) * h, eb = mfd::VectorXd::Unit(2, b) * h;
        return (P(x + ea + eb) - P(x + ea - eb) - P(x - ea + eb) + P(x - ea - eb)) / (4.0 * h * h);
    };
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const double fd = (4.0 * second(a, b, 0.03125) - second(a, b, 0.0625)) / 3.0;
            check::close(c.d2P(a, b), fd, 1e-6, "finite differences, d2P(" + std::to_string(a) + std::to_string(b) + ")");
        }
    // T = 0: |H| at any depth, the gap solver to third order against the closed forms
    mfd::VectorXd x0(1);
    x0 << 400.0;
    const auto g = mfd::derivatives(phi, x0, chi0, 3);
    check::truth(g.chi(0) > 1.0, "nonzero gap at T = 0");
    const auto c0 = mfd::closed_form_derivatives(phi, x0, g.chi, 3);
    check::close(g.d2P(0, 0), c0.d2P(0, 0), 1e-9, "T = 0, d2P");
    check::close(g.d3P[0](0, 0), c0.d3P[0](0, 0), 1e-7, "T = 0, d3P");
}

}  // namespace

int main() {
    traces();
    quadrature();
    spectral_integrals();
    model();
    return check::report("test_spectral");
}
