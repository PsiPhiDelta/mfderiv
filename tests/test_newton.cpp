// Newton iteration along a soft direction: a stiff field y coupled to a gap Delta near its onset,
// Phi = k y^2 / 2 + c y Delta^2 + a Delta^2 / 2 + b Delta^4 / 4 - x y. Eliminating y gives
// -x^2 / (2k) + A Delta^2 + B Delta^4 with A = a / 2 + x c / k and B = b / 4 - c^2 / (2k).

#include <cmath>
#include <cstdio>
#include <string>

#include <mfderiv/mfderiv.hpp>

#include "check.hpp"

namespace {

struct SoftGap {
    double k = 1.0, c = 1.0, a = -1e-6, b = 3.0;
    template <class S>
    S operator()(const mfd::VectorX<S>& x, const mfd::VectorX<S>& chi) const {
        const S& y = chi(0);
        const S& D = chi(1);
        return 0.5 * k * y * y + c * y * D * D + 0.5 * a * D * D + 0.25 * b * D * D * D * D - x(0) * y;
    }
};

}  // namespace

int main() {
    const SoftGap phi;
    for (double x0 : {0.0, 2e-7, -1e-6}) {
        char tag_[32];
        std::snprintf(tag_, sizeof tag_, "x=%g", x0);
        const std::string tag = tag_;
        mfd::VectorXd x(1);
        x << x0;
        const double A = 0.5 * phi.a + x0 * phi.c / phi.k, B = 0.25 * phi.b - 0.5 * phi.c * phi.c / phi.k;
        const double D2 = -A / (2.0 * B), D = std::sqrt(D2), y = (x0 - phi.c * D2) / phi.k;
        for (double start : {2.0, 3.0, 0.8}) {
            // the stiff equation solved, the gap off by a factor
            const double D0 = start * D;
            mfd::VectorXd chi0(2);
            chi0 << (x0 - phi.c * D0 * D0) / phi.k, D0;
            const mfd::NewtonResult r = mfd::newton(phi, x, chi0);
            const std::string s = tag + " start " + std::to_string(start);
            check::truth(r.converged && r.iterations <= 10, s + ": converged in " + std::to_string(r.iterations));
            check::close(r.chi(1), D, 1e-12, s + ": Delta");
            check::close(r.chi(0), y, 1e-12, s + ": y");
        }
        const auto p = mfd::closed_form_derivatives(phi, x, mfd::newton(phi, x, (mfd::VectorXd(2) << y, 2 * D).finished()).chi);
        check::close(p.P, x0 * x0 / (2.0 * phi.k) + A * A / (4.0 * B), 1e-12, tag + ": P");
        check::close(p.d2P(0, 0), 1.0 / phi.k + phi.c * phi.c / (2.0 * B * phi.k * phi.k), 1e-10, tag + ": d2P");
    }
    return check::report("test_newton");
}
