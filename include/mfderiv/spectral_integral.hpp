#pragma once
// Momentum integrals of quasiparticle spectra, sum_k int dp w(p) Tr g(H_k(p)), for a Hamiltonian given by symmetric
// blocks H_k(p), with g = |.| at T = 0 and the thermal g of spectral.hpp at T > 0.
//
// At T = 0 the integrand has kinks where an eigenvalue crosses zero (Fermi surfaces), and at T > 0 structure on the
// scale T near them, and on the scale of the gap near the minima of gapped dispersions. A plan made at the primal
// point finds these features on a grid, refines them and cuts the momentum range into pieces graded on their scales,
// with a Gauss-Legendre rule on each piece. At T = 0 the zero crossings are breakpoints that move with x and chi. One
// chord step per dual layer on the continued eigenvalue lifts them to dual numbers, so the derivatives contain the
// boundary terms. The plan keeps the eigensystems of the primal blocks at the nodes, so evaluations at the same primal
// point, such as the Hessian of Phi, only expand in the dual parts. A model rebuilds the plan when the primal point
// changes. A reference Hamiltonian R, such as the vacuum, can be subtracted as Tr g(H_k) - Tr |R_k| at the same nodes,
// which keeps the cancellation at large momenta at rounding level.

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "quadrature.hpp"
#include "spectral.hpp"

namespace mfd {

struct SpectralOptions {
    int gauss = 16;             // nodes per piece
    double scan_step = 1.0;     // grid of the search for zero crossings and small gaps
    double scan_max = 2500.0;   // end of the search
    double piece = 30.0;        // longest piece up to `beyond` past the last feature
    double beyond = 100.0;      // farther from the last feature, pieces grow to a quarter of p
    double min_grading = 0.05;  // smallest grading scale
};

namespace detail {

// connected components of the off-diagonal pattern of a symmetric matrix
inline std::vector<std::vector<Index>> components(const MatrixXd& pattern) {
    const Index n = pattern.rows();
    std::vector<int> label(n, -1);
    std::vector<std::vector<Index>> comps;
    for (Index s = 0; s < n; ++s) {
        if (label[s] >= 0) continue;
        comps.push_back({});
        std::vector<Index> stack{s};
        label[s] = int(comps.size()) - 1;
        while (!stack.empty()) {
            const Index i = stack.back();
            stack.pop_back();
            comps.back().push_back(i);
            for (Index j = 0; j < n; ++j)
                if (j != i && label[j] < 0 && pattern(i, j) != 0.0) {
                    label[j] = label[s];
                    stack.push_back(j);
                }
        }
        std::sort(comps.back().begin(), comps.back().end());
    }
    return comps;
}

template <class S>
MatrixX<S> sub(const MatrixX<S>& M, const std::vector<Index>& idx) {
    const Index n = Index(idx.size());
    MatrixX<S> m(n, n);
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) m(i, j) = M(idx[i], idx[j]);
    return m;
}

}  // namespace detail

class SpectralIntegral {
public:
    // plan for the blocks ham(p) of the primal Hamiltonian at temperature T (T = 0 for Tr |H|) on [bounds.front(),
    // bounds.back()], with the inner bounds as breakpoints. ham(p) takes p of type double and autodiff::dual (for
    // dH/dp) and returns an indexable container of MatrixX of that type. It has to use the primal parts of x and chi,
    // also when they are autodiff::dual themselves, or their tangents enter dH/dp.
    template <class Ham>
    SpectralIntegral(const Ham& ham, const std::vector<double>& bounds, double T, const SpectralOptions& opt = {})
        : SpectralIntegral(ham, bounds, T, opt, nullptr) {}

    // the same with the reference blocks ref(p), which have the block structure of ham(p)
    template <class Ham, class Ref>
    SpectralIntegral(const Ham& ham, const std::vector<double>& bounds, double T, const SpectralOptions& opt,
                     const Ref& ref);

    // sum_k int dp w(p) Tr g(H_k(p)), with ham(p) for p of type S returning the blocks as MatrixX<S>, whose primal
    // part must be the planned Hamiltonian
    template <class S, class Ham, class W>
    S operator()(const Ham& ham, const S& T, const W& w) const {
        return evaluate(ham, T, w, nullptr);
    }

    // sum_k int dp w(p) (Tr g(H_k(p)) - Tr |R_k(p)|) for a plan with the reference
    template <class S, class Ham, class W, class Ref>
    S operator()(const Ham& ham, const S& T, const W& w, const Ref& ref) const {
        return evaluate(ham, T, w, ref);
    }

    // features the plan could not resolve
    const std::vector<std::string>& warnings() const { return warnings_; }

private:
    struct Kink {
        Index a;
        double p0, slope;
        Eigensystem e;
    };
    struct Breakpoint {
        double p0;
        int kink;  // index into kinks, or -1 for a fixed point
    };
    struct Node {
        int seg;
        double tau, w;
        Eigensystem e, e_ref;
    };
    struct Sub {
        int block;
        std::vector<Index> idx;
        std::vector<Kink> kinks;
        std::vector<Breakpoint> bps;
        std::vector<Node> nodes;
    };
    template <class S, class Ham, class W, class Ref>
    S evaluate(const Ham& ham, const S& T, const W& w, const Ref& ref) const;

    double T_;
    bool has_ref_;
    std::vector<Sub> subs_;
    std::vector<std::string> warnings_;
};

template <class Ham, class Ref>
SpectralIntegral::SpectralIntegral(const Ham& ham, const std::vector<double>& bounds, double T,
                                   const SpectralOptions& opt, const Ref& ref)
    : T_(T), has_ref_(!std::is_same_v<Ref, std::nullptr_t>) {
    const GaussLegendre rule(opt.gauss);
    const double lo = bounds.front(), hi = bounds.back(), scan_end = std::min(opt.scan_max, hi);
    const double eps = 1e-9 * opt.scan_step;
    const auto H1 = ham(lo + 0.37 * (scan_end - lo)), H2 = ham(lo + 0.71 * (scan_end - lo));
    for (int k = 0; k < int(H1.size()); ++k) {
        const MatrixXd pattern = MatrixXd(H1[k]).cwiseAbs() + MatrixXd(H2[k]).cwiseAbs();
        for (const std::vector<Index>& idx : detail::components(pattern)) {
            Sub sb;
            sb.block = k;
            sb.idx = idx;
            auto matrix = [&](double p) { return detail::sub<double>(MatrixXd(ham(p)[k]), idx); };
            auto evals = [&](double p) {
                return VectorXd(Eigen::SelfAdjointEigenSolver<MatrixXd>(matrix(p), Eigen::EigenvaluesOnly).eigenvalues());
            };
            auto negatives = [&](double p) { return int((evals(p).array() < 0.0).count()); };
            auto gap = [&](double p) { return evals(p).cwiseAbs().minCoeff(); };

            // zero crossings on the grid, also pairs hidden between two grid points near small minima of |lambda|
            std::vector<std::pair<double, double>> brackets, minima;  // minima: (p, gap) of gapped dispersions
            const int n = std::max(2, int((scan_end - lo) / opt.scan_step));
            std::vector<double> ps(n + 1), m(n + 1);
            std::vector<int> cnt(n + 1);
            for (int i = 0; i <= n; ++i) {
                ps[i] = i == 0 ? lo + 1e-6 * opt.scan_step : lo + i * (scan_end - lo) / n;
                const VectorXd e = evals(ps[i]);
                cnt[i] = int((e.array() < 0.0).count());
                m[i] = e.cwiseAbs().minCoeff();
            }
            for (int i = 0; i < n; ++i)
                if (cnt[i] != cnt[i + 1]) brackets.push_back({ps[i], ps[i + 1]});
            for (int i = 1; i < n; ++i) {
                if (!(m[i] < m[i - 1] && m[i] <= m[i + 1])) continue;
                if (cnt[i - 1] != cnt[i] || cnt[i] != cnt[i + 1]) continue;
                const double h = ps[i + 1] - ps[i];
                if (m[i] < 2.0 * h) {
                    const int nf = 400;
                    const double hf = 2.0 * h / nf;
                    int c0 = negatives(ps[i - 1]);
                    bool found = false;
                    for (int j = 1; j <= nf; ++j) {
                        const double pj = ps[i - 1] + j * hf;
                        const int cj = negatives(pj);
                        if (cj != c0) {
                            brackets.push_back({pj - hf, pj});
                            found = true;
                        }
                        c0 = cj;
                    }
                    if (found) continue;
                }
                double a = ps[i - 1], b = ps[i + 1];
                const double g = 0.5 * (std::sqrt(5.0) - 1.0);
                double c = b - g * (b - a), d = a + g * (b - a), fc = gap(c), fd = gap(d);
                for (int it = 0; it < 80 && b - a > eps; ++it) {
                    if (fc < fd) {
                        b = d;
                        d = c;
                        fd = fc;
                        c = b - g * (b - a);
                        fc = gap(c);
                    } else {
                        a = c;
                        c = d;
                        fc = fd;
                        d = a + g * (b - a);
                        fd = gap(d);
                    }
                }
                minima.push_back({0.5 * (a + b), gap(0.5 * (a + b))});
            }
            if (hi > scan_end && negatives(scan_end) != negatives(hi))
                warnings_.push_back("zero crossing beyond the search in block " + std::to_string(k));

            // refined zero crossings, kinks to lift at T = 0
            std::vector<double> crossings;
            for (auto [l, r] : brackets) {
                const int cl = negatives(l);
                if (std::abs(negatives(r) - cl) != 1)
                    warnings_.push_back("several eigenvalues cross zero together in block " + std::to_string(k));
                for (int it = 0; it < 200 && r - l > 1e-12 * std::max(opt.scan_step, r); ++it) {
                    const double mid = 0.5 * (l + r);
                    (negatives(mid) == cl ? l : r) = mid;
                }
                Kink kink;
                kink.p0 = 0.5 * (l + r);
                for (int it = 0; it < 4; ++it) {
                    kink.e = eigensystem(matrix(kink.p0));
                    kink.e.values.cwiseAbs().minCoeff(&kink.a);
                    autodiff::dual pd = kink.p0;
                    pd.grad = 1.0;
                    const MatrixXd dH = ad::tangent(detail::sub<autodiff::dual>(ham(pd)[k], idx));
                    kink.slope = kink.e.vectors.col(kink.a).dot(dH * kink.e.vectors.col(kink.a));
                    if (it < 3) kink.p0 -= kink.e.values(kink.a) / kink.slope;
                }
                if (kink.p0 <= lo || kink.p0 >= hi) continue;
                crossings.push_back(kink.p0);
                if (T > 0.0) {
                    sb.bps.push_back({kink.p0, -1});
                } else {
                    sb.bps.push_back({kink.p0, int(sb.kinks.size())});
                    sb.kinks.push_back(kink);
                }
            }

            // breakpoints, and pieces graded on T near zero crossings and on the gap near minima
            double last = lo;
            for (std::size_t i = 0; i + 1 < bounds.size(); ++i) last = std::max(last, bounds[i]);
            for (const auto& b : sb.bps) last = std::max(last, b.p0);
            for (auto [p, g] : minima) last = std::max(last, p);
            std::vector<Breakpoint> bps = sb.bps;
            for (auto [p, g] : minima)
                if (p > lo && p < hi) bps.push_back({p, -1});
            for (double b : bounds) bps.push_back({b, -1});
            std::sort(bps.begin(), bps.end(), [](const Breakpoint& a, const Breakpoint& b) { return a.p0 < b.p0; });
            sb.bps.clear();
            for (const Breakpoint& b : bps) {
                if (!sb.bps.empty() && b.p0 - sb.bps.back().p0 < eps) {
                    if (b.kink >= 0 && sb.bps.back().kink >= 0)
                        warnings_.push_back("two zero crossings coincide in block " + std::to_string(k));
                    if (b.kink >= 0) sb.bps.back() = b;
                    continue;
                }
                sb.bps.push_back(b);
            }
            auto local_scale = [&](double p) {
                double h = opt.piece;
                for (auto [pm, g] : minima) h = std::min(h, std::max(opt.min_grading, g) + std::abs(p - pm));
                if (T > 0.0)
                    for (double pc : crossings) h = std::min(h, std::max(opt.min_grading, T) + 0.5 * std::abs(p - pc));
                return p > last + opt.beyond ? std::max(h, 0.25 * p) : h;
            };
            for (int s = 0; s + 1 < int(sb.bps.size()); ++s) {
                const double a = sb.bps[s].p0, b = sb.bps[s + 1].p0, L = b - a;
                const std::vector<double> cuts = graded_cuts(a, b, local_scale);
                for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
                    const double len = cuts[c + 1] - cuts[c];
                    for (std::size_t g = 0; g < rule.t.size(); ++g) {
                        Node nd;
                        nd.seg = s;
                        nd.tau = (cuts[c] + len * rule.t[g] - a) / L;
                        nd.w = len * rule.w[g] / L;
                        nd.e = eigensystem(matrix(a + L * nd.tau));
                        if constexpr (!std::is_same_v<Ref, std::nullptr_t>)
                            nd.e_ref = eigensystem(detail::sub<double>(MatrixXd(ref(a + L * nd.tau)[k]), idx));
                        sb.nodes.push_back(std::move(nd));
                    }
                }
            }
            subs_.push_back(std::move(sb));
        }
    }
}

template <class S, class Ham, class W, class Ref>
S SpectralIntegral::evaluate(const Ham& ham, const S& T, const W& w, const Ref& ref) const {
    if (has_ref_ != !std::is_same_v<Ref, std::nullptr_t>)
        throw std::invalid_argument("mfd::SpectralIntegral: the reference must be given to the plan and the evaluation");
    S total = S(0.0);
    for (const Sub& sb : subs_) {
        std::vector<S> bp;
        for (const Breakpoint& b : sb.bps) {
            S p = S(b.p0);
            if (b.kink >= 0) {
                const Kink& kk = sb.kinks[b.kink];
                for (int it = 0; it < ad::depth<S>(); ++it) {
                    const S lam = eigenvalue(detail::sub<S>(ham(p)[sb.block], sb.idx), kk.e, kk.a);
                    p = p - (lam - ad::primal(lam)) / kk.slope;
                }
            }
            bp.push_back(p);
        }
        for (const Node& nd : sb.nodes) {
            const S L = bp[nd.seg + 1] - bp[nd.seg];
            const S p = bp[nd.seg] + L * nd.tau;
            const MatrixX<S> M = detail::sub<S>(ham(p)[sb.block], sb.idx);
            S g;
            if (T_ > 0.0) {
                if constexpr (ad::depth<S>() <= 2)
                    g = trace_thermal(M, nd.e, T);
                else
                    throw std::invalid_argument("mfd::SpectralIntegral: the thermal trace holds up to second derivatives");
            } else {
                g = trace_abs(M, nd.e);
            }
            if constexpr (!std::is_same_v<Ref, std::nullptr_t>)
                g -= trace_abs(detail::sub<S>(ref(p)[sb.block], sb.idx), nd.e_ref);
            total += (L * nd.w) * w(p) * g;
        }
    }
    return total;
}

}  // namespace mfd
