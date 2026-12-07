// Test suite for linsolve (sparse CSR). Every test runs against every backend
// available on this machine (CPU always; CUDA / Metal when compiled in and a
// device exists), for each method the backend supports and for each precision.
//
// Correctness is judged independently of the library: residuals and forward
// errors are recomputed here in double precision from the CSR data.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "iterative.hpp"  // detail::compute_coloring (tested directly)
#include "linsolve/linsolve.hpp"
#include "linsolve/stencil.hpp"

using namespace linsolve;

// ---------------------------------------------------------------------------
// Tiny test harness
// ---------------------------------------------------------------------------
static int g_checks = 0;
static int g_failures = 0;
static std::string g_ctx;  // "backend / precision / method" shown on failures

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::printf("    FAIL [%s] line %d: %s\n", g_ctx.c_str(), __LINE__, #cond);    \
        }                                                                                  \
    } while (0)

#define CHECK_MSG(cond, ...)                                                               \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::printf("    FAIL [%s] line %d: %s  -> ", g_ctx.c_str(), __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                                      \
            std::printf("\n");                                                             \
        }                                                                                  \
    } while (0)

template <class T> constexpr bool is_f32 = std::is_same_v<T, float>;
template <class T> const char* prec_name() { return is_f32<T> ? "float" : "double"; }

// Default tolerances the library selects when SolveOptions::tolerance == 0.
template <class T> constexpr double auto_tol() { return is_f32<T> ? 1e-4 : 1e-10; }
// Residuals are recomputed here in double while the backend works in T.
constexpr double kResidualSlack = 10.0;

// ---------------------------------------------------------------------------
// Problem generators: sparse rows are built in double, then rounded to T.
// ---------------------------------------------------------------------------
using Row = std::vector<std::pair<int, double>>;  // (column, value)

template <class T>
struct Problem {
    int n = 0;
    std::vector<int> rp, ci;
    std::vector<T> val, b, xtrue;
    CsrMatrix<T> A() const {
        CsrMatrix<T> m;
        m.n = n;
        m.row_ptr = rp.data();
        m.col_idx = ci.data();
        m.values = val.data();
        return m;
    }
};

static std::vector<double> make_xtrue(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = u(rng) + 0.5 * std::sin(0.37 * i);
    return x;
}

// b = A x_true accumulated in double from the *rounded* matrix entries.
template <class T>
static Problem<T> finish(const std::vector<Row>& rows, const std::vector<double>& xt) {
    Problem<T> p;
    p.n = static_cast<int>(rows.size());
    p.rp.push_back(0);
    for (const Row& r : rows) {
        for (auto [j, v] : r) {
            p.ci.push_back(j);
            p.val.push_back(T(v));
        }
        p.rp.push_back(static_cast<int>(p.ci.size()));
    }
    p.xtrue.assign(xt.begin(), xt.end());
    p.b.resize(p.n);
    for (int i = 0; i < p.n; ++i) {
        double s = 0;
        for (int k = p.rp[i]; k < p.rp[i + 1]; ++k) s += double(p.val[k]) * double(p.xtrue[p.ci[k]]);
        p.b[i] = T(s);
    }
    return p;
}

// 7-point stencil on an nx*ny*nz grid: unit diffusion + first-order upwind advection with
// velocity (vx, vy, vz) + reaction `shift`. v = 0 gives the SPD 3-D Poisson matrix; v != 0
// gives a nonsymmetric (but diagonally dominant M-matrix) transport operator.
static std::vector<Row> rows_stencil7(int nx, int ny, int nz, double vx, double vy, double vz, double shift) {
    std::vector<Row> rows(static_cast<size_t>(nx) * ny * nz);
    auto up = [](double v) { return v > 0 ? v : 0.0; };   // inflow from the minus side
    auto dn = [](double v) { return v < 0 ? -v : 0.0; };  // inflow from the plus side
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int idx = i + nx * (j + ny * k);
                Row& r = rows[idx];
                if (k > 0)      r.push_back({idx - nx * ny, -(1.0 + up(vz))});
                if (j > 0)      r.push_back({idx - nx, -(1.0 + up(vy))});
                if (i > 0)      r.push_back({idx - 1, -(1.0 + up(vx))});
                r.push_back({idx, 6.0 + std::fabs(vx) + std::fabs(vy) + std::fabs(vz) + shift});
                if (i + 1 < nx) r.push_back({idx + 1, -(1.0 + dn(vx))});
                if (j + 1 < ny) r.push_back({idx + nx, -(1.0 + dn(vy))});
                if (k + 1 < nz) r.push_back({idx + nx * ny, -(1.0 + dn(vz))});
            }
    return rows;
}

template <class T>
static Problem<T> make_stencil7(int nx, int ny, int nz, double vx, double vy, double vz, double shift,
                                unsigned seed = 1) {
    return finish<T>(rows_stencil7(nx, ny, nz, vx, vy, vz, shift), make_xtrue(nx * ny * nz, seed));
}
template <class T>
static Problem<T> make_poisson3d(int nx, int ny, int nz) { return make_stencil7<T>(nx, ny, nz, 0, 0, 0, 0); }

// Random irregular sparse matrix (variable row lengths, unsorted columns), strictly
// diagonally dominant (margin 1). symmetric => SPD.
static std::vector<Row> rows_random(int n, int per_row, bool symmetric, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_int_distribution<int> col(0, std::max(n - 1, 0)), cnt(0, per_row);
    std::vector<std::map<int, double>> m(n);
    for (int i = 0; i < n; ++i) {
        const int c = cnt(rng);
        for (int t = 0; t < c && n > 1; ++t) {
            const int j = col(rng);
            if (j == i) continue;
            const double v = u(rng);
            m[i][j] = v;
            if (symmetric) m[j][i] = v;
        }
    }
    std::vector<Row> rows(n);
    for (int i = 0; i < n; ++i) {
        double s = 0;
        for (auto [j, v] : m[i]) { rows[i].push_back({j, v}); s += std::fabs(v); }
        rows[i].push_back({i, s + 1.0});
        std::shuffle(rows[i].begin(), rows[i].end(), rng);  // columns deliberately unsorted
    }
    return rows;
}

template <class T>
static Problem<T> make_random(int n, bool symmetric, unsigned seed) {
    return finish<T>(rows_random(n, 6, symmetric, seed), make_xtrue(n, seed + 1));
}

// 1-D Poisson tridiag(-1, 2, -1) in CSR.
template <class T>
static Problem<T> make_poisson1d(int n) {
    std::vector<Row> rows(n);
    for (int i = 0; i < n; ++i) {
        if (i > 0) rows[i].push_back({i - 1, -1.0});
        rows[i].push_back({i, 2.0});
        if (i + 1 < n) rows[i].push_back({i + 1, -1.0});
    }
    return finish<T>(rows, make_xtrue(n, 3));
}

// Diagonal SPD matrix with eigenvalues {1, 2, 3}: CG terminates in <= 3 iterations (exact arithmetic).
template <class T>
static Problem<T> make_clustered(int n) {
    std::vector<Row> rows(n);
    for (int i = 0; i < n; ++i) rows[i].push_back({i, 1.0 + (i % 3)});
    return finish<T>(rows, make_xtrue(n, 4));
}

template <class T>
static Problem<T> small(const std::vector<Row>& rows, std::vector<double> xt) { return finish<T>(rows, xt); }

// ---------------------------------------------------------------------------
// Independent verification
// ---------------------------------------------------------------------------
template <class T>
static double rel_residual(const Problem<T>& p, const std::vector<T>& x) {
    double rr = 0, bb = 0;
    for (int i = 0; i < p.n; ++i) {
        double s = 0;
        for (int k = p.rp[i]; k < p.rp[i + 1]; ++k) s += double(p.val[k]) * double(x[p.ci[k]]);
        const double r = double(p.b[i]) - s;
        rr += r * r;
        bb += double(p.b[i]) * double(p.b[i]);
    }
    return std::sqrt(rr / bb);
}

template <class T>
static double rel_error(const Problem<T>& p, const std::vector<T>& x) {
    double ee = 0, tt = 0;
    for (int i = 0; i < p.n; ++i) {
        const double d = double(x[i]) - double(p.xtrue[i]);
        ee += d * d;
        tt += double(p.xtrue[i]) * double(p.xtrue[i]);
    }
    return std::sqrt(ee / tt);
}

template <class T>
static bool all_finite_t(const std::vector<T>& v) {
    return std::all_of(v.begin(), v.end(), [](T d) { return std::isfinite(double(d)); });
}

template <class T>
static double rel_diff(const std::vector<T>& a, const std::vector<T>& b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::pow(double(a[i]) - double(b[i]), 2);
        s += std::pow(double(a[i]), 2);
    }
    return std::sqrt(d / s);
}

template <class T>
struct Result {
    Status status;
    SolveInfo info;
    std::vector<T> x;
};

template <class T>
static Result<T> solve(Backend& be, const Problem<T>& p, SolveOptions o, const std::vector<T>* x0 = nullptr) {
    Result<T> r;
    r.x = x0 ? *x0 : std::vector<T>(p.n, T(-123));  // poison: must not leak into the answer
    r.status = be.solve(p.A(), p.b.data(), r.x.data(), o, &r.info);
    return r;
}

static SolveOptions opts(Method m) {
    SolveOptions o;
    o.method = m;
    return o;
}

static bool symmetric_methods_only(Method m) { return m == Method::ConjugateGradient; }

// ---------------------------------------------------------------------------
// Tests that run per (backend, precision, method)
// ---------------------------------------------------------------------------

// Random irregular sparse systems of many sizes. Symmetric (SPD) for every method; the
// nonsymmetric variant for every method except CG. Odd sizes exercise partial GPU blocks.
template <class T>
static void test_random_sparse(Backend& be, Method m) {
    const double fwd_tol = is_f32<T> ? 1e-2 : 1e-7;
    for (bool sym : {true, false}) {
        if (!sym && symmetric_methods_only(m)) continue;
        for (int n : {1, 2, 7, 33, 128, 257, 600, 2500}) {
            auto p = make_random<T>(n, sym, 1000u + n);
            auto r = solve(be, p, opts(m));
            const double rr = rel_residual(p, r.x), fe = rel_error(p, r.x);
            if (sym && (n == 7 || n == 2500))
                std::printf("    %-13s random%-3s n=%-5d iters=%-4d residual=%.1e  error=%.1e\n", to_string(m),
                            sym ? "" : "-ns", n, r.info.iterations, rr, fe);
            CHECK(r.status == Status::Ok);
            CHECK_MSG(rr <= kResidualSlack * auto_tol<T>(), "n=%d sym=%d residual %.3e", n, int(sym), rr);
            CHECK_MSG(fe <= fwd_tol, "n=%d sym=%d forward error %.3e", n, int(sym), fe);
            CHECK(r.info.relative_residual <= kResidualSlack * auto_tol<T>());
            CHECK(std::fabs(r.info.relative_residual - rr) <= 0.5 * auto_tol<T>() * kResidualSlack + 1e-30);
            CHECK(r.info.iterations >= 0);
            CHECK(be.last_error().empty());
        }
    }
}

// 3-D Poisson on 7-point stencils (including non-cubic grids): the PDE use case, SPD.
template <class T>
static void test_poisson3d(Backend& be, Method m) {
    std::vector<std::array<int, 3>> grids = {{3, 3, 3}, {5, 4, 6}, {8, 8, 8}};
    if (m == Method::ConjugateGradient || m == Method::BiCGSTAB) grids.push_back({20, 20, 20});
    for (auto g : grids) {
        auto p = make_poisson3d<T>(g[0], g[1], g[2]);
        auto r = solve(be, p, opts(m));
        const double rr = rel_residual(p, r.x);
        std::printf("    %-13s poisson3d %dx%dx%d iters=%-5d residual=%.1e\n", to_string(m), g[0], g[1], g[2],
                    r.info.iterations, rr);
        CHECK(r.status == Status::Ok);
        CHECK_MSG(rr <= kResidualSlack * auto_tol<T>(), "residual %.3e", rr);
        if (m == Method::ConjugateGradient && g[0] == 20) CHECK_MSG(r.info.iterations <= 150, "iters %d", r.info.iterations);
    }
}

// Advection-diffusion ("transport") with upwinding: nonsymmetric. Not for CG.
template <class T>
static void test_transport3d(Backend& be, Method m) {
    const double fwd_tol = is_f32<T> ? 5e-2 : 1e-6;
    struct Case { int nx, ny, nz; double vx, vy, vz, shift; };
    for (Case c : {Case{6, 6, 6, 1.0, 0.0, 0.0, 0.5}, Case{8, 7, 5, 4.0, -2.0, 1.0, 0.5}, Case{10, 10, 10, 10.0, 10.0, -10.0, 0.5}}) {
        auto p = make_stencil7<T>(c.nx, c.ny, c.nz, c.vx, c.vy, c.vz, c.shift);
        auto r = solve(be, p, opts(m));
        const double rr = rel_residual(p, r.x), fe = rel_error(p, r.x);
        std::printf("    %-13s transport %dx%dx%d v=(%g,%g,%g) iters=%-4d residual=%.1e\n", to_string(m), c.nx, c.ny,
                    c.nz, c.vx, c.vy, c.vz, r.info.iterations, rr);
        CHECK(r.status == Status::Ok);
        CHECK_MSG(rr <= kResidualSlack * auto_tol<T>(), "residual %.3e", rr);
        CHECK_MSG(fe <= fwd_tol, "forward error %.3e", fe);
    }
}

// CG on a nonsymmetric matrix is outside its contract. It may fail or even converge, but
// must never report Ok while the true residual is wrong.
template <class T>
static void test_cg_on_nonsymmetric_never_lies(Backend& be) {
    auto p = make_stencil7<T>(8, 8, 8, 6.0, -4.0, 2.0, 0.5);
    auto r = solve(be, p, opts(Method::ConjugateGradient));
    const double rr = rel_residual(p, r.x);
    std::printf("    cg on nonsymmetric transport -> %s, iters=%d, true residual=%.1e\n", to_string(r.status),
                r.info.iterations, rr);
    CHECK(r.status == Status::Ok || r.status == Status::NotConverged || r.status == Status::Breakdown);
    if (r.status == Status::Ok) CHECK_MSG(rr <= kResidualSlack * auto_tol<T>(), "reported Ok, true residual %.3e", rr);
}

// CG finishes in about (number of distinct eigenvalues) iterations.
template <class T>
static void test_cg_finite_termination(Backend& be) {
    auto p = make_clustered<T>(600);
    auto r = solve(be, p, opts(Method::ConjugateGradient));
    CHECK(r.status == Status::Ok);
    CHECK_MSG(r.info.iterations <= 10, "took %d iterations for a 3-eigenvalue matrix", r.info.iterations);
    CHECK(rel_residual(p, r.x) <= kResidualSlack * auto_tol<T>());
}

// On the SPD Poisson problem: CG << Gauss-Seidel < Jacobi, and multicolor GS needs about
// half the iterations of Jacobi (red-black GS has spectral radius rho_J^2).
template <class T>
static void test_method_ranking(Backend& be) {
    if (!(be.supports(Method::Jacobi) && be.supports(Method::GaussSeidel) && be.supports(Method::ConjugateGradient)))
        return;
    auto p = make_poisson3d<T>(8, 8, 8);
    // Fixed tolerance: the ratios are asymptotic rates, too blurred at the loose float default.
    auto o = [](Method m) { SolveOptions s = opts(m); s.tolerance = is_f32<T> ? 1e-5 : 1e-10; return s; };
    auto j = solve(be, p, o(Method::Jacobi));
    auto g = solve(be, p, o(Method::GaussSeidel));
    auto c = solve(be, p, o(Method::ConjugateGradient));
    std::printf("    iterations on poisson3d 8^3: jacobi=%d gauss-seidel=%d cg=%d\n", j.info.iterations,
                g.info.iterations, c.info.iterations);
    CHECK(j.status == Status::Ok && g.status == Status::Ok && c.status == Status::Ok);
    CHECK_MSG(double(g.info.iterations) < 0.7 * j.info.iterations, "GS=%d Jacobi=%d", g.info.iterations, j.info.iterations);
    CHECK_MSG(c.info.iterations * 2 < g.info.iterations, "CG=%d GS=%d", c.info.iterations, g.info.iterations);
}

// All methods agree on the same answer.
template <class T>
static void test_methods_agree(Backend& be) {
    auto p = make_random<T>(60, true, 5);
    std::vector<std::vector<T>> sols;
    for (Method m : {Method::Jacobi, Method::GaussSeidel, Method::ConjugateGradient, Method::BiCGSTAB}) {
        if (!be.supports(m)) continue;
        auto r = solve(be, p, opts(m));
        CHECK(r.status == Status::Ok);
        sols.push_back(r.x);
    }
    const double tol = is_f32<T> ? 1e-2 : 1e-7;
    for (size_t k = 1; k < sols.size(); ++k) CHECK_MSG(rel_diff(sols[0], sols[k]) <= tol, "methods disagree by %.3e", rel_diff(sols[0], sols[k]));
}

// A non-CPU backend must follow the same iterates as the CPU reference (same algorithm, same
// ordering); only floating-point summation order may differ.
template <class T>
static void test_matches_cpu_reference(Backend& be, Method m) {
    if (be.type() == BackendType::CPU) return;
    auto cpu = create_backend(BackendType::CPU);
    auto p = (m == Method::ConjugateGradient) ? make_poisson3d<T>(7, 6, 5) : make_stencil7<T>(7, 6, 5, 2.0, -1.0, 3.0, 0.5);
    SolveOptions o = opts(m);
    o.max_iterations = 7;
    o.tolerance = 1e-30;  // unreachable: both stop after exactly 7 iterations
    auto a = solve(be, p, o);
    auto b = solve(*cpu, p, o);
    CHECK(a.status == Status::NotConverged && b.status == Status::NotConverged);
    CHECK(a.info.iterations == 7 && b.info.iterations == 7);
    const double d = rel_diff(b.x, a.x);
    CHECK_MSG(d <= (is_f32<T> ? 1e-3 : 1e-9), "differs from CPU reference by %.3e", d);
}

// Regression: float32 Gauss-Seidel on a large grid with b = 1 (the demo problem,
// 64^3, reaction 0.01). With float accumulation the update x_i = (b_i - sum)/a_ii
// cancels terms ~6|x| ~ 500 against b_i = 1 and the iteration stalled at a true
// relative residual of ~1.26e-5, above 1e-5 (the float default at the time), on CPU
// and CUDA alike. The tolerance is set to 1e-5 explicitly and checked strictly (no slack): the old floor is only 26% above it.
// Metal has no double precision, so it keeps float accumulation and is skipped.
template <class T>
static void test_float_gs_large_grid(Backend& be) {
    if (!is_f32<T> || !be.supports(Method::GaussSeidel) || be.type() == BackendType::Metal) return;
    auto p = finish<T>(rows_stencil7(64, 64, 64, 0, 0, 0, 0.01), std::vector<double>(64 * 64 * 64, 0.0));
    std::fill(p.b.begin(), p.b.end(), T(1));
    SolveOptions o = opts(Method::GaussSeidel);
    o.tolerance = 1e-5;
    auto r = solve(be, p, o);
    const double rr = rel_residual(p, r.x);
    std::printf("    gauss-seidel  float 64^3 b=1 -> %s, iters=%d, true residual=%.2e\n", to_string(r.status),
                r.info.iterations, rr);
    CHECK_MSG(r.status == Status::Ok, "status %s, solver residual %.3e", to_string(r.status),
              r.info.relative_residual);
    CHECK_MSG(rr <= 1.0e-5 * (1 + 1e-6), "true residual %.3e above the 1e-5 tolerance", rr);
}

// Independent normwise backward error ||b - Ax|| / (||A|| ||x|| + ||b||), all in double,
// with ||A|| estimated as sqrt(||A||_1 ||A||_inf) like the library documents.
template <class T>
static double backward_error(const Problem<T>& p, const std::vector<T>& x) {
    std::vector<double> col(static_cast<size_t>(p.n), 0.0);
    double row_max = 0, rr = 0, xx = 0, bb = 0;
    for (int i = 0; i < p.n; ++i) {
        double s = 0, rs = 0;
        for (int k = p.rp[i]; k < p.rp[i + 1]; ++k) {
            s += double(p.val[k]) * double(x[p.ci[k]]);
            rs += std::fabs(double(p.val[k]));
            col[static_cast<size_t>(p.ci[k])] += std::fabs(double(p.val[k]));
        }
        row_max = std::max(row_max, rs);
        const double r = double(p.b[i]) - s;
        rr += r * r;
        xx += double(x[i]) * double(x[i]);
        bb += double(p.b[i]) * double(p.b[i]);
    }
    const double anorm = std::sqrt(row_max * *std::max_element(col.begin(), col.end()));
    return std::sqrt(rr) / (anorm * std::sqrt(xx) + std::sqrt(bb));
}

// The demo problem: 7-point diffusion with reaction 0.01 on an N^3 grid, b = 1. Its
// solution grows to ~80-100, so ||A|| ||x|| >> ||b|| and the float accuracy floor of the
// relative residual rises with N.
template <class T>
static Problem<T> make_demo_problem(int N) {
    auto p = finish<T>(rows_stencil7(N, N, N, 0, 0, 0, 0.01), std::vector<double>(static_cast<size_t>(N) * N * N, 0.0));
    std::fill(p.b.begin(), p.b.end(), T(1));
    return p;
}

// BackwardError: converges (for every method, with the default tolerance), the reported and
// independently recomputed backward errors are within tolerance, and it never needs more
// iterations than RelativeResidual at the same tolerance (it is the looser test). SolveInfo
// carries the backward error for the default criterion too.
template <class T>
static void test_backward_error_criterion(Backend& be, Method m) {
    auto p = (m == Method::ConjugateGradient) ? make_poisson3d<T>(8, 8, 8) : make_stencil7<T>(8, 8, 8, 1.0, -2.0, 0.5, 0.1);
    SolveOptions rel = opts(m), bwd = opts(m);
    bwd.criterion = StopCriterion::BackwardError;
    auto a = solve(be, p, rel);
    auto b = solve(be, p, bwd);
    CHECK(a.status == Status::Ok && b.status == Status::Ok);
    const double eta_a = backward_error(p, a.x), eta_b = backward_error(p, b.x);
    CHECK_MSG(eta_b <= kResidualSlack * auto_tol<T>(), "backward error %.3e", eta_b);
    CHECK_MSG(b.info.backward_error <= auto_tol<T>() * (1 + 1e-9), "reported backward error %.3e", b.info.backward_error);
    CHECK_MSG(std::fabs(b.info.backward_error - eta_b) <= 0.1 * eta_b + 1e-30, "reported %.3e, recomputed %.3e",
              b.info.backward_error, eta_b);
    CHECK_MSG(std::fabs(a.info.backward_error - eta_a) <= 0.1 * eta_a + 1e-30, "reported %.3e, recomputed %.3e",
              a.info.backward_error, eta_a);
    CHECK_MSG(b.info.iterations <= a.info.iterations, "backward=%d relative=%d", b.info.iterations, a.info.iterations);
    CHECK(!a.info.stagnated && !b.info.stagnated);
}

// An unreachable tolerance makes Jacobi / GS stagnate: they stop early with NotConverged and
// SolveInfo::stagnated instead of running all max_iterations; stagnation_window = 0 restores
// running to max_iterations. CG / BiCGSTAB may stagnate (via repeated failed confirmations)
// or run to max_iterations, but never report Ok.
template <class T>
static void test_stagnation(Backend& be, Method m) {
    auto p = make_poisson3d<T>(6, 6, 6);
    SolveOptions o = opts(m);
    o.tolerance = is_f32<T> ? 1e-10 : 1e-19;  // well below the precision's accuracy floor
    auto r = solve(be, p, o);
    CHECK(r.status == Status::NotConverged);
    if (m == Method::Jacobi || m == Method::GaussSeidel) {
        std::printf("    %-13s unreachable tol -> stagnated=%d after %d iterations (window %d)\n", to_string(m),
                    int(r.info.stagnated), r.info.iterations, o.stagnation_window);
        CHECK(r.info.stagnated);
        CHECK_MSG(r.info.iterations < 5 * o.stagnation_window, "iterations %d", r.info.iterations);
        CHECK(be.last_error().find("stagnated") != std::string::npos);
        CHECK(all_finite_t(r.x));
        CHECK(rel_residual(p, r.x) <= kResidualSlack * auto_tol<T>());  // it did get as far as it can

        SolveOptions off = o;
        off.stagnation_window = 0;
        off.max_iterations = 3000;
        auto q = solve(be, p, off);
        CHECK(q.status == Status::NotConverged && !q.info.stagnated && q.info.iterations == 3000);
    } else {
        std::printf("    %-13s unreachable tol -> stagnated=%d after %d iterations\n", to_string(m),
                    int(r.info.stagnated), r.info.iterations);
    }
}

// Steady linear convergence must not be mistaken for stagnation, even with a short window.
template <class T>
static void test_no_false_stagnation(Backend& be, Method m) {
    if (m != Method::Jacobi && m != Method::GaussSeidel) return;
    auto p = make_poisson3d<T>(8, 8, 8);  // ~100-300 iterations, slow but steady
    SolveOptions o = opts(m);
    o.stagnation_window = 20;
    auto r = solve(be, p, o);
    CHECK_MSG(r.status == Status::Ok && !r.info.stagnated, "status %s stagnated=%d after %d", to_string(r.status),
              int(r.info.stagnated), r.info.iterations);
}

// Float32 beyond the relative-residual accuracy floor (48^3 demo problem, floor ~6e-6):
// RelativeResidual at 1e-6 cannot be met and stagnates quickly; BackwardError at 1e-6 is met.
template <class T>
static void test_float_backward_error_large_grid(Backend& be) {
    if (!is_f32<T> || !be.supports(Method::GaussSeidel) || be.type() == BackendType::Metal) return;
    auto p = make_demo_problem<T>(48);
    SolveOptions rel = opts(Method::GaussSeidel);
    rel.tolerance = 1e-6;
    auto a = solve(be, p, rel);
    std::printf("    gauss-seidel  float 48^3 relative tol=1e-6 -> %s, stagnated=%d, iters=%d, residual=%.2e\n",
                to_string(a.status), int(a.info.stagnated), a.info.iterations, rel_residual(p, a.x));
    CHECK(a.status == Status::NotConverged && a.info.stagnated);
    CHECK(a.info.iterations < 20000);

    SolveOptions bwd = rel;
    bwd.criterion = StopCriterion::BackwardError;
    auto b = solve(be, p, bwd);
    const double eta = backward_error(p, b.x);
    std::printf("    gauss-seidel  float 48^3 backward tol=1e-6 -> %s, iters=%d, backward error=%.2e, residual=%.2e\n",
                to_string(b.status), b.info.iterations, eta, rel_residual(p, b.x));
    CHECK(b.status == Status::Ok);
    CHECK_MSG(eta <= 1e-6 * 1.01, "backward error %.3e", eta);
}

// n = 1 is just a division.
template <class T>
static void test_n1(Backend& be, Method m) {
    std::vector<int> rp = {0, 1}, ci = {0};
    std::vector<T> v = {4}, b = {2}, x(1, T(99));
    CsrMatrix<T> A{1, rp.data(), ci.data(), v.data()};
    CHECK(be.solve(A, b.data(), x.data(), opts(m)) == Status::Ok);
    CHECK(std::fabs(double(x[0]) - 0.5) < 1e-4);
}

// b = 0  =>  x = 0, no iterations, regardless of the garbage already in x.
template <class T>
static void test_zero_rhs(Backend& be, Method m) {
    auto p = make_poisson3d<T>(3, 3, 3);
    std::fill(p.b.begin(), p.b.end(), T(0));
    for (bool guess : {false, true}) {
        SolveOptions o = opts(m);
        o.use_initial_guess = guess;
        std::vector<T> x(p.n, T(7));
        SolveInfo info;
        CHECK(be.solve(p.A(), p.b.data(), x.data(), o, &info) == Status::Ok);
        CHECK(info.iterations == 0);
        CHECK(std::all_of(x.begin(), x.end(), [](T v) { return v == T(0); }));
    }
}

// Starting from the exact solution needs (almost) no work; starting close is cheaper than from zero.
template <class T>
static void test_initial_guess(Backend& be, Method m) {
    auto p = make_stencil7<T>(6, 6, 6, 1.0, 0.0, 0.0, 0.5);
    if (m == Method::ConjugateGradient) p = make_poisson3d<T>(6, 6, 6);
    SolveOptions o = opts(m);
    o.use_initial_guess = true;

    auto exact = solve(be, p, o, &p.xtrue);
    CHECK(exact.status == Status::Ok);
    CHECK_MSG(exact.info.iterations <= 1, "exact start took %d iterations", exact.info.iterations);

    std::vector<T> near = p.xtrue;
    for (auto& v : near) v += T(1e-3);
    auto cold = solve(be, p, opts(m));
    auto warm = solve(be, p, o, &near);
    CHECK(cold.status == Status::Ok && warm.status == Status::Ok);
    if (m == Method::Jacobi || m == Method::GaussSeidel)  // linear convergence => closer start is cheaper
        CHECK_MSG(warm.info.iterations < cold.info.iterations, "warm=%d cold=%d", warm.info.iterations, cold.info.iterations);
    else
        CHECK(warm.info.iterations <= cold.info.iterations + 2);

    // Without use_initial_guess the contents of x must be ignored.
    std::vector<T> garbage(p.n, T(1e6));
    auto ignored = solve(be, p, opts(m), &garbage);
    CHECK(ignored.status == Status::Ok);
    CHECK(rel_residual(p, ignored.x) <= kResidualSlack * auto_tol<T>());
}

// An explicit tolerance is honoured, and a looser one is cheaper.
template <class T>
static void test_explicit_tolerance(Backend& be, Method m) {
    auto p = make_random<T>(300, true, 9);
    SolveOptions loose = opts(m), tight = opts(m);
    loose.tolerance = 1e-3;
    tight.tolerance = 1e-5;
    auto a = solve(be, p, loose);
    auto b = solve(be, p, tight);
    CHECK(a.status == Status::Ok && b.status == Status::Ok);
    CHECK_MSG(rel_residual(p, a.x) <= kResidualSlack * 1e-3, "loose residual %.3e", rel_residual(p, a.x));
    CHECK_MSG(rel_residual(p, b.x) <= kResidualSlack * 1e-5, "tight residual %.3e", rel_residual(p, b.x));
    CHECK_MSG(a.info.iterations <= b.info.iterations, "loose=%d tight=%d", a.info.iterations, b.info.iterations);
    CHECK(a.info.iterations < b.info.iterations || m == Method::ConjugateGradient || m == Method::BiCGSTAB);
}

// max_iterations is a hard cap; the last iterate is still returned.
template <class T>
static void test_max_iterations(Backend& be, Method m) {
    auto p = make_poisson3d<T>(10, 10, 10);
    SolveOptions o = opts(m);
    o.max_iterations = 3;
    auto r = solve(be, p, o);
    CHECK(r.status == Status::NotConverged);
    CHECK(r.info.iterations == 3);
    CHECK(r.info.relative_residual > auto_tol<T>());
    CHECK(all_finite_t(r.x));
    CHECK(std::any_of(r.x.begin(), r.x.end(), [](T v) { return v != T(-123); }));  // iterate was written back
    CHECK(!be.last_error().empty());
}

// "Never lies": with a tolerance at the edge of what the precision can reach, recursively
// updated residuals keep shrinking while the true residual stalls. The solver must either
// converge for real or report NotConverged.
template <class T>
static void test_never_claims_false_convergence(Backend& be, Method m) {
    const double tol = is_f32<T> ? 1e-8 : 1e-15;
    auto p = make_poisson3d<T>(6, 6, 6);
    SolveOptions o = opts(m);
    o.tolerance = tol;
    auto r = solve(be, p, o);
    const double rr = rel_residual(p, r.x);
    std::printf("    %-13s tol=%.0e -> %s, iters=%d, true residual=%.1e\n", to_string(m), tol, to_string(r.status),
                r.info.iterations, rr);
    CHECK(r.status == Status::Ok || r.status == Status::NotConverged);
    CHECK(all_finite_t(r.x));
    if (r.status == Status::Ok) {
        CHECK_MSG(rr <= kResidualSlack * tol, "reported Ok but true residual is %.3e (tol %.0e)", rr, tol);
        CHECK(r.info.relative_residual <= kResidualSlack * tol);
    }
}

// Jacobi and Gauss-Seidel are invariant under scaling the rows of the system: for A' = S A,
// b' = S b the iterates are identical, because every update divides by the diagonal. A
// "Jacobi" that really uses one scalar step size, or mixes up which diagonal entry scales
// which row, converges on friendly matrices anyway but fails this property.
template <class T>
static void test_row_scaling_invariance(Backend& be, Method m) {
    auto p = make_stencil7<T>(4, 4, 4, 2.0, -1.0, 1.0, 0.5);
    Problem<T> q = p;
    for (int i = 0; i < p.n; ++i) {
        const double s = std::pow(10.0, (i % 7) - 3);  // row scales 1e-3 ... 1e3
        for (int k = p.rp[i]; k < p.rp[i + 1]; ++k) q.val[k] = T(double(p.val[k]) * s);
        q.b[i] = T(double(p.b[i]) * s);
    }
    SolveOptions o = opts(m);
    o.max_iterations = 5;
    o.tolerance = 1e-30;
    auto a = solve(be, p, o);
    auto b = solve(be, q, o);
    CHECK(a.status == Status::NotConverged && b.status == Status::NotConverged);
    CHECK(a.info.iterations == 5 && b.info.iterations == 5);
    const double rel = rel_diff(a.x, b.x);
    CHECK_MSG(rel <= (is_f32<T> ? 1e-3 : 1e-9), "iterates differ by %.3e after row scaling", rel);
}

// Duplicate entries in a row are summed (as in COO assembly), for the diagonal too.
template <class T>
static void test_duplicate_entries(Backend& be, Method m) {
    // [[2+2, -1], [-1, 4]] with the first diagonal entry stored twice and columns unsorted.
    std::vector<Row> dup = {{{1, -1.0}, {0, 2.0}, {0, 2.0}}, {{0, -1.0}, {1, 4.0}}};
    std::vector<Row> merged = {{{0, 4.0}, {1, -1.0}}, {{0, -1.0}, {1, 4.0}}};
    auto pd = small<T>(dup, {1.0, 2.0});
    auto pm = small<T>(merged, {1.0, 2.0});
    auto a = solve(be, pd, opts(m));
    auto b = solve(be, pm, opts(m));
    CHECK(a.status == Status::Ok && b.status == Status::Ok);
    CHECK(rel_diff(b.x, a.x) < (is_f32<T> ? 1e-4 : 1e-9));
    CHECK(rel_error(pd, a.x) < (is_f32<T> ? 1e-3 : 1e-8));
}

// Zero diagonal (explicit or structurally missing): Jacobi and Gauss-Seidel are undefined.
template <class T>
static void test_zero_diagonal(Backend& be, Method m) {
    std::vector<Row> missing = {{{1, 1.0}}, {{0, 1.0}}};                       // no diagonal entries at all
    std::vector<Row> zero = {{{0, 0.0}, {1, 1.0}}, {{0, 1.0}, {1, 0.0}}};      // explicit zeros on the diagonal
    for (auto* rows : {&missing, &zero}) {
        auto p = small<T>(*rows, {1.0, 2.0});
        auto r = solve(be, p, opts(m));
        CHECK(r.status == Status::Breakdown);
        CHECK(!be.last_error().empty());
    }
}

// A matrix where the stationary iteration provably diverges (spectral radius 2 for Jacobi, 4 for GS).
template <class T>
static void test_divergence(Backend& be, Method m) {
    auto p = small<T>({{{0, 1.0}, {1, 2.0}}, {{0, 2.0}, {1, 1.0}}}, {1.0, 1.0});
    SolveOptions o = opts(m);
    o.max_iterations = 100;
    auto r = solve(be, p, o);
    CHECK(r.status == Status::NotConverged);
    CHECK(!be.last_error().empty());
}

// ---------------------------------------------------------------------------
// Tests per (backend, precision) without a method loop
// ---------------------------------------------------------------------------

// Skew-symmetric [[0,1],[-1,0]]: zero diagonal (Jacobi/GS), p^T A p = 0 (CG), (r~, A p) = 0 (BiCGSTAB).
template <class T>
static void test_skew_breakdown(Backend& be) {
    auto p = small<T>({{{1, 1.0}}, {{0, -1.0}}}, {1.0, 0.0});
    p.b = {T(1), T(0)};
    for (Method m : {Method::Jacobi, Method::GaussSeidel, Method::ConjugateGradient, Method::BiCGSTAB}) {
        if (!be.supports(m)) continue;
        auto r = solve(be, p, opts(m));
        CHECK_MSG(r.status == Status::Breakdown, "%s -> %s", to_string(m), to_string(r.status));
    }
}

// Symmetric indefinite [[1,2],[2,1]]: CG must report breakdown; BiCGSTAB solves it.
template <class T>
static void test_indefinite(Backend& be) {
    auto p = small<T>({{{0, 1.0}, {1, 2.0}}, {{0, 2.0}, {1, 1.0}}}, {-1.0, 1.0});  // b = [1, -1]
    if (be.supports(Method::ConjugateGradient)) {
        CHECK(solve(be, p, opts(Method::ConjugateGradient)).status == Status::Breakdown);
        CHECK(!be.last_error().empty());
    }
    if (be.supports(Method::BiCGSTAB)) {
        auto r = solve(be, p, opts(Method::BiCGSTAB));
        CHECK(r.status == Status::Ok);
        CHECK(rel_error(p, r.x) < (is_f32<T> ? 1e-3 : 1e-8));
    }
}

// BiCGSTAB solves a permutation-like system with zero diagonal, which Jacobi/GS cannot.
template <class T>
static void test_bicgstab_zero_diagonal(Backend& be) {
    if (!be.supports(Method::BiCGSTAB)) return;
    auto p = small<T>({{{1, 1.0}}, {{0, 1.0}}}, {3.0, -2.0});
    auto r = solve(be, p, opts(Method::BiCGSTAB));
    CHECK(r.status == Status::Ok);
    CHECK(rel_error(p, r.x) < (is_f32<T> ? 1e-3 : 1e-8));
}

template <class T>
static void test_invalid_args(Backend& be) {
    std::vector<int> rp = {0, 1, 2}, ci = {0, 1};
    std::vector<T> v = {2, 2}, b = {1, 1}, x(2);
    CsrMatrix<T> good{2, rp.data(), ci.data(), v.data()};
    CHECK(be.solve(good, b.data(), x.data()) == Status::Ok);

    auto expect_invalid = [&](CsrMatrix<T> A, const T* bb, T* xx, SolveOptions o = SolveOptions()) {
        return be.solve(A, bb, xx, o) == Status::InvalidArgument;
    };
    CsrMatrix<T> A = good;
    A.n = 0;           CHECK(expect_invalid(A, b.data(), x.data()));
    A = good; A.n = -3; CHECK(expect_invalid(A, b.data(), x.data()));
    A = good; A.row_ptr = nullptr; CHECK(expect_invalid(A, b.data(), x.data()));
    A = good; A.col_idx = nullptr; CHECK(expect_invalid(A, b.data(), x.data()));
    A = good; A.values = nullptr;  CHECK(expect_invalid(A, b.data(), x.data()));
    CHECK(expect_invalid(good, nullptr, x.data()));
    CHECK(expect_invalid(good, b.data(), nullptr));
    CHECK(expect_invalid(good, b.data(), b.data()));  // x aliases b

    std::vector<int> bad_rp0 = {1, 2, 2};  A = good; A.row_ptr = bad_rp0.data(); CHECK(expect_invalid(A, b.data(), x.data()));
    std::vector<int> bad_rp1 = {0, 2, 1};  A = good; A.row_ptr = bad_rp1.data(); CHECK(expect_invalid(A, b.data(), x.data()));
    std::vector<int> bad_ci1 = {0, 2};     A = good; A.col_idx = bad_ci1.data(); CHECK(expect_invalid(A, b.data(), x.data()));  // col == n
    std::vector<int> bad_ci2 = {-1, 1};    A = good; A.col_idx = bad_ci2.data(); CHECK(expect_invalid(A, b.data(), x.data()));

    SolveOptions o;
    o.tolerance = -1.0;                CHECK(expect_invalid(good, b.data(), x.data(), o));
    o.tolerance = std::nan("");        CHECK(expect_invalid(good, b.data(), x.data(), o));
    o.tolerance = std::numeric_limits<double>::infinity(); CHECK(expect_invalid(good, b.data(), x.data(), o));
    o = SolveOptions(); o.max_iterations = -1; CHECK(expect_invalid(good, b.data(), x.data(), o));
    o = SolveOptions(); o.stagnation_window = -1; CHECK(expect_invalid(good, b.data(), x.data(), o));
    o = SolveOptions(); o.criterion = static_cast<StopCriterion>(7); CHECK(expect_invalid(good, b.data(), x.data(), o));
    CHECK(!be.last_error().empty());

    // A valid matrix with no stored entries at all (all-zero A) and nnz == 0 must not crash.
    std::vector<int> rp0 = {0, 0, 0};
    CsrMatrix<T> empty{2, rp0.data(), nullptr, nullptr};
    const Status s = be.solve(empty, b.data(), x.data(), opts(Method::Jacobi));
    CHECK(s == Status::Breakdown);  // no diagonal
}

// Non-finite right-hand side is rejected rather than iterated on.
template <class T>
static void test_nonfinite_rhs(Backend& be) {
    std::vector<int> rp = {0, 1, 2}, ci = {0, 1};
    std::vector<T> v = {2, 2}, b = {T(1), std::numeric_limits<T>::quiet_NaN()}, x(2);
    CsrMatrix<T> A{2, rp.data(), ci.data(), v.data()};
    CHECK(be.solve(A, b.data(), x.data()) == Status::InvalidArgument);
}

// The same Backend object can be reused for many solves of different sizes and methods.
template <class T>
static void test_backend_reuse(Backend& be) {
    for (int rep = 0; rep < 3; ++rep)
        for (int n : {10, 3, 40}) {
            auto p = make_random<T>(n, true, 500u + rep * 11 + n);
            for (Method m : {Method::ConjugateGradient, Method::BiCGSTAB, Method::GaussSeidel, Method::Jacobi}) {
                if (!be.supports(m)) continue;
                auto r = solve(be, p, opts(m));
                CHECK(r.status == Status::Ok);
                CHECK(rel_residual(p, r.x) <= kResidualSlack * auto_tol<T>());
            }
        }
}

template <class T>
static void run_precision_suite(Backend& be) {
    const std::string base = be.name() + " / " + prec_name<T>();
    std::printf("  [%s]\n", prec_name<T>());

    for (Method m : {Method::Jacobi, Method::GaussSeidel, Method::ConjugateGradient, Method::BiCGSTAB}) {
        g_ctx = base + " / " + to_string(m);
        if (!be.supports(m)) {
            auto p = make_poisson3d<T>(3, 3, 3);
            auto r = solve(be, p, opts(m));
            std::printf("    %-13s not supported by this backend -> %s\n", to_string(m), to_string(r.status));
            CHECK(r.status == Status::Unsupported);
            CHECK(!be.last_error().empty());
            continue;
        }
        test_random_sparse<T>(be, m);
        test_poisson3d<T>(be, m);
        if (!symmetric_methods_only(m)) test_transport3d<T>(be, m);
        test_n1<T>(be, m);
        test_zero_rhs<T>(be, m);
        test_initial_guess<T>(be, m);
        test_explicit_tolerance<T>(be, m);
        test_max_iterations<T>(be, m);
        test_never_claims_false_convergence<T>(be, m);
        test_duplicate_entries<T>(be, m);
        test_matches_cpu_reference<T>(be, m);
        test_backward_error_criterion<T>(be, m);
        test_stagnation<T>(be, m);
        test_no_false_stagnation<T>(be, m);
        if (m == Method::Jacobi || m == Method::GaussSeidel) {
            test_row_scaling_invariance<T>(be, m);
            test_zero_diagonal<T>(be, m);
            test_divergence<T>(be, m);
        }
    }

    g_ctx = base;
    if (be.supports(Method::ConjugateGradient)) {
        test_cg_on_nonsymmetric_never_lies<T>(be);
        test_cg_finite_termination<T>(be);
    }
    test_skew_breakdown<T>(be);
    test_indefinite<T>(be);
    test_bicgstab_zero_diagonal<T>(be);
    test_backend_reuse<T>(be);
    test_method_ranking<T>(be);
    test_methods_agree<T>(be);
    test_invalid_args<T>(be);
    test_nonfinite_rhs<T>(be);
    test_float_gs_large_grid<T>(be);
    test_float_backward_error_large_grid<T>(be);
}

// ---------------------------------------------------------------------------
// Backend-independent tests
// ---------------------------------------------------------------------------

static bool coloring_is_valid(int n, const std::vector<int>& rp, const std::vector<int>& ci, const detail::Coloring& c) {
    if (static_cast<int>(c.rows.size()) != n) return false;
    std::vector<int> color_of(n, -1);
    for (int col = 0; col < c.num_colors(); ++col)
        for (int t = c.color_ptr[col]; t < c.color_ptr[col + 1]; ++t) {
            const int i = c.rows[t];
            if (i < 0 || i >= n || color_of[i] != -1) return false;  // out of range or listed twice
            color_of[i] = col;
        }
    if (std::any_of(color_of.begin(), color_of.end(), [](int v) { return v < 0; })) return false;  // some row missing
    for (int i = 0; i < n; ++i)
        for (int k = rp[i]; k < rp[i + 1]; ++k)
            if (ci[k] != i && color_of[ci[k]] == color_of[i]) return false;  // coupled rows share a color
    return true;
}

static void test_coloring() {
    std::printf("\n== Multicolor ordering ==\n");
    g_ctx = "coloring";

    // 7-point stencil on a grid -> red-black (2 colors), for any grid shape.
    for (auto g : std::vector<std::array<int, 3>>{{1, 1, 1}, {4, 4, 4}, {5, 3, 7}, {10, 1, 1}, {16, 16, 16}}) {
        auto p = make_poisson3d<double>(g[0], g[1], g[2]);
        auto c = detail::compute_coloring(p.n, p.rp.data(), p.ci.data());
        std::printf("  7-point %dx%dx%d -> %d colors\n", g[0], g[1], g[2], c.num_colors());
        CHECK(coloring_is_valid(p.n, p.rp, p.ci, c));
        CHECK(c.num_colors() == (p.n == 1 ? 1 : 2));
    }

    // 27-point stencil: valid, and within the greedy bound max_degree + 1.
    {
        const int nx = 5, ny = 4, nz = 6;
        std::vector<Row> rows(nx * ny * nz);
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    for (int dk = -1; dk <= 1; ++dk)
                        for (int dj = -1; dj <= 1; ++dj)
                            for (int di = -1; di <= 1; ++di) {
                                const int ii = i + di, jj = j + dj, kk = k + dk;
                                if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
                                rows[i + nx * (j + ny * k)].push_back({ii + nx * (jj + ny * kk), (di | dj | dk) ? -1.0 : 26.0});
                            }
        auto p = finish<double>(rows, make_xtrue(nx * ny * nz, 1));
        auto c = detail::compute_coloring(p.n, p.rp.data(), p.ci.data());
        std::printf("  27-point %dx%dx%d -> %d colors\n", nx, ny, nz, c.num_colors());
        CHECK(coloring_is_valid(p.n, p.rp, p.ci, c));
        CHECK(c.num_colors() >= 8 && c.num_colors() <= 27);
    }

    // Random nonsymmetric patterns: the coloring must respect coupling in BOTH directions.
    for (unsigned seed : {1u, 2u, 3u, 4u, 5u}) {
        auto p = make_random<double>(300, /*symmetric=*/false, seed);
        auto c = detail::compute_coloring(p.n, p.rp.data(), p.ci.data());
        CHECK(coloring_is_valid(p.n, p.rp, p.ci, c));
        // validity must also hold for the transposed coupling: if a_ij != 0 then color(i) != color(j) for
        // BOTH (i,j) and (j,i); coloring_is_valid checks every stored (i,j), which covers it because
        // the check is symmetric in the colors.
    }

    // A strictly lower-triangular pattern is still colored properly (one-sided couplings).
    {
        std::vector<Row> rows(6);
        for (int i = 0; i < 6; ++i) {
            if (i > 0) rows[i].push_back({i - 1, -1.0});
            rows[i].push_back({i, 2.0});
        }
        auto p = finish<double>(rows, make_xtrue(6, 1));
        auto c = detail::compute_coloring(p.n, p.rp.data(), p.ci.data());
        CHECK(coloring_is_valid(p.n, p.rp, p.ci, c));
        CHECK(c.num_colors() == 2);
    }

    // Diagonal matrix: nothing is coupled, everything is one color.
    {
        auto p = make_clustered<double>(50);
        auto c = detail::compute_coloring(p.n, p.rp.data(), p.ci.data());
        CHECK(c.num_colors() == 1);
        CHECK(coloring_is_valid(p.n, p.rp, p.ci, c));
    }
}

static void test_stencil_builder() {
    std::printf("\n== Stencil builder ==\n");
    g_ctx = "stencil";
    const int nx = 5, ny = 4, nz = 3, N = nx * ny * nz;
    const double vx = 2.0, vy = -1.5, vz = 0.5, shift = 0.25;

    // Coefficient arrays exactly as a transport code would hold them.
    std::vector<double> c(N), xm(N), xp(N), ym(N), yp(N), zm(N), zp(N);
    for (int i = 0; i < N; ++i) {
        c[i] = 6.0 + std::fabs(vx) + std::fabs(vy) + std::fabs(vz) + shift;
        xm[i] = -(1.0 + (vx > 0 ? vx : 0)); xp[i] = -(1.0 + (vx < 0 ? -vx : 0));
        ym[i] = -(1.0 + (vy > 0 ? vy : 0)); yp[i] = -(1.0 + (vy < 0 ? -vy : 0));
        zm[i] = -(1.0 + (vz > 0 ? vz : 0)); zp[i] = -(1.0 + (vz < 0 ? -vz : 0));
    }
    auto S = build_stencil7_csr<double>(nx, ny, nz, c.data(), xm.data(), xp.data(), ym.data(), yp.data(), zm.data(), zp.data());
    auto ref = finish<double>(rows_stencil7(nx, ny, nz, vx, vy, vz, shift), make_xtrue(N, 1));

    CHECK(S.n == N);
    CHECK(S.row_ptr == ref.rp);
    CHECK(S.col_idx == ref.ci);
    CHECK(S.values == ref.val);
    const int expected_nnz = N + 2 * ((nx - 1) * ny * nz + nx * (ny - 1) * nz + nx * ny * (nz - 1));
    CHECK(static_cast<int>(S.values.size()) == expected_nnz);
    // sorted columns within every row, all in range
    for (int i = 0; i < N; ++i)
        for (int k = S.row_ptr[i]; k < S.row_ptr[i + 1]; ++k) {
            CHECK(S.col_idx[k] >= 0 && S.col_idx[k] < N);
            if (k > S.row_ptr[i]) CHECK(S.col_idx[k] > S.col_idx[k - 1]);
        }

    // nullptr coefficients mean zero: a pure-diagonal matrix
    auto D = build_stencil7_csr<double>(nx, ny, nz, c.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(static_cast<int>(D.values.size()) == N);
    CHECK(D.row_ptr.back() == N);

    // 1-wide grid dimensions drop the missing directions
    auto line = build_stencil7_csr<double>(6, 1, 1, c.data(), xm.data(), xp.data(), ym.data(), yp.data(), zm.data(), zp.data());
    CHECK(static_cast<int>(line.values.size()) == 6 + 2 * 5);

    bool threw = false;
    try { build_stencil7_csr<double>(0, 2, 2, c.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // End to end: the builder output is directly solvable.
    auto solver = create_backend(BackendType::CPU);
    std::vector<double> xt = make_xtrue(N, 7), b(N, 0.0), x(N);
    auto V = S.view();
    for (int i = 0; i < N; ++i)
        for (int k = V.row_ptr[i]; k < V.row_ptr[i + 1]; ++k) b[i] += V.values[k] * xt[V.col_idx[k]];
    SolveOptions o;
    o.method = Method::BiCGSTAB;
    CHECK(solver->solve(V, b.data(), x.data(), o) == Status::Ok);
    double e = 0, t = 0;
    for (int i = 0; i < N; ++i) { e += std::pow(x[i] - xt[i], 2); t += xt[i] * xt[i]; }
    CHECK(std::sqrt(e / t) < 1e-7);
}

static void test_solver_fallback() {
    std::printf("\n== Solver fallback ==\n");
    g_ctx = "Solver";
    for (BackendType t : available_backends()) {
        Solver solver(t);
        std::printf("  requested %-5s -> primary: %s\n", to_string(t), solver.backend().name().c_str());
        CHECK(solver.backend().type() == t);

        // double precision: runs on whichever backend can do it
        auto p = make_stencil7<double>(6, 6, 6, 1.0, 1.0, 0.0, 0.5);
        std::vector<double> x(p.n);
        SolveOptions o = opts(Method::BiCGSTAB);
        CHECK(solver.solve(p.A(), p.b.data(), x.data(), o) == Status::Ok);
        CHECK(solver.last_backend_used().supports_double());
        CHECK(rel_residual(p, x) <= kResidualSlack * auto_tol<double>());
        std::printf("    bicgstab/double ran on: %s\n", solver.last_backend_used().name().c_str());
        if (!solver.backend().supports_double()) CHECK(solver.last_backend_used().type() == BackendType::CPU);

        // float: stays on the primary backend, for every method
        auto pf = make_stencil7<float>(6, 6, 6, 1.0, 1.0, 0.0, 0.5);
        for (Method m : {Method::Jacobi, Method::GaussSeidel, Method::BiCGSTAB}) {
            std::vector<float> xf(pf.n);
            CHECK(solver.solve(pf.A(), pf.b.data(), xf.data(), opts(m)) == Status::Ok);
            CHECK(&solver.last_backend_used() == &solver.backend());
            CHECK(rel_residual(pf, xf) <= kResidualSlack * auto_tol<float>());
        }
    }
}

static void test_api_utilities() {
    std::printf("\n== API utilities ==\n");
    g_ctx = "api";
    auto backends = available_backends();
    CHECK(!backends.empty());
    CHECK(backends.back() == BackendType::CPU);
    CHECK(is_available(BackendType::CPU));
    CHECK(is_available(BackendType::Auto));

    CHECK(backend_from_string("CPU") == BackendType::CPU);
    CHECK(backend_from_string("Cuda") == BackendType::CUDA);
    CHECK(backend_from_string("metal") == BackendType::Metal);
    CHECK(backend_from_string("auto") == BackendType::Auto);
    CHECK(method_from_string("Jacobi") == Method::Jacobi);
    CHECK(method_from_string("gs") == Method::GaussSeidel);
    CHECK(method_from_string("gauss-seidel") == Method::GaussSeidel);
    CHECK(method_from_string("CG") == Method::ConjugateGradient);
    CHECK(method_from_string("BiCGSTAB") == Method::BiCGSTAB);

    auto throws = [](auto f) {
        try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) {}
        return false;
    };
    CHECK(throws([] { backend_from_string("opencl"); }));
    CHECK(throws([] { method_from_string("lu"); }));

    for (BackendType t : {BackendType::Auto, BackendType::CPU, BackendType::CUDA, BackendType::Metal})
        CHECK(backend_from_string(to_string(t)) == t);
    for (Method m : {Method::Jacobi, Method::GaussSeidel, Method::ConjugateGradient, Method::BiCGSTAB})
        CHECK(method_from_string(to_string(m)) == m);

    CHECK(create_backend(BackendType::CPU)->type() == BackendType::CPU);
    CHECK(create_backend(BackendType::Auto) != nullptr);

    for (BackendType t : {BackendType::CUDA, BackendType::Metal}) {
        if (is_available(t)) continue;
        bool threw = false;
        try { create_backend(t); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }
}

int main() {
    const auto backends = available_backends();
    std::printf("Available backends:");
    for (auto t : backends) std::printf(" %s", to_string(t));
    std::printf("\n");

    for (BackendType t : backends) {
        auto be = create_backend(t);
        std::printf("\n== %s ==\n", be->name().c_str());
        run_precision_suite<float>(*be);
        if (be->supports_double()) {
            run_precision_suite<double>(*be);
        } else {
            g_ctx = be->name();
            std::printf("  [double] not supported by this backend -> checking Unsupported\n");
            std::vector<int> rp = {0, 1, 2}, ci = {0, 1};
            std::vector<double> v = {2, 2}, b = {1, 1}, x(2);
            CsrMatrix<double> A{2, rp.data(), ci.data(), v.data()};
            CHECK(be->solve(A, b.data(), x.data()) == Status::Unsupported);
            CHECK(!be->last_error().empty());
        }
    }

    test_coloring();
    test_stencil_builder();
    test_solver_fallback();
    test_api_utilities();

    std::printf("\n%s: %d checks, %d failure%s\n", g_failures ? "FAILED" : "ALL TESTS PASSED", g_checks,
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
