// Usage: linsolve_demo [N=48] [backend=auto|cpu|cuda|metal] [method=auto|cg|bicgstab|jacobi|gs]
//                      [precision=double|float] [advection=0] [criterion=relative|backward]
//                      [tolerance=0 (default for the precision)]
//
// Solves a steady 3-D diffusion / advection-diffusion problem on an N x N x N grid
// (7-point stencil, first-order upwinding, Dirichlet boundaries) with a unit source:
//     -laplace(u) + v . grad(u) + reaction*u = 1
// advection = 0 gives the symmetric positive definite Poisson-type matrix (CG applies);
// advection > 0 makes the matrix nonsymmetric (use BiCGSTAB; CG is outside its contract).
// method=auto picks CG for pure diffusion and BiCGSTAB otherwise.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "linsolve/linsolve.hpp"
#include "linsolve/stencil.hpp"

using namespace linsolve;

template <class T>
static int run(int N, BackendType requested, Method method, double adv, StopCriterion crit, double tol) {
    const int n = N * N * N;
    const double reaction = 0.01;
    // Coefficient arrays for the 7-point stencil, one value per unknown (h-scaled: unit grid spacing).
    const double diag = 6.0 + 3.0 * adv + reaction;
    std::vector<T> c(n, T(diag)), xm(n, T(-(1.0 + adv))), xp(n, T(-1.0)), ym(n, T(-(1.0 + adv))),
        yp(n, T(-1.0)), zm(n, T(-(1.0 + adv))), zp(n, T(-1.0));
    auto A = build_stencil7_csr<T>(N, N, N, c.data(), xm.data(), xp.data(), ym.data(), yp.data(), zm.data(), zp.data());
    std::vector<T> b(n, T(1)), x(n);

    Solver solver(requested);
    SolveOptions opts;
    opts.method = method;
    opts.criterion = crit;
    opts.tolerance = tol;
    SolveInfo info;

    std::printf("Grid              : %d x %d x %d  (%d unknowns, %zu nonzeros)\n", N, N, N, n, A.values.size());
    std::printf("Backend selected  : %s\n", solver.backend().name().c_str());

    const auto t0 = std::chrono::steady_clock::now();
    const Status s = solver.solve(A.view(), b.data(), x.data(), opts, &info);
    const auto t1 = std::chrono::steady_clock::now();

    std::printf("Ran on            : %s\n", solver.last_backend_used().name().c_str());
    std::printf("Method            : %s\n", to_string(method));
    if (s != Status::Ok) {
        std::printf("Solve failed: %s (%s); iterations = %d, backward error = %.2e\n", to_string(s),
                    solver.last_error().c_str(), info.iterations, info.backward_error);
        return 1;
    }

    // independent residual check
    double rr = 0, bb = 0, umax = 0;
    const auto V = A.view();
    for (int i = 0; i < n; ++i) {
        double r = double(b[i]);
        for (int k = V.row_ptr[i]; k < V.row_ptr[i + 1]; ++k) r -= double(V.values[k]) * double(x[V.col_idx[k]]);
        rr += r * r;
        bb += double(b[i]) * double(b[i]);
        umax = std::max(umax, double(x[i]));
    }
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("iterations = %d, time = %.2f ms, ||b-Ax||/||b|| = %.2e (solver reported %.2e), backward error = %.2e, "
                "max(u) = %.4f\n",
                info.iterations, ms, std::sqrt(rr / bb), info.relative_residual, info.backward_error, umax);
    return 0;
}

int main(int argc, char** argv) {
    try {
        const int N = argc > 1 ? std::atoi(argv[1]) : 48;
        const BackendType t = argc > 2 ? backend_from_string(argv[2]) : BackendType::Auto;
        const std::string ms = argc > 3 ? argv[3] : "auto";
        const std::string prec = argc > 4 ? argv[4] : "double";
        const double adv = argc > 5 ? std::atof(argv[5]) : 0.0;
        const std::string cs = argc > 6 ? argv[6] : "relative";
        if (cs != "relative" && cs != "backward") throw std::invalid_argument("criterion must be relative or backward");
        const StopCriterion crit = cs == "backward" ? StopCriterion::BackwardError : StopCriterion::RelativeResidual;
        const double tol = argc > 7 ? std::atof(argv[7]) : 0.0;
        const Method m = ms == "auto" ? (adv == 0.0 ? Method::ConjugateGradient : Method::BiCGSTAB) : method_from_string(ms);

        std::printf("Available backends:");
        for (auto b : available_backends()) std::printf(" %s", to_string(b));
        std::printf("\n");

        return prec == "float" ? run<float>(N, t, m, adv, crit, tol) : run<double>(N, t, m, adv, crit, tol);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
