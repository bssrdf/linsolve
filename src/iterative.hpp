// Backend-independent parts of the solvers.
//
// Every backend provides an "Ops" engine that owns (a copy of or a view on) the
// sparse matrix plus up to eight length-n work vectors addressed by Slot:
//
//   void   load(Slot s, const T* host);      // host -> slot
//   void   store(Slot s, T* host);           // slot -> host
//   void   zero(Slot s);
//   void   copy(Slot dst, Slot src);
//   void   matvec(Slot y, Slot x);           // y = A x
//   void   residual(Slot r, Slot x, Slot b); // r = b - A x
//   double dot(Slot a, Slot b);              // synchronises with the device
//   void   axpy(double alpha, Slot x, Slot y);   // y += alpha * x
//   void   xpay(double beta,  Slot x, Slot y);    // y  = x + beta * y
//   void   jacobi_update(Slot x, Slot r);         // x += D^-1 * r
//   void   gs_sweep(Slot x, Slot b);              // one multicolor Gauss-Seidel sweep
//
// All control flow (convergence tests, restarts, breakdown and divergence
// detection) lives here, so a backend only needs correct primitives.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

#include "linsolve/linsolve.hpp"

namespace linsolve::detail {

// Work vectors. CG / Jacobi / Gauss-Seidel use the first five; BiCGSTAB all eight.
enum Slot : int { kX = 0, kB, kR, kP, kQ, kS, kT, kU, kMaxSlots };

inline int num_vectors(Method m) { return m == Method::BiCGSTAB ? static_cast<int>(kMaxSlots) : static_cast<int>(kS); }

template <class T>
constexpr double default_tolerance() {
    return std::is_same_v<T, float> ? 1e-5 : 1e-10;
}

inline int default_max_iterations(Method m, int n) {
    if (m == Method::Jacobi || m == Method::GaussSeidel) return 100000;
    return static_cast<int>(std::min<long long>(10LL * n + 100, 100000));
}

// ---------------------------------------------------------------------------
// Argument validation (structure of the CSR matrix, options, pointers)
// ---------------------------------------------------------------------------
template <class T>
bool validate_args(const CsrMatrix<T>& A, const T* b, const T* x, const SolveOptions& o, std::string& msg) {
    if (A.n <= 0) { msg = "n must be positive"; return false; }
    if (!A.row_ptr) { msg = "row_ptr must be non-null"; return false; }
    if (!b || !x) { msg = "b and x must be non-null"; return false; }
    if (static_cast<const void*>(b) == static_cast<const void*>(x)) { msg = "x must not alias b"; return false; }
    if (!(o.tolerance >= 0.0) || std::isinf(o.tolerance)) { msg = "tolerance must be finite and >= 0"; return false; }
    if (o.max_iterations < 0) { msg = "max_iterations must be >= 0"; return false; }
    if (o.stagnation_window < 0) { msg = "stagnation_window must be >= 0"; return false; }
    if (o.criterion != StopCriterion::RelativeResidual && o.criterion != StopCriterion::BackwardError) {
        msg = "unknown stop criterion";
        return false;
    }

    const int n = A.n;
    if (A.row_ptr[0] != 0) { msg = "row_ptr[0] must be 0"; return false; }
    for (int i = 0; i < n; ++i)
        if (A.row_ptr[i + 1] < A.row_ptr[i]) { msg = "row_ptr must be non-decreasing"; return false; }
    const int nnz = A.row_ptr[n];
    if (nnz > 0 && (!A.col_idx || !A.values)) { msg = "col_idx and values must be non-null when nnz > 0"; return false; }
    for (int k = 0; k < nnz; ++k)
        if (A.col_idx[k] < 0 || A.col_idx[k] >= n) { msg = "col_idx entry out of range [0, n)"; return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Diagonal: sum of the entries with col == row (duplicates are summed).
// Returns false if any row has a zero, missing or non-finite diagonal.
// ---------------------------------------------------------------------------
template <class T>
bool inverse_diagonal(const CsrMatrix<T>& A, std::vector<T>& inv) {
    inv.assign(static_cast<size_t>(A.n), T(0));
    for (int i = 0; i < A.n; ++i) {
        T d = T(0);
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k)
            if (A.col_idx[k] == i) d += A.values[k];
        if (!(std::fabs(d) > T(0)) || !std::isfinite(d)) return false;
        inv[static_cast<size_t>(i)] = T(1) / d;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Multicolor ordering. Greedy coloring of the graph of A + A^T (so the
// result is valid for nonsymmetric values and nonsymmetric patterns): no two
// rows that are coupled by a nonzero share a color. Rows of one color can then
// be updated simultaneously, which makes a Gauss-Seidel sweep parallel.
// A 7-point stencil on a grid in natural ordering yields 2 colors (red-black).
// ---------------------------------------------------------------------------
struct Coloring {
    std::vector<int> color_ptr;  // num_colors + 1 offsets into rows
    std::vector<int> rows;       // row indices grouped by color, ascending within a color
    int num_colors() const { return color_ptr.empty() ? 0 : static_cast<int>(color_ptr.size()) - 1; }
};

inline Coloring compute_coloring(int n, const int* row_ptr, const int* col_idx) {
    const int nnz = row_ptr[n];

    // transpose pattern (column -> rows), so neighbours in both directions are seen
    std::vector<int> trp(static_cast<size_t>(n) + 1, 0), tci(static_cast<size_t>(nnz));
    for (int k = 0; k < nnz; ++k) ++trp[static_cast<size_t>(col_idx[k]) + 1];
    for (int i = 0; i < n; ++i) trp[static_cast<size_t>(i) + 1] += trp[static_cast<size_t>(i)];
    {
        std::vector<int> pos(trp.begin(), trp.end() - 1);
        for (int i = 0; i < n; ++i)
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) tci[static_cast<size_t>(pos[static_cast<size_t>(col_idx[k])]++)] = i;
    }

    std::vector<int> color(static_cast<size_t>(n), -1);
    std::vector<int> stamp;  // stamp[c] == i  <=>  color c is used by a neighbour of i
    int ncol = 0;
    for (int i = 0; i < n; ++i) {
        auto mark = [&](int j) {
            if (j != i && color[static_cast<size_t>(j)] >= 0) stamp[static_cast<size_t>(color[static_cast<size_t>(j)])] = i;
        };
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) mark(col_idx[k]);
        for (int k = trp[static_cast<size_t>(i)]; k < trp[static_cast<size_t>(i) + 1]; ++k) mark(tci[static_cast<size_t>(k)]);
        int c = 0;
        while (c < ncol && stamp[static_cast<size_t>(c)] == i) ++c;
        color[static_cast<size_t>(i)] = c;
        if (c == ncol) {
            ++ncol;
            stamp.push_back(-1);
        }
    }

    Coloring out;
    out.color_ptr.assign(static_cast<size_t>(ncol) + 1, 0);
    for (int i = 0; i < n; ++i) ++out.color_ptr[static_cast<size_t>(color[static_cast<size_t>(i)]) + 1];
    for (int c = 0; c < ncol; ++c) out.color_ptr[static_cast<size_t>(c) + 1] += out.color_ptr[static_cast<size_t>(c)];
    out.rows.resize(static_cast<size_t>(n));
    std::vector<int> fill(out.color_ptr.begin(), out.color_ptr.end() - 1);
    for (int i = 0; i < n; ++i) out.rows[static_cast<size_t>(fill[static_cast<size_t>(color[static_cast<size_t>(i)])]++)] = i;
    return out;
}

// sqrt(||A||_1 ||A||_inf), an upper bound on ||A||_2 (tight for e.g. a 7-point
// stencil). Entries are taken in absolute value one by one, so duplicates can
// only make it larger. Used by the backward-error criterion and SolveInfo.
template <class T>
double matrix_norm_estimate(const CsrMatrix<T>& A) {
    std::vector<double> col(static_cast<size_t>(A.n), 0.0);
    double row_max = 0.0;
    for (int i = 0; i < A.n; ++i) {
        double rs = 0.0;
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            const double a = std::fabs(static_cast<double>(A.values[k]));
            rs += a;
            col[static_cast<size_t>(A.col_idx[k])] += a;
        }
        row_max = std::max(row_max, rs);
    }
    const double col_max = col.empty() ? 0.0 : *std::max_element(col.begin(), col.end());
    return std::sqrt(row_max * col_max);
}

// What a backend needs to build its Ops engine.
template <class T>
struct SparseSystem {
    CsrMatrix<T> A;
    std::vector<T> inv_diag;  // filled for Jacobi / Gauss-Seidel
    Coloring coloring;        // filled for Gauss-Seidel
    double anorm = 0.0;       // matrix_norm_estimate(A)
};

template <class T>
Status prepare(const CsrMatrix<T>& A, const SolveOptions& o, SparseSystem<T>& sys, std::string& err) {
    sys.A = A;
    sys.anorm = matrix_norm_estimate(A);
    if (o.method == Method::Jacobi || o.method == Method::GaussSeidel) {
        if (!inverse_diagonal(A, sys.inv_diag)) {
            err = "zero, missing or non-finite diagonal entry: Jacobi / Gauss-Seidel need a nonzero diagonal";
            return Status::Breakdown;
        }
    }
    if (o.method == Method::GaussSeidel) sys.coloring = compute_coloring(A.n, A.row_ptr, A.col_idx);
    return Status::Ok;
}

inline std::string sci(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}

inline Status give_up(double rn, double bnorm, int max_iter, std::string& err) {
    err = "did not converge within " + std::to_string(max_iter) + " iterations (relative residual " +
          sci(rn / bnorm) + ")";
    return Status::NotConverged;
}

inline Status diverged(std::string& err) {
    err = "iteration diverged (residual is not finite)";
    return Status::NotConverged;
}

// The stopping test, shared by all methods: ||r|| <= threshold, where the
// threshold is tol ||b|| (RelativeResidual) or tol (||A|| ||x|| + ||b||)
// (BackwardError, needs ||x||: one dot product per evaluation).
struct StopTest {
    double bnorm = 0.0;
    double tol = 0.0;
    double anorm = 0.0;
    bool backward = false;

    template <class Ops>
    double threshold(Ops& ops) const {
        if (!backward) return tol * bnorm;
        return tol * (anorm * std::sqrt(ops.dot(kX, kX)) + bnorm);
    }
};

// Detects a residual that has stopped improving (typically: the requested
// tolerance is below the floating-point accuracy limit of the problem).
// "Improving" means beating the best residual so far by 0.1%; tiny gains from
// rounding noise around the limit do not count.
struct StallTracker {
    static constexpr double kGain = 1e-3;
    static constexpr int kKrylovRestarts = 5;

    int window = 0;  // 0: disabled
    double best = HUGE_VAL;
    int best_it = 0;
    int restarts_without_gain = 0;

    bool improves(double rn) const { return rn < best * (1.0 - kGain); }

    // Jacobi / Gauss-Seidel: called with the true residual every iteration.
    bool stalled_at(int it, double rn) {
        if (improves(rn)) {
            best = rn;
            best_it = it;
        }
        return window > 0 && it - best_it >= window;
    }
    // CG / BiCGSTAB: called with the true residual each time the recursive
    // residual claimed convergence but the true one did not confirm it.
    bool stalled_after_restart(double rn) {
        if (improves(rn)) {
            best = rn;
            restarts_without_gain = 0;
        } else {
            ++restarts_without_gain;
        }
        return window > 0 && restarts_without_gain >= kKrylovRestarts;
    }
};

inline Status stagnated(double rn, double bnorm, int it, SolveInfo& info, std::string& err) {
    info.stagnated = true;
    err = "residual stagnated at relative residual " + sci(rn / bnorm) + " after " + std::to_string(it) +
          " iterations without reaching the tolerance; this is likely the floating-point accuracy limit for this "
          "problem (use double precision, a looser tolerance, or StopCriterion::BackwardError)";
    return Status::NotConverged;
}

// ---------------------------------------------------------------------------
// Jacobi (GaussSeidel == false) and multicolor Gauss-Seidel (true).
// The residual is formed from the current iterate before each update, so the
// stopping test is on the true residual of the iterate that gets returned.
// ---------------------------------------------------------------------------
template <bool GaussSeidel, class Ops>
Status stationary(Ops& ops, const StopTest& st, StallTracker& stall, int max_iter, SolveInfo& info,
                  std::string& err) {
    const double bnorm = st.bnorm;
    for (int it = 0;; ++it) {
        ops.residual(kR, kX, kB);
        const double rn = std::sqrt(ops.dot(kR, kR));
        info.iterations = it;
        info.relative_residual = rn / bnorm;
        if (rn <= st.threshold(ops)) return Status::Ok;
        if (!std::isfinite(rn)) return diverged(err);
        if (it >= max_iter) return give_up(rn, bnorm, max_iter, err);
        if (stall.stalled_at(it, rn)) return stagnated(rn, bnorm, it, info, err);
        if constexpr (GaussSeidel)
            ops.gs_sweep(kX, kB);
        else
            ops.jacobi_update(kX, kR);
    }
}

// ---------------------------------------------------------------------------
// Conjugate gradient (A symmetric positive definite). The recursively updated
// residual drifts from b - A x in finite precision, so when it claims
// convergence the true residual is recomputed; if they disagree, restart.
// ---------------------------------------------------------------------------
template <class Ops>
Status conjugate_gradient(Ops& ops, const StopTest& st, StallTracker& stall, int max_iter, SolveInfo& info,
                          std::string& err) {
    const double bnorm = st.bnorm;
    ops.residual(kR, kX, kB);
    ops.copy(kP, kR);
    double rs = ops.dot(kR, kR);

    for (int it = 0;;) {
        double rn = std::sqrt(rs);
        const double thr = st.threshold(ops);
        if (rn <= thr) {
            ops.residual(kR, kX, kB);  // confirm with the true residual (x unchanged, so thr still holds)
            const double rs_true = ops.dot(kR, kR);
            rn = std::sqrt(rs_true);
            info.iterations = it;
            info.relative_residual = rn / bnorm;
            if (rn <= thr) return Status::Ok;
            if (stall.stalled_after_restart(rn)) return stagnated(rn, bnorm, it, info, err);
            ops.copy(kP, kR);  // restart from the true residual
            rs = rs_true;
        }
        info.iterations = it;
        info.relative_residual = rn / bnorm;
        if (!std::isfinite(rn)) return diverged(err);
        if (it >= max_iter) return give_up(rn, bnorm, max_iter, err);

        ops.matvec(kQ, kP);
        const double pq = ops.dot(kP, kQ);
        if (!(pq > 0.0)) {
            err = "CG breakdown: p^T A p <= 0, so A is not symmetric positive definite";
            return Status::Breakdown;
        }
        const double alpha = rs / pq;
        ops.axpy(alpha, kP, kX);
        ops.axpy(-alpha, kQ, kR);
        const double rs_new = ops.dot(kR, kR);
        ops.xpay(rs_new / rs, kR, kP);  // p = r + beta p
        rs = rs_new;
        ++it;
    }
}

// ---------------------------------------------------------------------------
// BiCGSTAB (van der Vorst) for general nonsymmetric A. Slots: r = kR,
// shadow residual r~ = kU, p = kP, v = kQ, s = kS, t = kT. Same safeguard as
// CG: a recursive-residual "convergence" is confirmed against b - A x, and the
// method restarts (new shadow residual) if the two disagree.
// ---------------------------------------------------------------------------
template <class Ops>
Status bicgstab(Ops& ops, const StopTest& st, StallTracker& stall, int max_iter, SolveInfo& info, std::string& err) {
    const double bnorm = st.bnorm;
    auto restart = [&] {
        ops.copy(kU, kR);  // shadow residual
        ops.zero(kP);
        ops.zero(kQ);
    };
    ops.residual(kR, kX, kB);
    restart();
    double rho_old = 1.0, alpha = 1.0, omega = 1.0;
    double rr = ops.dot(kR, kR);

    for (int it = 0;;) {
        double rn = std::sqrt(rr);
        const double thr = st.threshold(ops);
        if (rn <= thr) {
            ops.residual(kR, kX, kB);  // confirm with the true residual (x unchanged, so thr still holds)
            const double rr_true = ops.dot(kR, kR);
            rn = std::sqrt(rr_true);
            info.iterations = it;
            info.relative_residual = rn / bnorm;
            if (rn <= thr) return Status::Ok;
            if (stall.stalled_after_restart(rn)) return stagnated(rn, bnorm, it, info, err);
            restart();
            rho_old = alpha = omega = 1.0;
            rr = rr_true;
        }
        info.iterations = it;
        info.relative_residual = rn / bnorm;
        if (!std::isfinite(rn)) return diverged(err);
        if (it >= max_iter) return give_up(rn, bnorm, max_iter, err);

        const double rho = ops.dot(kU, kR);
        if (!(std::fabs(rho) > 0.0) || !std::isfinite(rho)) {
            err = "BiCGSTAB breakdown: shadow residual became orthogonal to the residual (rho = 0)";
            return Status::Breakdown;
        }
        // p = r + beta * (p - omega * v);  with p = v = 0 after a restart this gives p = r
        const double beta = (rho / rho_old) * (alpha / omega);
        ops.axpy(-omega, kQ, kP);
        ops.xpay(beta, kR, kP);

        ops.matvec(kQ, kP);  // v = A p
        const double rv = ops.dot(kU, kQ);
        if (!(std::fabs(rv) > 0.0) || !std::isfinite(rv)) {
            err = "BiCGSTAB breakdown: (r~, A p) = 0";
            return Status::Breakdown;
        }
        alpha = rho / rv;

        ops.copy(kS, kR);  // s = r - alpha v
        ops.axpy(-alpha, kQ, kS);
        const double ss = ops.dot(kS, kS);
        if (std::sqrt(ss) <= thr) {  // converged after the half step: x += alpha p, then confirm at the top
            ops.axpy(alpha, kP, kX);
            ops.copy(kR, kS);
            rr = ss;
            rho_old = rho;
            ++it;
            continue;
        }

        ops.matvec(kT, kS);  // t = A s
        const double tt = ops.dot(kT, kT);
        if (!(tt > 0.0)) {
            err = "BiCGSTAB breakdown: A s = 0";
            return Status::Breakdown;
        }
        omega = ops.dot(kT, kS) / tt;
        if (!(std::fabs(omega) > 0.0) || !std::isfinite(omega)) {
            err = "BiCGSTAB breakdown: stabilisation parameter omega = 0";
            return Status::Breakdown;
        }
        ops.axpy(alpha, kP, kX);
        ops.axpy(omega, kS, kX);
        ops.copy(kR, kS);  // r = s - omega t
        ops.axpy(-omega, kT, kR);
        rr = ops.dot(kR, kR);
        rho_old = rho;
        ++it;
    }
}

// ---------------------------------------------------------------------------
// Common driver: load b, handle b == 0, set up the initial guess, run the
// selected method, and always write the last iterate back to x.
// ---------------------------------------------------------------------------
// anorm: matrix_norm_estimate(A), from SparseSystem::anorm.
template <class T, class Ops>
Status drive(Ops& ops, const SolveOptions& o, int n, double anorm, const T* b, T* x, SolveInfo& info,
             std::string& err) {
    info = SolveInfo{};
    const double tol = o.tolerance > 0.0 ? o.tolerance : default_tolerance<T>();
    const int max_iter = o.max_iterations > 0 ? o.max_iterations : default_max_iterations(o.method, n);

    ops.load(kB, b);
    const double bnorm = std::sqrt(ops.dot(kB, kB));
    if (!std::isfinite(bnorm)) {
        err = "b contains non-finite values";
        return Status::InvalidArgument;
    }
    if (bnorm == 0.0) {  // A x = 0 has the solution x = 0 for nonsingular A
        std::fill(x, x + n, T(0));
        return Status::Ok;
    }

    if (o.use_initial_guess)
        ops.load(kX, x);
    else
        ops.zero(kX);

    StopTest st;
    st.bnorm = bnorm;
    st.tol = tol;
    st.anorm = anorm;
    st.backward = o.criterion == StopCriterion::BackwardError;
    StallTracker stall;
    stall.window = o.stagnation_window;

    Status s = Status::Unsupported;
    switch (o.method) {
        case Method::Jacobi:            s = stationary<false>(ops, st, stall, max_iter, info, err); break;
        case Method::GaussSeidel:       s = stationary<true>(ops, st, stall, max_iter, info, err); break;
        case Method::ConjugateGradient: s = conjugate_gradient(ops, st, stall, max_iter, info, err); break;
        case Method::BiCGSTAB:          s = bicgstab(ops, st, stall, max_iter, info, err); break;
    }
    const double xnorm = std::sqrt(ops.dot(kX, kX));
    info.backward_error = info.relative_residual * bnorm / (anorm * xnorm + bnorm);
    ops.store(kX, x);
    return s;
}

}  // namespace linsolve::detail
