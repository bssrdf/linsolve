// CPU backend: Jacobi, multicolor Gauss-Seidel, CG and BiCGSTAB on CSR matrices.
// Row loops are parallelised with OpenMP (when available) once there is enough
// work. Within a Gauss-Seidel color no two rows are coupled, so the parallel
// sweep is race-free and deterministic. Dot products accumulate in double.

#include <algorithm>
#include <cmath>
#include <vector>

#include "backend_factories.hpp"
#include "iterative.hpp"

// Without OpenMP the "#pragma omp" lines below are intentionally ignored.
#if !defined(_OPENMP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

namespace linsolve::detail {
namespace {

constexpr long kParallelRows = 2048;  // below this, threading costs more than it saves

template <class T>
class CpuOps {
public:
    CpuOps(const SparseSystem<T>& s, int nvec) : A_(s.A), invD_(s.inv_diag), col_(s.coloring), v_(static_cast<size_t>(nvec)) {
        for (auto& v : v_) v.assign(static_cast<size_t>(A_.n), T(0));
    }

    void load(Slot s, const T* h) { std::copy(h, h + A_.n, v_[s].begin()); }
    void store(Slot s, T* h) { std::copy(v_[s].begin(), v_[s].end(), h); }
    void zero(Slot s) { std::fill(v_[s].begin(), v_[s].end(), T(0)); }
    void copy(Slot d, Slot s) { v_[d] = v_[s]; }

    void matvec(Slot y, Slot x) {
        const long n = A_.n;
        const T* xp = v_[x].data();
        T* yp = v_[y].data();
#pragma omp parallel for schedule(static) if (n >= kParallelRows)
        for (long i = 0; i < n; ++i) yp[i] = row_dot(i, xp);
    }

    void residual(Slot r, Slot x, Slot b) {
        const long n = A_.n;
        const T* xp = v_[x].data();
        const T* bp = v_[b].data();
        T* rp = v_[r].data();
#pragma omp parallel for schedule(static) if (n >= kParallelRows)
        for (long i = 0; i < n; ++i) rp[i] = static_cast<T>(static_cast<double>(bp[i]) - row_dot_d(i, xp));
    }

    double dot(Slot a, Slot b) {
        const long n = A_.n;
        const T* pa = v_[a].data();
        const T* pb = v_[b].data();
        double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n >= 8 * kParallelRows)
        for (long i = 0; i < n; ++i) s += static_cast<double>(pa[i]) * static_cast<double>(pb[i]);
        return s;
    }

    void axpy(double alpha, Slot x, Slot y) {
        const long n = A_.n;
        const T a = static_cast<T>(alpha);
        const T* xp = v_[x].data();
        T* yp = v_[y].data();
#pragma omp parallel for schedule(static) if (n >= 8 * kParallelRows)
        for (long i = 0; i < n; ++i) yp[i] += a * xp[i];
    }

    void xpay(double beta, Slot x, Slot y) {
        const long n = A_.n;
        const T bt = static_cast<T>(beta);
        const T* xp = v_[x].data();
        T* yp = v_[y].data();
#pragma omp parallel for schedule(static) if (n >= 8 * kParallelRows)
        for (long i = 0; i < n; ++i) yp[i] = xp[i] + bt * yp[i];
    }

    void jacobi_update(Slot x, Slot r) {
        const long n = A_.n;
        T* xp = v_[x].data();
        const T* rp = v_[r].data();
        const T* d = invD_.data();
#pragma omp parallel for schedule(static) if (n >= kParallelRows)
        for (long i = 0; i < n; ++i) xp[i] += d[i] * rp[i];
    }

    // One Gauss-Seidel sweep over the colors in order. Rows of one color are
    // independent: x_i = (b_i - sum_{j != i} a_ij x_j) / a_ii.
    // Accumulated in double even for float data, matching the CUDA backend
    // (see k_gs_color in cuda_backend.cu): a float sum loses accuracy to the
    // large cancellation and stalls float32 GS above 1e-5 on large grids.
    void gs_sweep(Slot x, Slot b) {
        T* xp = v_[x].data();
        const T* bp = v_[b].data();
        for (int c = 0; c < col_.num_colors(); ++c) {
            const long beg = col_.color_ptr[static_cast<size_t>(c)];
            const long end = col_.color_ptr[static_cast<size_t>(c) + 1];
#pragma omp parallel for schedule(static) if (end - beg >= kParallelRows)
            for (long t = beg; t < end; ++t) {
                const int i = col_.rows[static_cast<size_t>(t)];
                double s = static_cast<double>(bp[i]);
                for (int k = A_.row_ptr[i]; k < A_.row_ptr[i + 1]; ++k) {
                    const int j = A_.col_idx[k];
                    if (j != i) s -= static_cast<double>(A_.values[k]) * static_cast<double>(xp[j]);
                }
                xp[i] = static_cast<T>(s * static_cast<double>(invD_[static_cast<size_t>(i)]));
            }
        }
    }

private:
    T row_dot(long i, const T* x) const {
        T s = T(0);
        for (int k = A_.row_ptr[i]; k < A_.row_ptr[i + 1]; ++k) s += A_.values[k] * x[A_.col_idx[k]];
        return s;
    }
    // Same in double (residual: b and A x nearly cancel near convergence).
    double row_dot_d(long i, const T* x) const {
        double s = 0.0;
        for (int k = A_.row_ptr[i]; k < A_.row_ptr[i + 1]; ++k)
            s += static_cast<double>(A_.values[k]) * static_cast<double>(x[A_.col_idx[k]]);
        return s;
    }

    CsrMatrix<T> A_;
    const std::vector<T>& invD_;
    const Coloring& col_;
    std::vector<std::vector<T>> v_;
};

class CpuBackend final : public Backend {
public:
    BackendType type() const override { return BackendType::CPU; }
    std::string name() const override {
#ifdef _OPENMP
        return "CPU (sparse CSR, OpenMP)";
#else
        return "CPU (sparse CSR)";
#endif
    }
    bool supports(Method) const override { return true; }
    bool supports_double() const override { return true; }

protected:
    Status solve_f32(const CsrMatrix<float>& A, const float* b, float* x, const SolveOptions& o,
                     SolveInfo& info) override {
        return run(A, b, x, o, info);
    }
    Status solve_f64(const CsrMatrix<double>& A, const double* b, double* x, const SolveOptions& o,
                     SolveInfo& info) override {
        return run(A, b, x, o, info);
    }

private:
    template <class T>
    Status run(const CsrMatrix<T>& A, const T* b, T* x, const SolveOptions& o, SolveInfo& info) {
        try {
            SparseSystem<T> sys;
            std::string err;
            Status s = prepare(A, o, sys, err);
            if (s != Status::Ok) return fail(s, err);
            CpuOps<T> ops(sys, num_vectors(o.method));
            s = drive<T>(ops, o, A.n, sys.anorm, b, x, info, err);
            return s == Status::Ok ? ok() : fail(s, err);
        } catch (const std::exception& e) {
            return fail(Status::BackendError, e.what());
        }
    }
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

}  // namespace linsolve::detail
