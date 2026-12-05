// linsolve - sparse linear system solver (A x = b) using iterative methods,
// with pluggable hardware backends. Aimed at matrices from PDE discretisations
// such as 7-point stencils on 3-D grids (diffusion, advection-diffusion/transport).
//
// Matrix format: CSR (compressed sparse row), 32-bit indices, any sparsity
// pattern. Column indices within a row need not be sorted; duplicate entries
// are summed.
//
// Methods:
//   Jacobi             x <- x + D^-1 (b - A x)
//   GaussSeidel        multicolor Gauss-Seidel: rows are grouped into colors
//                      such that no two coupled rows share a color; colors are
//                      swept in order, rows within a color in parallel. For a
//                      7-point stencil on a grid this is red-black ordering
//                      (2 colors). Same convergence theory as lexicographic GS.
//   ConjugateGradient  A symmetric positive definite (e.g. pure diffusion)
//   BiCGSTAB           general nonsymmetric A (e.g. upwinded advection-diffusion)
//
// Jacobi / Gauss-Seidel need a nonzero diagonal and converge e.g. for
// (irreducibly) diagonally dominant A, which upwinded transport matrices are.
//
// Backends (all four methods on each):
//   CPU   - portable C++17 (OpenMP where available)   float, double
//   CUDA  - NVIDIA GPUs (custom kernels + cuBLAS)     float, double
//   Metal - Apple silicon GPUs (custom MSL kernels)   float only
//
// Conventions: b and x are length-n vectors; x and b must not alias. x receives
// the solution (and is the initial guess if SolveOptions::use_initial_guess).
// On Status::NotConverged, x holds the last iterate.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace linsolve {

enum class BackendType { Auto, CPU, CUDA, Metal };

enum class Method { Jacobi, GaussSeidel, ConjugateGradient, BiCGSTAB };

enum class Status {
    Ok = 0,
    NotConverged,     // hit max_iterations, or the iteration diverged
    Breakdown,        // zero diagonal (Jacobi/GS); p^T A p <= 0 (CG: A not SPD); BiCGSTAB breakdown
    InvalidArgument,  // bad CSR structure / pointers / options
    Unsupported,      // backend cannot run this method / precision
    BackendError      // driver / runtime failure; see Backend::last_error()
};

// Non-owning view of an n x n CSR matrix. Must stay valid for the duration of a solve.
template <class T>
struct CsrMatrix {
    int n = 0;                       // rows == columns
    const int* row_ptr = nullptr;    // n + 1 entries, row_ptr[0] == 0, non-decreasing
    const int* col_idx = nullptr;    // nnz = row_ptr[n] entries, each in [0, n)
    const T* values = nullptr;       // nnz entries
};

struct SolveOptions {
    Method method = Method::ConjugateGradient;
    // Stop when ||b - A x||_2 <= tolerance * ||b||_2.
    // 0 selects a default for the precision: 1e-10 (double), 1e-5 (float).
    double tolerance = 0.0;
    // 0 selects a default: min(10*n + 100, 100000) for CG / BiCGSTAB, 100000 for Jacobi / Gauss-Seidel.
    int max_iterations = 0;
    // If true, x is read as the starting point; otherwise iteration starts at 0.
    bool use_initial_guess = false;
};

struct SolveInfo {
    int iterations = 0;              // iterations performed
    double relative_residual = 0.0;  // ||b - A x||_2 / ||b||_2 at the returned x
};

const char* to_string(BackendType t);
const char* to_string(Method m);
const char* to_string(Status s);

// Parse "auto|cpu|cuda|metal" and "jacobi|gauss-seidel|gs|cg|conjugate-gradient|bicgstab"
// (case-insensitive). Throw std::invalid_argument otherwise.
BackendType backend_from_string(const std::string& name);
Method method_from_string(const std::string& name);

// ---------------------------------------------------------------------------
// Backend interface. Implement solve_f32 / solve_f64 to add a new backend.
// ---------------------------------------------------------------------------
class Backend {
public:
    virtual ~Backend() = default;

    virtual BackendType type() const = 0;
    virtual std::string name() const = 0;  // human readable, includes device name
    virtual bool supports(Method m) const = 0;
    virtual bool supports_double() const = 0;

    // Validates arguments, checks the backend supports the request, then runs it.
    Status solve(const CsrMatrix<float>& A, const float* b, float* x,
                 const SolveOptions& opts = SolveOptions(), SolveInfo* info = nullptr);
    Status solve(const CsrMatrix<double>& A, const double* b, double* x,
                 const SolveOptions& opts = SolveOptions(), SolveInfo* info = nullptr);

    // Message describing the most recent non-Ok result (empty after success).
    const std::string& last_error() const { return last_error_; }

protected:
    // Called with already-validated arguments and a supported method/precision.
    virtual Status solve_f32(const CsrMatrix<float>& A, const float* b, float* x,
                             const SolveOptions& opts, SolveInfo& info) = 0;
    virtual Status solve_f64(const CsrMatrix<double>& A, const double* b, double* x,
                             const SolveOptions& opts, SolveInfo& info) = 0;

    Status ok() {
        last_error_.clear();
        return Status::Ok;
    }
    Status fail(Status s, std::string msg) {
        last_error_ = std::move(msg);
        return s;
    }

private:
    std::string last_error_;
};

// ---------------------------------------------------------------------------
// Backend discovery / creation
// ---------------------------------------------------------------------------

// Backends that were compiled in AND have a usable device at runtime.
// Ordered by preference: CUDA, Metal, CPU.
std::vector<BackendType> available_backends();
bool is_available(BackendType t);

// With BackendType::Auto the first available of CUDA -> Metal -> CPU is used;
// the environment variable LINSOLVE_BACKEND (cpu | cuda | metal) overrides Auto.
// Requesting a specific backend that is unavailable throws std::runtime_error.
std::unique_ptr<Backend> create_backend(BackendType requested = BackendType::Auto);

// ---------------------------------------------------------------------------
// Solver: owns a backend and transparently falls back to the CPU backend for
// requests the chosen backend cannot handle (currently: double on Metal).
// ---------------------------------------------------------------------------
class Solver {
public:
    explicit Solver(BackendType requested = BackendType::Auto);

    const Backend& backend() const { return *primary_; }
    const Backend& last_backend_used() const { return *last_used_; }
    std::string last_error() const { return last_used_->last_error(); }

    Status solve(const CsrMatrix<float>& A, const float* b, float* x,
                 const SolveOptions& opts = SolveOptions(), SolveInfo* info = nullptr);
    Status solve(const CsrMatrix<double>& A, const double* b, double* x,
                 const SolveOptions& opts = SolveOptions(), SolveInfo* info = nullptr);

private:
    template <class T>
    Status run(const CsrMatrix<T>& A, const T* b, T* x, const SolveOptions& opts, SolveInfo* info);

    std::unique_ptr<Backend> primary_;
    std::unique_ptr<Backend> cpu_fallback_;
    const Backend* last_used_;
};

}  // namespace linsolve
