#include "linsolve/linsolve.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#include "backend_factories.hpp"
#include "iterative.hpp"

namespace linsolve {

// Stubs for backends that were not compiled in.
namespace detail {
#ifndef LINSOLVE_HAS_CUDA
std::unique_ptr<Backend> make_cuda_backend() { return nullptr; }
#endif
#ifndef LINSOLVE_HAS_METAL
std::unique_ptr<Backend> make_metal_backend() { return nullptr; }
#endif
}  // namespace detail

const char* to_string(BackendType t) {
    switch (t) {
        case BackendType::Auto:  return "auto";
        case BackendType::CPU:   return "cpu";
        case BackendType::CUDA:  return "cuda";
        case BackendType::Metal: return "metal";
    }
    return "unknown";
}

const char* to_string(Method m) {
    switch (m) {
        case Method::Jacobi:            return "jacobi";
        case Method::GaussSeidel:       return "gauss-seidel";
        case Method::ConjugateGradient: return "cg";
        case Method::BiCGSTAB:          return "bicgstab";
    }
    return "unknown";
}

const char* to_string(Status s) {
    switch (s) {
        case Status::Ok:              return "ok";
        case Status::NotConverged:    return "not converged";
        case Status::Breakdown:       return "breakdown";
        case Status::InvalidArgument: return "invalid argument";
        case Status::Unsupported:     return "unsupported";
        case Status::BackendError:    return "backend error";
    }
    return "unknown";
}

static std::string lower(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

BackendType backend_from_string(const std::string& name) {
    const std::string s = lower(name);
    if (s == "auto")  return BackendType::Auto;
    if (s == "cpu")   return BackendType::CPU;
    if (s == "cuda")  return BackendType::CUDA;
    if (s == "metal") return BackendType::Metal;
    throw std::invalid_argument("linsolve: unknown backend '" + name +
                                "' (expected auto, cpu, cuda or metal)");
}

Method method_from_string(const std::string& name) {
    const std::string s = lower(name);
    if (s == "jacobi") return Method::Jacobi;
    if (s == "gauss-seidel" || s == "gaussseidel" || s == "gs") return Method::GaussSeidel;
    if (s == "cg" || s == "conjugate-gradient" || s == "conjugategradient") return Method::ConjugateGradient;
    if (s == "bicgstab") return Method::BiCGSTAB;
    throw std::invalid_argument("linsolve: unknown method '" + name +
                                "' (expected jacobi, gauss-seidel, cg or bicgstab)");
}

// ---------------------------------------------------------------------------
// Backend::solve - shared validation, then dispatch to the implementation.
// ---------------------------------------------------------------------------
namespace {
template <class T>
bool precheck_ok(Backend& be, const CsrMatrix<T>& A, const T* b, T* x, const SolveOptions& opts,
                 std::string& msg, Status& st) {
    if (!detail::validate_args(A, b, x, opts, msg)) {
        st = Status::InvalidArgument;
        return false;
    }
    if constexpr (std::is_same_v<T, double>) {
        if (!be.supports_double()) {
            msg = be.name() + " does not support double precision";
            st = Status::Unsupported;
            return false;
        }
    }
    if (!be.supports(opts.method)) {
        msg = be.name() + " does not implement " + to_string(opts.method);
        st = Status::Unsupported;
        return false;
    }
    return true;
}
}  // namespace

Status Backend::solve(const CsrMatrix<float>& A, const float* b, float* x, const SolveOptions& opts,
                      SolveInfo* info) {
    std::string msg;
    Status st = Status::Ok;
    if (!precheck_ok(*this, A, b, x, opts, msg, st)) return fail(st, msg);
    SolveInfo local;
    return solve_f32(A, b, x, opts, info ? *info : local);
}

Status Backend::solve(const CsrMatrix<double>& A, const double* b, double* x, const SolveOptions& opts,
                      SolveInfo* info) {
    std::string msg;
    Status st = Status::Ok;
    if (!precheck_ok(*this, A, b, x, opts, msg, st)) return fail(st, msg);
    SolveInfo local;
    return solve_f64(A, b, x, opts, info ? *info : local);
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------
namespace {

std::unique_ptr<Backend> make(BackendType t) {
    switch (t) {
        case BackendType::CPU:   return detail::make_cpu_backend();
        case BackendType::CUDA:  return detail::make_cuda_backend();
        case BackendType::Metal: return detail::make_metal_backend();
        case BackendType::Auto:  return nullptr;
    }
    return nullptr;
}

constexpr BackendType kPreference[] = {BackendType::CUDA, BackendType::Metal, BackendType::CPU};

}  // namespace

bool is_available(BackendType t) {
    if (t == BackendType::Auto) return true;
    return make(t) != nullptr;
}

std::vector<BackendType> available_backends() {
    std::vector<BackendType> out;
    for (BackendType t : kPreference)
        if (is_available(t)) out.push_back(t);
    return out;
}

std::unique_ptr<Backend> create_backend(BackendType requested) {
    if (requested == BackendType::Auto) {
        const char* env = std::getenv("LINSOLVE_BACKEND");
        if (env && *env) {
            BackendType e = backend_from_string(env);
            if (e != BackendType::Auto) requested = e;
        }
    }

    if (requested != BackendType::Auto) {
        auto b = make(requested);
        if (!b)
            throw std::runtime_error(std::string("linsolve: backend '") + to_string(requested) +
                                     "' is not available (not compiled in, or no suitable device found)");
        return b;
    }

    for (BackendType t : kPreference)
        if (auto b = make(t)) return b;

    throw std::runtime_error("linsolve: no backend available");  // CPU is always built
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------
Solver::Solver(BackendType requested) : primary_(create_backend(requested)), last_used_(primary_.get()) {}

template <class T>
Status Solver::run(const CsrMatrix<T>& A, const T* b, T* x, const SolveOptions& opts, SolveInfo* info) {
    Backend* be = primary_.get();
    bool needs_cpu = !be->supports(opts.method);
    if constexpr (std::is_same_v<T, double>) needs_cpu = needs_cpu || !be->supports_double();
    if (needs_cpu) {
        if (!cpu_fallback_) cpu_fallback_ = detail::make_cpu_backend();
        be = cpu_fallback_.get();
    }
    last_used_ = be;
    return be->solve(A, b, x, opts, info);
}

Status Solver::solve(const CsrMatrix<float>& A, const float* b, float* x, const SolveOptions& opts,
                     SolveInfo* info) {
    return run(A, b, x, opts, info);
}
Status Solver::solve(const CsrMatrix<double>& A, const double* b, double* x, const SolveOptions& opts,
                     SolveInfo* info) {
    return run(A, b, x, opts, info);
}

}  // namespace linsolve
