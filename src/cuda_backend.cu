// CUDA backend: Jacobi, multicolor Gauss-Seidel, CG and BiCGSTAB on CSR matrices.
//
//  * CSR sparse matrix-vector product, residual, Jacobi update and the
//    per-color Gauss-Seidel update are small custom kernels (one thread per row).
//  * axpy / scal / copy use cuBLAS; so do double dot products. Float dot
//    products use a small kernel that accumulates in double.
//  * Gauss-Seidel, residual and float dot products accumulate in double even
//    for float data (see k_gs_color for why and what it costs).
//
// Gauss-Seidel: rows are grouped by color on the host (src/iterative.hpp). Rows
// of one color are not coupled, so one kernel launch updates a whole color in
// parallel; launches on the same stream execute in order, which gives the
// color-to-color dependency of a Gauss-Seidel sweep.
//
// The matrix and all work vectors stay resident on the device for the whole
// solve; only scalars (dot products) travel back to the host per iteration.
//
// The kernels contain no shared memory or barriers and are launched through
// LS_LAUNCH, so the test suite can run this exact file on the CPU
// (-DLINSOLVE_CUDA_SHIM, see tests/cuda_shim) to validate kernel logic without a GPU.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "backend_factories.hpp"
#include "iterative.hpp"

#ifdef LINSOLVE_CUDA_SHIM
// CPU emulation of a 1-D kernel launch: run every thread of every block in turn.
template <class F>
static void ls_launch(int grid, int block, F f) {
    for (int b = 0; b < grid; ++b)
        for (int t = 0; t < block; ++t) {
            blockIdx.x = b;
            blockDim.x = block;
            threadIdx.x = t;
            f();
        }
}
#define LS_LAUNCH(kernel, grid, block, ...) ls_launch(grid, block, [&] { kernel(__VA_ARGS__); })
#else
#define LS_LAUNCH(kernel, grid, block, ...) kernel<<<grid, block>>>(__VA_ARGS__)
#endif

namespace linsolve::detail {
namespace {

// ---------------------------------------------------------------------------
// Kernels (one thread per row)
// ---------------------------------------------------------------------------
template <class T>
__global__ void k_spmv(int n, const int* rp, const int* ci, const T* v, const T* x, T* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T s = T(0);
    for (int k = rp[i]; k < rp[i + 1]; ++k) s += v[k] * x[ci[k]];
    y[i] = s;
}

// r = b - A x, accumulated in double (see k_gs_color): near convergence b and A x
// nearly cancel, and a float sum would leave r dominated by rounding error.
template <class T>
__global__ void k_residual(int n, const int* rp, const int* ci, const T* v, const T* x, const T* b, T* r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = static_cast<double>(b[i]);
    for (int k = rp[i]; k < rp[i + 1]; ++k) s -= static_cast<double>(v[k]) * static_cast<double>(x[ci[k]]);
    r[i] = static_cast<T>(s);
}

// x += invD .* r
template <class T>
__global__ void k_jacobi_update(int n, const T* invD, const T* r, T* x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += invD[i] * r[i];
}

// Gauss-Seidel update of the `count` rows listed in `rows` (all of one color):
// x_i = (b_i - sum_{j != i} a_ij x_j) / a_ii.  Rows of one color are not coupled,
// so no thread reads a value another thread of this launch writes.
//
// The sum is accumulated in double even for float data. b_i - sum a_ij x_j
// subtracts neighbour terms much larger than the result (for a diffusion
// matrix, ~6|x| against b_i), so a float sum loses accuracy in proportion to |x|
// and float32 Gauss-Seidel stalls above the default 1e-5 tolerance on large
// grids (e.g. 1.26e-5 on a 64^3 Poisson problem). A product of two floats is
// exact in double, so x_i comes out as the correctly rounded update. The kernel
// is memory bound, so the slow FP64 rate of consumer GPUs costs almost nothing
// (measured on an RTX 4090: within a few percent at 80^3 and 96^3).
template <class T>
__global__ void k_gs_color(int count, const int* rows, const int* rp, const int* ci, const T* v, const T* invD,
                           const T* b, T* x) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int i = rows[t];
    double s = static_cast<double>(b[i]);
    for (int k = rp[i]; k < rp[i + 1]; ++k) {
        const int j = ci[k];
        if (j != i) s -= static_cast<double>(v[k]) * static_cast<double>(x[j]);
    }
    x[i] = static_cast<T>(s * static_cast<double>(invD[i]));
}

// Dot product of float vectors accumulated in double, without barriers (so it
// also runs under the CPU shim): kDotThreads threads each sum a strided slice
// (coalesced across threads) and the host adds the partials. cublasSdot
// accumulates in float, which near the float accuracy limit made the
// convergence test unreliable; the double path keeps cublasDdot.
constexpr int kDotThreads = 4096;

template <class T>
__global__ void k_dot_partial(int n, const T* a, const T* b, double* partial) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= kDotThreads) return;
    double s = 0.0;
    for (int i = t; i < n; i += kDotThreads) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    partial[t] = s;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(static_cast<int>(s)));
}

template <class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count = 0) {
        check(cudaMalloc(reinterpret_cast<void**>(&p_), std::max<size_t>(count, 1) * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { if (p_) cudaFree(p_); }
    DeviceBuffer(DeviceBuffer&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return p_; }

private:
    T* p_ = nullptr;
};

template <class T>
void upload(DeviceBuffer<T>& d, const T* host, size_t count, const char* what) {
    if (count) check(cudaMemcpy(d.get(), host, count * sizeof(T), cudaMemcpyHostToDevice), what);
}

// --- precision-overloaded cuBLAS wrappers -----------------------------------
cublasStatus_t blas_dot(cublasHandle_t h, int n, const double* x, const double* y, double* out) { return cublasDdot(h, n, x, 1, y, 1, out); }
cublasStatus_t blas_axpy(cublasHandle_t h, int n, float a, const float* x, float* y) { return cublasSaxpy(h, n, &a, x, 1, y, 1); }
cublasStatus_t blas_axpy(cublasHandle_t h, int n, double a, const double* x, double* y) { return cublasDaxpy(h, n, &a, x, 1, y, 1); }
cublasStatus_t blas_scal(cublasHandle_t h, int n, float a, float* x) { return cublasSscal(h, n, &a, x, 1); }
cublasStatus_t blas_scal(cublasHandle_t h, int n, double a, double* x) { return cublasDscal(h, n, &a, x, 1); }
cublasStatus_t blas_copy(cublasHandle_t h, int n, const float* x, float* y) { return cublasScopy(h, n, x, 1, y, 1); }
cublasStatus_t blas_copy(cublasHandle_t h, int n, const double* x, double* y) { return cublasDcopy(h, n, x, 1, y, 1); }

constexpr int kBlock = 256;
inline int grid_for(int count) { return (count + kBlock - 1) / kBlock; }

template <class T>
class CudaOps {
public:
    CudaOps(cublasHandle_t h, const SparseSystem<T>& s, int nvec)
        : h_(h),
          n_(s.A.n),
          nnz_(s.A.row_ptr[s.A.n]),
          rp_(static_cast<size_t>(s.A.n) + 1),
          ci_(static_cast<size_t>(nnz_)),
          val_(static_cast<size_t>(nnz_)),
          invD_(s.inv_diag.size()),
          rows_(s.coloring.rows.size()),
          color_ptr_(s.coloring.color_ptr) {
        upload(rp_, s.A.row_ptr, static_cast<size_t>(n_) + 1, "upload row_ptr");
        upload(ci_, s.A.col_idx, static_cast<size_t>(nnz_), "upload col_idx");
        upload(val_, s.A.values, static_cast<size_t>(nnz_), "upload values");
        upload(invD_, s.inv_diag.data(), s.inv_diag.size(), "upload 1/diag(A)");
        upload(rows_, s.coloring.rows.data(), s.coloring.rows.size(), "upload color rows");
        d_.reserve(static_cast<size_t>(nvec));
        for (int i = 0; i < nvec; ++i) d_.emplace_back(static_cast<size_t>(n_));
    }

    void load(Slot s, const T* h) { check(cudaMemcpy(v(s), h, sizeof(T) * n_, cudaMemcpyHostToDevice), "upload vector"); }
    void store(Slot s, T* h) { check(cudaMemcpy(h, v(s), sizeof(T) * n_, cudaMemcpyDeviceToHost), "download vector"); }
    void zero(Slot s) { check(cudaMemset(v(s), 0, sizeof(T) * n_), "cudaMemset"); }
    void copy(Slot dst, Slot src) { check(blas_copy(h_, n_, v(src), v(dst)), "copy"); }

    void matvec(Slot y, Slot x) {
        LS_LAUNCH(k_spmv<T>, grid_for(n_), kBlock, n_, rp_.get(), ci_.get(), val_.get(), v(x), v(y));
        check(cudaGetLastError(), "spmv launch");
    }

    void residual(Slot r, Slot x, Slot b) {
        LS_LAUNCH(k_residual<T>, grid_for(n_), kBlock, n_, rp_.get(), ci_.get(), val_.get(), v(x), v(b), v(r));
        check(cudaGetLastError(), "residual launch");
    }

    double dot(Slot a, Slot b) {
        if constexpr (std::is_same_v<T, double>) {
            T out = 0;
            check(blas_dot(h_, n_, v(a), v(b), &out), "dot");  // host pointer mode: synchronises
            return static_cast<double>(out);
        } else {
            LS_LAUNCH(k_dot_partial<T>, grid_for(kDotThreads), kBlock, n_, v(a), v(b), partial_.get());
            check(cudaGetLastError(), "dot launch");
            check(cudaMemcpy(partial_host_.data(), partial_.get(), sizeof(double) * kDotThreads, cudaMemcpyDeviceToHost),
                  "download dot partials");  // synchronises
            double s = 0.0;
            for (double p : partial_host_) s += p;
            return s;
        }
    }

    void axpy(double alpha, Slot x, Slot y) { check(blas_axpy(h_, n_, static_cast<T>(alpha), v(x), v(y)), "axpy"); }

    void xpay(double beta, Slot x, Slot y) {  // y = x + beta * y
        check(blas_scal(h_, n_, static_cast<T>(beta), v(y)), "scal");
        check(blas_axpy(h_, n_, T(1), v(x), v(y)), "axpy");
    }

    void jacobi_update(Slot x, Slot r) {
        LS_LAUNCH(k_jacobi_update<T>, grid_for(n_), kBlock, n_, invD_.get(), v(r), v(x));
        check(cudaGetLastError(), "jacobi update launch");
    }

    // One sweep: colors in order, all rows of a color in parallel. Same-stream
    // launches run in order, so each color sees the previous colors' updates.
    void gs_sweep(Slot x, Slot b) {
        for (size_t c = 0; c + 1 < color_ptr_.size(); ++c) {
            const int begin = color_ptr_[c];
            const int count = color_ptr_[c + 1] - begin;
            if (count <= 0) continue;
            LS_LAUNCH(k_gs_color<T>, grid_for(count), kBlock, count, rows_.get() + begin, rp_.get(), ci_.get(),
                      val_.get(), invD_.get(), v(b), v(x));
            check(cudaGetLastError(), "gauss-seidel launch");
        }
    }

private:
    T* v(Slot s) const { return d_[static_cast<size_t>(s)].get(); }

    cublasHandle_t h_;
    int n_;
    int nnz_;
    DeviceBuffer<int> rp_, ci_;
    DeviceBuffer<T> val_, invD_;
    DeviceBuffer<int> rows_;
    std::vector<int> color_ptr_;
    std::vector<DeviceBuffer<T>> d_;
    DeviceBuffer<double> partial_{static_cast<size_t>(kDotThreads)};  // float dot: per-thread double partial sums
    std::vector<double> partial_host_ = std::vector<double>(static_cast<size_t>(kDotThreads));
};

class CudaBackend final : public Backend {
public:
    CudaBackend() {
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count <= 0) throw std::runtime_error("no CUDA device found");
        check(cudaSetDevice(0), "cudaSetDevice");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        name_ = std::string("CUDA (sparse CSR) on ") + prop.name;
        check(cublasCreate(&handle_), "cublasCreate");
    }
    ~CudaBackend() override {
        if (handle_) cublasDestroy(handle_);
    }

    BackendType type() const override { return BackendType::CUDA; }
    std::string name() const override { return name_; }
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
            CudaOps<T> ops(handle_, sys, num_vectors(o.method));
            s = drive<T>(ops, o, A.n, sys.anorm, b, x, info, err);
            return s == Status::Ok ? ok() : fail(s, err);
        } catch (const std::exception& e) {
            return fail(Status::BackendError, e.what());
        }
    }

    cublasHandle_t handle_ = nullptr;
    std::string name_;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() {
    try {
        return std::make_unique<CudaBackend>();
    } catch (...) {
        return nullptr;  // no driver / no device / cuBLAS init failure
    }
}

}  // namespace linsolve::detail
