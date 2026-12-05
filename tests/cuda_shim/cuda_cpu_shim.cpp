#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

const char* cudaGetErrorString(cudaError_t) { return "cuda shim error"; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
ls_dim3 blockIdx, blockDim, threadIdx;
cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return *p ? cudaSuccess : cudaErrorShim; }
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
cudaError_t cudaGetDeviceCount(int* c) { *c = 1; return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { std::strcpy(p->name, "CPU shim"); return cudaSuccess; }

cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(std::malloc(1)); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDestroy(cublasHandle_t h) { std::free(h); return CUBLAS_STATUS_SUCCESS; }

namespace {
template <class T>
void gemv(cublasOperation_t op, int m, int n, T alpha, const T* A, int lda, const T* x, int incx, T beta, T* y, int incy) {
    // A is m x n, column-major: A(i,j) = A[i + j*lda].  op N: y(m) = A x(n);  op T: y(n) = A^T x(m).
    const int ylen = (op == CUBLAS_OP_N) ? m : n;
    const int xlen = (op == CUBLAS_OP_N) ? n : m;
    for (int r = 0; r < ylen; ++r) {
        T s = 0;
        for (int c = 0; c < xlen; ++c) {
            const T a = (op == CUBLAS_OP_N) ? A[r + (size_t)c * lda] : A[c + (size_t)r * lda];
            s += a * x[(size_t)c * incx];
        }
        T& out = y[(size_t)r * incy];
        out = alpha * s + (beta == T(0) ? T(0) : beta * out);  // beta == 0: y is not read (may hold NaN)
    }
}
template <class T> void dotp(int n, const T* x, int ix, const T* y, int iy, T* r) { T s = 0; for (int i = 0; i < n; ++i) s += x[(size_t)i*ix] * y[(size_t)i*iy]; *r = s; }
template <class T> void axpy(int n, T a, const T* x, int ix, T* y, int iy) { for (int i = 0; i < n; ++i) y[(size_t)i*iy] += a * x[(size_t)i*ix]; }
template <class T> void scal(int n, T a, T* x, int ix) { for (int i = 0; i < n; ++i) x[(size_t)i*ix] *= a; }
template <class T> void cpy(int n, const T* x, int ix, T* y, int iy) { for (int i = 0; i < n; ++i) y[(size_t)i*iy] = x[(size_t)i*ix]; }
template <class T>
void dgmm(cublasSideMode_t side, int m, int n, const T* A, int lda, const T* x, int incx, T* C, int ldc) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)  // LEFT: C = diag(x) * A (scale row i);  RIGHT: C = A * diag(x) (scale column j)
            C[i + (size_t)j * ldc] = A[i + (size_t)j * lda] * x[(size_t)(side == CUBLAS_SIDE_LEFT ? i : j) * incx];
}
}  // namespace

#define LS_DEF(P, T)                                                                                                   \
  cublasStatus_t cublas##P##gemv(cublasHandle_t, cublasOperation_t op, int m, int n, const T* a, const T* A, int lda,  \
                                 const T* x, int ix, const T* b, T* y, int iy) { gemv<T>(op, m, n, *a, A, lda, x, ix, *b, y, iy); return CUBLAS_STATUS_SUCCESS; } \
  cublasStatus_t cublas##P##dot(cublasHandle_t, int n, const T* x, int ix, const T* y, int iy, T* r) { dotp<T>(n, x, ix, y, iy, r); return CUBLAS_STATUS_SUCCESS; } \
  cublasStatus_t cublas##P##axpy(cublasHandle_t, int n, const T* a, const T* x, int ix, T* y, int iy) { axpy<T>(n, *a, x, ix, y, iy); return CUBLAS_STATUS_SUCCESS; } \
  cublasStatus_t cublas##P##scal(cublasHandle_t, int n, const T* a, T* x, int ix) { scal<T>(n, *a, x, ix); return CUBLAS_STATUS_SUCCESS; } \
  cublasStatus_t cublas##P##copy(cublasHandle_t, int n, const T* x, int ix, T* y, int iy) { cpy<T>(n, x, ix, y, iy); return CUBLAS_STATUS_SUCCESS; } \
  cublasStatus_t cublas##P##dgmm(cublasHandle_t, cublasSideMode_t s, int m, int n, const T* A, int lda, const T* x, int ix, T* C, int ldc) { dgmm<T>(s, m, n, A, lda, x, ix, C, ldc); return CUBLAS_STATUS_SUCCESS; }
LS_DEF(S, float)
LS_DEF(D, double)
