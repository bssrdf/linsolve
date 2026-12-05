// CPU stand-in for the subset of cuBLAS used by linsolve's CUDA backend.
// Implements the documented COLUMN-MAJOR semantics, so layout mistakes in the
// backend (e.g. a wrong transpose flag) show up as test failures.
#pragma once
#include <cuda_runtime.h>
typedef struct cublasContext* cublasHandle_t;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cublasSideMode_t { CUBLAS_SIDE_LEFT = 0, CUBLAS_SIDE_RIGHT = 1 };
cublasStatus_t cublasCreate(cublasHandle_t*);
cublasStatus_t cublasDestroy(cublasHandle_t);
#define LS_DECL(P, T)                                                                                           \
  cublasStatus_t cublas##P##gemv(cublasHandle_t, cublasOperation_t, int m, int n, const T* alpha, const T* A,   \
                                 int lda, const T* x, int incx, const T* beta, T* y, int incy);                 \
  cublasStatus_t cublas##P##dot(cublasHandle_t, int n, const T* x, int incx, const T* y, int incy, T* result);  \
  cublasStatus_t cublas##P##axpy(cublasHandle_t, int n, const T* alpha, const T* x, int incx, T* y, int incy); \
  cublasStatus_t cublas##P##scal(cublasHandle_t, int n, const T* alpha, T* x, int incx);                        \
  cublasStatus_t cublas##P##copy(cublasHandle_t, int n, const T* x, int incx, T* y, int incy);                  \
  cublasStatus_t cublas##P##dgmm(cublasHandle_t, cublasSideMode_t, int m, int n, const T* A, int lda,           \
                                 const T* x, int incx, T* C, int ldc);
LS_DECL(S, float)
LS_DECL(D, double)
#undef LS_DECL
