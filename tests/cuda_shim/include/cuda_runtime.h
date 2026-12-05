// CPU stand-in for the subset of the CUDA runtime API used by linsolve's
// CUDA backend. For testing the backend's logic without a GPU only.
#pragma once
#include <cstddef>
enum cudaError_t { cudaSuccess = 0, cudaErrorShim = 1 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
struct cudaDeviceProp { char name[256]; };
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetLastError();

// Kernel-side vocabulary. The backend's kernels are plain C++ functions here;
// LS_LAUNCH (in cuda_backend.cu) runs them once per emulated thread after
// setting these index variables.
#define __global__
struct ls_dim3 { unsigned x = 0, y = 0, z = 0; };
extern ls_dim3 blockIdx, blockDim, threadIdx;
cudaError_t cudaMalloc(void** p, size_t bytes);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* p, int value, size_t bytes);
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
