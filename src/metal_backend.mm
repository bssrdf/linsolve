// Metal backend (Apple silicon): Jacobi, multicolor Gauss-Seidel, CG and BiCGSTAB
// on CSR matrices, float32 only (Metal has no double precision).
//
// The matrix and all work vectors live in shared (unified-memory) MTLBuffers.
// Kernel launches are batched into one command buffer on a serial compute
// encoder; the batch is committed and waited on only when the host needs a
// number back (a dot product) or touches a buffer (load/store/zero).
//
// Gauss-Seidel: rows are grouped by color on the host. Rows of one color are not
// coupled, so one dispatch updates a whole color in parallel; dispatches on a
// serial encoder execute in order, which gives the color-to-color dependency.
//
// The shader source is compiled at runtime, so no Metal toolchain step is
// needed in the build.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend_factories.hpp"
#include "iterative.hpp"

namespace linsolve::detail {
namespace {

constexpr NSUInteger kDotThreads = 256;  // must match the shader

static const char* kShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// y = A x (mode 0)  or  y = b - A x (mode 1).  One thread per row.
kernel void spmv(device const int*   rp [[buffer(0)]],
                 device const int*   ci [[buffer(1)]],
                 device const float* v  [[buffer(2)]],
                 device const float* x  [[buffer(3)]],
                 device const float* b  [[buffer(4)]],
                 device float*       y  [[buffer(5)]],
                 constant uint& n       [[buffer(6)]],
                 constant uint& mode    [[buffer(7)]],
                 uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float s = 0.0f;
    for (int k = rp[i]; k < rp[i + 1]; ++k) s += v[k] * x[ci[k]];
    y[i] = (mode == 1) ? (b[i] - s) : s;
}

// Gauss-Seidel update of the `count` rows listed in `rows` (all of one color; the
// buffer is bound at the color's offset): x_i = (b_i - sum_{j != i} a_ij x_j) / a_ii.
kernel void gs_color(device const int*   rows [[buffer(0)]],
                     device const int*   rp   [[buffer(1)]],
                     device const int*   ci   [[buffer(2)]],
                     device const float* v    [[buffer(3)]],
                     device const float* invD [[buffer(4)]],
                     device const float* b    [[buffer(5)]],
                     device float*       x    [[buffer(6)]],
                     constant uint& count     [[buffer(7)]],
                     uint t [[thread_position_in_grid]])
{
    if (t >= count) return;
    int i = rows[t];
    float s = b[i];
    for (int k = rp[i]; k < rp[i + 1]; ++k) {
        int j = ci[k];
        if (j != i) s -= v[k] * x[j];
    }
    x[i] = s * invD[i];
}

// out[0] = sum_i a[i] * b[i]   (single threadgroup, strided loop + tree reduction)
kernel void dot_reduce(device const float* a   [[buffer(0)]],
                       device const float* b   [[buffer(1)]],
                       device float*       out [[buffer(2)]],
                       constant uint&      n   [[buffer(3)]],
                       uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[256];
    float s = 0.0f;
    for (uint i = tid; i < n; i += 256) s += a[i] * b[i];
    sh[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[0] = sh[0];
}

kernel void axpy(device const float* x [[buffer(0)]],      // y += alpha * x
                 device float*       y [[buffer(1)]],
                 constant float& alpha [[buffer(2)]],
                 uint i [[thread_position_in_grid]])
{
    y[i] += alpha * x[i];
}

kernel void xpay(device const float* x [[buffer(0)]],      // y = x + beta * y
                 device float*       y [[buffer(1)]],
                 constant float& beta [[buffer(2)]],
                 uint i [[thread_position_in_grid]])
{
    y[i] = x[i] + beta * y[i];
}

kernel void vcopy(device const float* src [[buffer(0)]],
                  device float*       dst [[buffer(1)]],
                  uint i [[thread_position_in_grid]])
{
    dst[i] = src[i];
}

kernel void jacobi_update(device float*       x    [[buffer(0)]],   // x += invD * r
                          device const float* r    [[buffer(1)]],
                          device const float* invD [[buffer(2)]],
                          uint i [[thread_position_in_grid]])
{
    x[i] += invD[i] * r[i];
}
)MSL";

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> spmv = nil, gs = nil, dot = nil, axpy = nil, xpay = nil, vcopy = nil, jupdate = nil;
};

class MetalOps {
public:
    MetalOps(MetalContext& c, const SparseSystem<float>& s, int nvec)
        : ctx_(&c), n_(s.A.n), color_ptr_(s.coloring.color_ptr) {
        const int nnz = s.A.row_ptr[s.A.n];
        bufRp_ = make_buffer(s.A.row_ptr, sizeof(int) * (static_cast<size_t>(n_) + 1));
        bufCi_ = make_buffer(s.A.col_idx, sizeof(int) * static_cast<size_t>(nnz));
        bufVal_ = make_buffer(s.A.values, sizeof(float) * static_cast<size_t>(nnz));
        bufInvD_ = make_buffer(s.inv_diag.data(), sizeof(float) * s.inv_diag.size());
        bufRows_ = make_buffer(s.coloring.rows.data(), sizeof(int) * s.coloring.rows.size());
        for (int i = 0; i < nvec; ++i) vec_.push_back(make_buffer(nullptr, sizeof(float) * static_cast<size_t>(n_)));
        scalar_ = make_buffer(nullptr, sizeof(float));
    }

    ~MetalOps() {
        if (enc_) [enc_ endEncoding];  // an open encoder must be ended before release
    }

    // ---- host <-> device (buffers are shared; wait for pending GPU work first)
    void load(Slot s, const float* h) { flush(); std::memcpy([vec_[s] contents], h, sizeof(float) * n_); }
    void store(Slot s, float* h) { flush(); std::memcpy(h, [vec_[s] contents], sizeof(float) * n_); }
    void zero(Slot s) { flush(); std::memset([vec_[s] contents], 0, sizeof(float) * n_); }

    // ---- device operations (queued, not waited on)
    void copy(Slot dst, Slot src) {
        auto e = encoder();
        [e setComputePipelineState:ctx_->vcopy];
        [e setBuffer:vec_[src] offset:0 atIndex:0];
        [e setBuffer:vec_[dst] offset:0 atIndex:1];
        dispatch_1d(e, ctx_->vcopy, n_);
    }

    void matvec(Slot y, Slot x) { spmv(y, x, x, 0); }
    void residual(Slot r, Slot x, Slot b) { spmv(r, x, b, 1); }

    void axpy(double alpha, Slot x, Slot y) { axpy_like(ctx_->axpy, static_cast<float>(alpha), x, y); }
    void xpay(double beta, Slot x, Slot y) { axpy_like(ctx_->xpay, static_cast<float>(beta), x, y); }

    void jacobi_update(Slot x, Slot r) {
        auto e = encoder();
        [e setComputePipelineState:ctx_->jupdate];
        [e setBuffer:vec_[x] offset:0 atIndex:0];
        [e setBuffer:vec_[r] offset:0 atIndex:1];
        [e setBuffer:bufInvD_ offset:0 atIndex:2];
        dispatch_1d(e, ctx_->jupdate, n_);
    }

    // One sweep: colors in order, all rows of a color in parallel.
    void gs_sweep(Slot x, Slot b) {
        auto e = encoder();
        [e setComputePipelineState:ctx_->gs];
        for (size_t c = 0; c + 1 < color_ptr_.size(); ++c) {
            const int begin = color_ptr_[c];
            const uint32_t count = static_cast<uint32_t>(color_ptr_[c + 1] - begin);
            if (count == 0) continue;
            [e setBuffer:bufRows_ offset:sizeof(int) * static_cast<NSUInteger>(begin) atIndex:0];
            [e setBuffer:bufRp_ offset:0 atIndex:1];
            [e setBuffer:bufCi_ offset:0 atIndex:2];
            [e setBuffer:bufVal_ offset:0 atIndex:3];
            [e setBuffer:bufInvD_ offset:0 atIndex:4];
            [e setBuffer:vec_[b] offset:0 atIndex:5];
            [e setBuffer:vec_[x] offset:0 atIndex:6];
            [e setBytes:&count length:sizeof(count) atIndex:7];
            dispatch_1d(e, ctx_->gs, count);
        }
    }

    // Dot product: runs the reduction, then waits for the whole queued batch.
    double dot(Slot a, Slot b) {
        auto e = encoder();
        const uint32_t n32 = static_cast<uint32_t>(n_);
        [e setComputePipelineState:ctx_->dot];
        [e setBuffer:vec_[a] offset:0 atIndex:0];
        [e setBuffer:vec_[b] offset:0 atIndex:1];
        [e setBuffer:scalar_ offset:0 atIndex:2];
        [e setBytes:&n32 length:sizeof(n32) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kDotThreads, 1, 1)];
        flush();
        return static_cast<double>(*static_cast<const float*>([scalar_ contents]));
    }

private:
    id<MTLBuffer> make_buffer(const void* data, size_t bytes) {
        const size_t len = std::max<size_t>(bytes, sizeof(float));  // Metal rejects zero-length buffers
        if (len > [ctx_->device maxBufferLength]) throw std::runtime_error("data too large for a single Metal buffer");
        id<MTLBuffer> b = (data && bytes)
            ? [ctx_->device newBufferWithBytes:data length:len options:MTLResourceStorageModeShared]
            : [ctx_->device newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal buffer allocation failed");
        return b;
    }

    id<MTLComputeCommandEncoder> encoder() {
        if (!enc_) {
            cmd_ = [ctx_->queue commandBuffer];
            enc_ = [cmd_ computeCommandEncoder];
        }
        return enc_;
    }

    void flush() {
        if (!enc_) return;
        [enc_ endEncoding];
        id<MTLCommandBuffer> cmd = cmd_;
        enc_ = nil;
        cmd_ = nil;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status == MTLCommandBufferStatusError) {
            std::string msg = "Metal command buffer failed";
            if (cmd.error) msg += std::string(": ") + [[cmd.error localizedDescription] UTF8String];
            throw std::runtime_error(msg);
        }
    }

    void spmv(Slot y, Slot x, Slot b, uint32_t mode) {
        auto e = encoder();
        const uint32_t n32 = static_cast<uint32_t>(n_);
        [e setComputePipelineState:ctx_->spmv];
        [e setBuffer:bufRp_ offset:0 atIndex:0];
        [e setBuffer:bufCi_ offset:0 atIndex:1];
        [e setBuffer:bufVal_ offset:0 atIndex:2];
        [e setBuffer:vec_[x] offset:0 atIndex:3];
        [e setBuffer:vec_[b] offset:0 atIndex:4];  // ignored when mode == 0
        [e setBuffer:vec_[y] offset:0 atIndex:5];
        [e setBytes:&n32 length:sizeof(n32) atIndex:6];
        [e setBytes:&mode length:sizeof(mode) atIndex:7];
        dispatch_1d(e, ctx_->spmv, n_);
    }

    void axpy_like(id<MTLComputePipelineState> ps, float scalar, Slot x, Slot y) {
        auto e = encoder();
        [e setComputePipelineState:ps];
        [e setBuffer:vec_[x] offset:0 atIndex:0];
        [e setBuffer:vec_[y] offset:0 atIndex:1];
        [e setBytes:&scalar length:sizeof(scalar) atIndex:2];
        dispatch_1d(e, ps, n_);
    }

    static void dispatch_1d(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> ps, NSUInteger count) {
        const NSUInteger tg = std::min<NSUInteger>(ps.maxTotalThreadsPerThreadgroup, 256);
        [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    MetalContext* ctx_;
    int n_;
    std::vector<int> color_ptr_;
    id<MTLBuffer> bufRp_ = nil, bufCi_ = nil, bufVal_ = nil, bufInvD_ = nil, bufRows_ = nil, scalar_ = nil;
    std::vector<id<MTLBuffer>> vec_;
    id<MTLCommandBuffer> cmd_ = nil;
    id<MTLComputeCommandEncoder> enc_ = nil;
};

class MetalBackend final : public Backend {
public:
    MetalBackend() {
        @autoreleasepool {
            ctx_.device = MTLCreateSystemDefaultDevice();
            if (!ctx_.device) throw std::runtime_error("no Metal device found");
            ctx_.queue = [ctx_.device newCommandQueue];
            if (!ctx_.queue) throw std::runtime_error("failed to create Metal command queue");

            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kShaderSource];
            id<MTLLibrary> lib = [ctx_.device newLibraryWithSource:src options:nil error:&err];
            if (!lib)
                throw std::runtime_error(std::string("Metal shader compilation failed: ") +
                                         [[err localizedDescription] UTF8String]);

            ctx_.spmv = pipeline(lib, @"spmv");
            ctx_.gs = pipeline(lib, @"gs_color");
            ctx_.dot = pipeline(lib, @"dot_reduce");
            ctx_.axpy = pipeline(lib, @"axpy");
            ctx_.xpay = pipeline(lib, @"xpay");
            ctx_.vcopy = pipeline(lib, @"vcopy");
            ctx_.jupdate = pipeline(lib, @"jacobi_update");

            if (ctx_.dot.maxTotalThreadsPerThreadgroup < kDotThreads)
                throw std::runtime_error("device cannot run 256-thread threadgroups");

            name_ = std::string("Metal (sparse CSR, float32) on ") + [[ctx_.device name] UTF8String];
        }
    }

    BackendType type() const override { return BackendType::Metal; }
    std::string name() const override { return name_; }
    bool supports(Method) const override { return true; }
    bool supports_double() const override { return false; }

protected:
    Status solve_f64(const CsrMatrix<double>&, const double*, double*, const SolveOptions&, SolveInfo&) override {
        return fail(Status::Unsupported, "Metal has no double precision");  // Backend::solve rejects this first
    }

    Status solve_f32(const CsrMatrix<float>& A, const float* b, float* x, const SolveOptions& o,
                     SolveInfo& info) override {
        @autoreleasepool {
            try {
                SparseSystem<float> sys;
                std::string err;
                Status s = prepare(A, o, sys, err);
                if (s != Status::Ok) return fail(s, err);
                MetalOps ops(ctx_, sys, num_vectors(o.method));
                s = drive<float>(ops, o, A.n, sys.anorm, b, x, info, err);
                return s == Status::Ok ? ok() : fail(s, err);
            } catch (const std::exception& e) {
                return fail(Status::BackendError, e.what());
            }
        }
    }

private:
    id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString* fname) {
        id<MTLFunction> fn = [lib newFunctionWithName:fname];
        if (!fn) throw std::runtime_error(std::string("missing Metal function ") + [fname UTF8String]);
        NSError* err = nil;
        id<MTLComputePipelineState> ps = [ctx_.device newComputePipelineStateWithFunction:fn error:&err];
        if (!ps) throw std::runtime_error(std::string("pipeline creation failed for ") + [fname UTF8String]);
        return ps;
    }

    MetalContext ctx_;
    std::string name_;
};

}  // namespace

std::unique_ptr<Backend> make_metal_backend() {
    try {
        return std::make_unique<MetalBackend>();
    } catch (...) {
        return nullptr;
    }
}

}  // namespace linsolve::detail
