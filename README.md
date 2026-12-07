# linsolve

Sparse linear system solver (`A x = b`) in C++17 using **iterative methods**, with swappable
hardware backends. Built for matrices from PDE discretisations: 7-point stencils on 3-D grids
(diffusion, advection-diffusion / transport), though any CSR sparsity pattern works.

| Method | Matrix | Notes |
|--------|--------|-------|
| `ConjugateGradient` | symmetric positive definite (pure diffusion) | fastest on SPD systems |
| `BiCGSTAB` | general, incl. **nonsymmetric** (advection) | the Krylov choice for transport problems |
| `Jacobi` | nonzero diagonal; converges e.g. if (irreducibly) diagonally dominant | fully parallel, slow |
| `GaussSeidel` | same as Jacobi | **multicolor** ordering: ~2x fewer iterations than Jacobi, parallel on every backend |

| Backend | Hardware | Methods | Precision |
|---------|----------|---------|-----------|
| `cpu`   | any (OpenMP) | all four | float, double |
| `cuda`  | NVIDIA GPUs | all four | float, double |
| `metal` | Apple silicon | all four | float only |

Transport matrices with upwinded advection are nonsymmetric, so **use BiCGSTAB (or Jacobi/GS),
not CG**, for them. CG applied to a nonsymmetric matrix is outside its contract; it will not
report false success, but it will not converge either.

## Build & test

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/linsolve_demo 64 auto auto double 5     # N, backend, method, precision, advection
./build/linsolve_demo 128 auto gs float 0 backward 1e-6   # ..., criterion (relative|backward), tolerance
```

CMake options (`AUTO` = build it if the toolchain is found):

```
-DLINSOLVE_ENABLE_CUDA=ON|OFF|AUTO      # needs nvcc + CUDA Toolkit (cudart, cuBLAS)
-DLINSOLVE_ENABLE_METAL=ON|OFF|AUTO     # macOS only
-DLINSOLVE_USE_OPENMP=ON|OFF
-DLINSOLVE_CUDA_SHIM_TESTS=ON           # also run the real CUDA source on the CPU (no GPU / nvcc needed)
```

## Usage

```cpp
#include <linsolve/linsolve.hpp>
#include <linsolve/stencil.hpp>
using namespace linsolve;

// 1) Build the matrix. From 7-point stencil coefficient arrays (one value per unknown;
//    index = i + nx*(j + ny*k)):
auto A = build_stencil7_csr<double>(nx, ny, nz, center, xm, xp, ym, yp, zm, zp);
//    ...or pass your own CSR arrays via CsrMatrix<double>{n, row_ptr, col_idx, values}.

// 2) Solve.
Solver solver;                                   // best available: CUDA -> Metal -> CPU
std::vector<double> b(A.n), x(A.n);
SolveOptions opts;
opts.method    = Method::BiCGSTAB;               // default is ConjugateGradient
opts.tolerance = 1e-8;                           // ||b-Ax|| <= tol * ||b||   (0 = auto: 1e-10 double, 1e-4 float)
SolveInfo info;                                  // iterations, relative_residual, backward_error, stagnated

Status s = solver.solve(A.view(), b.data(), x.data(), opts, &info);
if (s == Status::Breakdown)    { /* CG: not SPD; BiCGSTAB: breakdown; Jacobi/GS: zero diagonal */ }
if (s == Status::NotConverged) { /* x holds the last iterate */ }
```

* Options: `max_iterations` (0 = auto; **set it explicitly if you are unsure the method suits your matrix**),
  `use_initial_guess` (read `x` as the starting point, e.g. the previous time step).
* The float default tolerance is 1e-4. A float solution cannot have a smaller relative residual than
  roughly `eps * ||A|| ||x|| / ||b||`; on the demo problem (`b = 1`) that is ~1e-5 from 96^3 up
  (the exact solution rounded to float has 1.13e-5 at 128^3), so 1e-5 would fail at random there.
* `criterion = StopCriterion::BackwardError` stops on the normwise backward error
  `||b-Ax|| <= tol * (||A|| ||x|| + ||b||)` instead of `||b-Ax|| <= tol * ||b||`: "x exactly solves a
  system within a relative `tol` of the given one". It stays attainable in float on any grid
  size, but is much looser at the same `tol` when the solution is large (on the 128^3 demo
  problem, backward error 1e-6 is a relative residual of ~8e-4), so pick `tol` for it
  (e.g. 1e-6 float, 1e-14 double). Costs one extra dot product per iteration.
* `stagnation_window` (default 1000; 0 disables): a solve whose true residual stops improving
  ends early with `NotConverged`, `info.stagnated = true` and a message saying so, instead of
  running to `max_iterations`. This is what a tolerance below the floating-point accuracy limit
  of the problem looks like. `info.backward_error` is reported for either criterion.
* CSR: 32-bit indices, columns need not be sorted, duplicate entries are summed.
* `Solver(BackendType::CPU)` etc. pins a backend; `LINSOLVE_BACKEND=cpu|cuda|metal` overrides `Auto`.
* `Solver` falls back to CPU for double precision on Metal; `solver.last_backend_used()` tells you where it ran.
* `create_backend(type)` gives direct access to a `Backend` with no fallback.
* `x` and `b` must not alias.

## Design

**Multicolor Gauss-Seidel.** Plain Gauss-Seidel is sequential: each unknown uses values updated
a moment earlier. For sparse matrices the coupling graph is sparse, so rows are greedily
colored such that no two coupled rows share a color (the graph of `A + A^T` is used, so
nonsymmetric patterns are safe). A sweep then goes color by color, updating all rows of a color
in parallel. A 7-point stencil on a grid gives **2 colors (red-black)**; a 27-point stencil
8. The iteration is exactly Gauss-Seidel in a color-major ordering, with the same convergence
theory; on the Poisson problem it needs about half of Jacobi's iterations. All backends use the
same ordering, so they produce the same iterates (up to floating-point summation order).

**Double accumulation for float data (CPU and CUDA).** The Gauss-Seidel update
`x_i = (b_i - sum a_ij x_j) / a_ii`, the residual `b - Ax` and dot products are accumulated in
double even when the data is float. Both subtract nearly equal quantities: on a diffusion
problem the neighbour sum is ~6|x| while `b_i` is O(1), so a float sum loses accuracy in
proportion to |x|. Float32 Gauss-Seidel on a 64^3 grid with `b = 1` used to stall at a relative
residual of 1.26e-5, above a 1e-5 tolerance, and float residual norms could under-report and
claim false convergence. The kernels are memory bound, so on an RTX 4090 (FP64 at 1/64 rate)
this costs a few percent at most. Storage stays float, so there is still a float accuracy
floor (roughly `eps * ||A|| ||x|| / ||b||`); very large or badly scaled problems need double.
Metal has no double precision and keeps float accumulation.

**One algorithm, three backends.** All control flow lives once in `src/iterative.hpp`:
convergence tests, CG/BiCGSTAB restarts, breakdown and divergence detection, `b = 0`. A backend
only provides a small "Ops" engine (SpMV, residual, dot, axpy, color update, ...). On the GPUs
the matrix and vectors stay resident for the whole solve; only dot-product scalars come back.

**Robustness.**
* The stopping test is always on the **true** residual `b - Ax`. CG's and BiCGSTAB's recursively
  updated residuals drift in finite precision, so when they claim convergence the true residual
  is recomputed and the method restarts if they disagree. A solve that cannot reach the
  requested tolerance reports `NotConverged` rather than `Ok`.
* Stagnation detection: Jacobi / GS stop when the best true residual has not improved by 0.1%
  within `stagnation_window` iterations; CG / BiCGSTAB stop after 5 consecutive restarts (true
  residual failed to confirm the recursive one) without such an improvement. An unreachable
  tolerance therefore costs ~1000 extra iterations, not 100000.
* Non-finite residuals are reported as divergence; breakdowns (`p^T A p <= 0` in CG, vanishing
  `rho`/`omega` in BiCGSTAB, zero diagonal in Jacobi/GS) are reported as `Status::Breakdown`.

## Tests

`tests/test_solvers.cpp` runs every test on every available backend, for every method and for
float and double. Results are verified independently of the library (residual and forward error
recomputed in double from the CSR data). Coverage:

* 3-D Poisson (SPD) on cubic and non-cubic grids; upwinded **advection-diffusion** with positive,
  negative and mixed velocities (nonsymmetric); random irregular sparse matrices (variable row
  lengths, unsorted columns; symmetric and nonsymmetric), n = 1 ... 2500
* CG finite termination; iteration ranking CG < Gauss-Seidel < Jacobi, and GS ~ half of Jacobi
* **multicolor ordering**: 2 colors for 7-point grids of any shape, valid colorings for 27-point
  stencils, random nonsymmetric patterns, one-sided and diagonal patterns
* **cross-backend check**: iterates of every GPU backend must match the CPU reference
* stencil builder (output equals hand-assembled matrix, nnz count, sorted columns, nullptr coefficients)
* duplicate entries summed, zero / missing diagonal, divergence, CG on indefinite and BiCGSTAB on
  the same system, skew-symmetric breakdown for all methods, BiCGSTAB on a zero-diagonal system
* initial guess, tolerance, `max_iterations`, `b = 0`, n = 1, empty matrix (nnz = 0), backend reuse
* "never claims false convergence" at near-machine-precision tolerances; CG on a nonsymmetric matrix
* row-scaling invariance of Jacobi / GS (iterates identical for `S A x = S b`)
* float32 Gauss-Seidel on a 64^3 grid with `b = 1` reaches a 1e-5 tolerance (true residual,
  no slack); this fails with float accumulation
* backward-error criterion for every method (reported and recomputed backward error, never more
  iterations than the relative criterion), float 48^3 where only the backward error can reach
  1e-6; stagnation on unreachable tolerances, `stagnation_window = 0` running to `max_iterations`,
  and no false stagnation on steady linear convergence with a 20-iteration window
* invalid CSR (bad `row_ptr`, out-of-range columns, null arrays), NaN right-hand side, aliasing

The suite was mutation-checked: deliberately broken variants (wrong coloring, coloring that
ignores the transpose pattern, wrong SpMV index, Gauss-Seidel including the diagonal or skipping a
color, duplicates not summed, BiCGSTAB with flipped omega / missing update / missing true-residual
confirmation, wrong stencil column order, ...) are all detected.

## Verification status (please read)

* **CPU backend**: built and tested directly (OpenMP and single-threaded).
* **CUDA backend**: the real `src/cuda_backend.cu` was compiled as plain C++ against a CPU shim
  (`tests/cuda_shim`) that implements the cudart/cuBLAS calls it uses, with each kernel launch
  emulated thread by thread. This validates the kernel logic, the index handling and the
  colored sweep, and the cross-backend test confirms it follows the CPU iterates. It has also
  been compiled with nvcc (CUDA 12.4) and the full suite passes on an RTX 4090.
* **Metal backend**: written and reviewed, **not compiled or run** (no Apple toolchain was
  available). Run the test suite on an Apple-silicon Mac first; if the shader fails to compile,
  the backend reports as unavailable and `Auto` falls through to CPU.

## Limitations

* No preconditioning yet. For large grids CG/BiCGSTAB iteration counts grow with the grid size
  (~N for an N^3 grid); a multigrid or ILU preconditioner is the natural next step.
* GPU backends upload the matrix on every `solve()` call; for time-stepping with a fixed matrix a
  persistent "factor once, solve many" interface would avoid that.
* The GPU SpMV is one thread per row, which suits 7-point stencils; wider or highly irregular
  rows would benefit from a warp-per-row kernel or cuSPARSE.
* Metal's dot product uses a single threadgroup: simple and correct, but not peak bandwidth.
* 32-bit CSR indices (nnz < 2^31).
