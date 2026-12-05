// Build a CSR matrix from 7-point stencil coefficients on a structured 3-D grid.
//
// Unknown (i, j, k) with 0 <= i < nx, 0 <= j < ny, 0 <= k < nz has index
//     idx = i + nx * (j + ny * k)          (x fastest, z slowest)
// and its equation is
//     center*u(i,j,k) + xm*u(i-1,j,k) + xp*u(i+1,j,k)
//                     + ym*u(i,j-1,k) + yp*u(i,j+1,k)
//                     + zm*u(i,j,k-1) + zp*u(i,j,k+1) = rhs
// Each coefficient argument is an array of nx*ny*nz values (one per unknown),
// or nullptr for "all zero". Coefficients that refer to a neighbour outside the
// grid are ignored (Dirichlet-type truncation: move such terms to the rhs yourself).
//
// Columns within each row come out sorted ascending.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "linsolve/linsolve.hpp"

namespace linsolve {

// Owning CSR storage; view() gives the non-owning CsrMatrix the solvers take.
template <class T>
struct CsrStorage {
    int n = 0;
    std::vector<int> row_ptr, col_idx;
    std::vector<T> values;

    CsrMatrix<T> view() const {
        CsrMatrix<T> m;
        m.n = n;
        m.row_ptr = row_ptr.data();
        m.col_idx = col_idx.data();
        m.values = values.data();
        return m;
    }
};

template <class T>
CsrStorage<T> build_stencil7_csr(int nx, int ny, int nz, const T* center, const T* xm, const T* xp,
                                 const T* ym, const T* yp, const T* zm, const T* zp) {
    if (nx <= 0 || ny <= 0 || nz <= 0) throw std::invalid_argument("build_stencil7_csr: grid dimensions must be positive");
    const long long total = 1LL * nx * ny * nz;
    if (total > 2000000000LL / 7) throw std::invalid_argument("build_stencil7_csr: grid too large for 32-bit CSR indices");

    CsrStorage<T> A;
    A.n = static_cast<int>(total);
    A.row_ptr.reserve(static_cast<size_t>(total) + 1);
    A.col_idx.reserve(static_cast<size_t>(total) * 7);
    A.values.reserve(static_cast<size_t>(total) * 7);
    A.row_ptr.push_back(0);

    const int sx = 1, sy = nx, sz = nx * ny;
    auto push = [&](const T* coef, int idx, int col) {
        if (!coef) return;
        A.col_idx.push_back(col);
        A.values.push_back(coef[idx]);
    };
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int idx = i + nx * (j + ny * k);
                if (k > 0)      push(zm, idx, idx - sz);   // ascending column order
                if (j > 0)      push(ym, idx, idx - sy);
                if (i > 0)      push(xm, idx, idx - sx);
                push(center, idx, idx);
                if (i + 1 < nx) push(xp, idx, idx + sx);
                if (j + 1 < ny) push(yp, idx, idx + sy);
                if (k + 1 < nz) push(zp, idx, idx + sz);
                A.row_ptr.push_back(static_cast<int>(A.col_idx.size()));
            }
    return A;
}

}  // namespace linsolve
