#pragma once

#include <memory>

#include "linsolve/linsolve.hpp"

namespace linsolve::detail {

// Each factory returns nullptr if the backend is not compiled in or no usable
// device exists at runtime.
std::unique_ptr<Backend> make_cpu_backend();
std::unique_ptr<Backend> make_cuda_backend();
std::unique_ptr<Backend> make_metal_backend();

}  // namespace linsolve::detail
