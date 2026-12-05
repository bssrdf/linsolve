cmake_minimum_required(VERSION 3.18)
project(linsolve VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(LINSOLVE_BUILD_TESTS     "Build tests"    ON)
option(LINSOLVE_BUILD_EXAMPLES  "Build examples" ON)
option(LINSOLVE_USE_OPENMP      "Use OpenMP in the CPU backend if available" ON)
option(LINSOLVE_CUDA_SHIM_TESTS "Also build a test that runs the CUDA backend source on the CPU against a shim of cudart/cuBLAS (no GPU or nvcc needed)" OFF)
set(LINSOLVE_ENABLE_CUDA  AUTO CACHE STRING "Build the CUDA backend (AUTO, ON, OFF); needs nvcc + cuBLAS")
set(LINSOLVE_ENABLE_METAL AUTO CACHE STRING "Build the Metal backend (AUTO, ON, OFF)")
set_property(CACHE LINSOLVE_ENABLE_CUDA  PROPERTY STRINGS AUTO ON OFF)
set_property(CACHE LINSOLVE_ENABLE_METAL PROPERTY STRINGS AUTO ON OFF)

# ---- decide which backends to build ---------------------------------------
set(_want_cuda OFF)
if(NOT LINSOLVE_ENABLE_CUDA STREQUAL "OFF")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
      set(_want_cuda ON)
    endif()
  endif()
  if(LINSOLVE_ENABLE_CUDA STREQUAL "ON" AND NOT _want_cuda)
    message(FATAL_ERROR "LINSOLVE_ENABLE_CUDA=ON but nvcc or the CUDA Toolkit (cuBLAS) was not found")
  endif()
endif()
if(_want_cuda)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_VERSION VERSION_LESS 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
endif()

set(_want_metal OFF)
if(LINSOLVE_ENABLE_METAL STREQUAL "ON" AND NOT APPLE)
  message(FATAL_ERROR "LINSOLVE_ENABLE_METAL=ON requires macOS")
elseif(APPLE AND NOT LINSOLVE_ENABLE_METAL STREQUAL "OFF")
  enable_language(OBJCXX)
  set(_want_metal ON)
endif()

# ---- library ---------------------------------------------------------------
add_library(linsolve
  src/linsolve.cpp
  src/cpu_backend.cpp)
add_library(linsolve::linsolve ALIAS linsolve)

target_include_directories(linsolve
  PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:include>
  PRIVATE src)

if(LINSOLVE_USE_OPENMP)
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(linsolve PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

if(_want_cuda)
  target_sources(linsolve PRIVATE src/cuda_backend.cu)
  target_compile_definitions(linsolve PRIVATE LINSOLVE_HAS_CUDA)
  target_link_libraries(linsolve PRIVATE CUDA::cudart CUDA::cublas)
endif()

if(_want_metal)
  target_sources(linsolve PRIVATE src/metal_backend.mm)
  set_source_files_properties(src/metal_backend.mm PROPERTIES
    LANGUAGE OBJCXX COMPILE_OPTIONS "-fobjc-arc")
  target_compile_definitions(linsolve PRIVATE LINSOLVE_HAS_METAL)
  target_link_libraries(linsolve PRIVATE "-framework Metal" "-framework Foundation")
endif()

message(STATUS "linsolve backends:")
message(STATUS "  CPU backend:   enabled")
if(_want_cuda)
  message(STATUS "  CUDA backend:  enabled")
else()
  message(STATUS "  CUDA backend:  disabled (no nvcc / CUDA Toolkit found, or turned off)")
endif()
if(_want_metal)
  message(STATUS "  Metal backend: enabled")
else()
  message(STATUS "  Metal backend: disabled")
endif()

# ---- tests / examples ------------------------------------------------------
if(LINSOLVE_BUILD_TESTS)
  enable_testing()
  add_executable(linsolve_tests tests/test_solvers.cpp)
  target_link_libraries(linsolve_tests PRIVATE linsolve)
  target_include_directories(linsolve_tests PRIVATE src)   # tests exercise detail::compute_coloring directly
  add_test(NAME linsolve_tests COMMAND linsolve_tests)
endif()

# Compiles the real src/cuda_backend.cu as plain C++ against a CPU implementation
# of the cudart / cuBLAS calls it makes, with kernel launches emulated thread by
# thread. Validates kernel logic and layout without a GPU.
if(LINSOLVE_BUILD_TESTS AND LINSOLVE_CUDA_SHIM_TESTS)
  configure_file(src/cuda_backend.cu ${CMAKE_CURRENT_BINARY_DIR}/cuda_backend_shim.cpp COPYONLY)
  add_executable(linsolve_tests_cuda_shim
    tests/test_solvers.cpp
    tests/cuda_shim/cuda_cpu_shim.cpp
    src/linsolve.cpp src/cpu_backend.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/cuda_backend_shim.cpp)
  target_include_directories(linsolve_tests_cuda_shim PRIVATE
    tests/cuda_shim/include include src)
  target_compile_definitions(linsolve_tests_cuda_shim PRIVATE LINSOLVE_HAS_CUDA LINSOLVE_CUDA_SHIM)
  if(LINSOLVE_USE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(linsolve_tests_cuda_shim PRIVATE OpenMP::OpenMP_CXX)
  endif()
  add_test(NAME linsolve_tests_cuda_shim COMMAND linsolve_tests_cuda_shim)
endif()

if(LINSOLVE_BUILD_EXAMPLES)
  add_executable(linsolve_demo examples/demo.cpp)
  target_link_libraries(linsolve_demo PRIVATE linsolve)
endif()

# ---- install ---------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS linsolve ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
                         LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
