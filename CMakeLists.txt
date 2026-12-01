cmake_minimum_required(VERSION 3.18)
project(sciddica_ss3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

option(SCIDDICA_PGO_GENERATE "PGO generate phase" OFF)
option(SCIDDICA_PGO_USE "PGO use phase" OFF)
set(SCIDDICA_BUILD_CUDA "AUTO" CACHE STRING "Build CUDA backend: AUTO, ON, OFF")
set_property(CACHE SCIDDICA_BUILD_CUDA PROPERTY STRINGS AUTO ON OFF)

# ---------------------------------------------------------------------------
# CPU C++ backend (always built)
# ---------------------------------------------------------------------------
pybind11_add_module(sciddica_ss3_cpp cpp/sciddica_ss3_cpp/module.cpp)
target_include_directories(sciddica_ss3_cpp PRIVATE cpp)
if(MSVC)
  target_compile_options(sciddica_ss3_cpp PRIVATE /O2)
else()
  target_compile_options(sciddica_ss3_cpp PRIVATE -O3 -march=native -funroll-loops)
endif()

if(SCIDDICA_PGO_GENERATE)
  target_compile_options(sciddica_ss3_cpp PRIVATE -fprofile-generate)
  target_link_options(sciddica_ss3_cpp PRIVATE -fprofile-generate)
elseif(SCIDDICA_PGO_USE)
  target_compile_options(sciddica_ss3_cpp PRIVATE -fprofile-use -fprofile-correction)
  target_link_options(sciddica_ss3_cpp PRIVATE -fprofile-use)
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sciddica_ss3_cpp PRIVATE OpenMP::OpenMP_CXX)
endif()

install(TARGETS sciddica_ss3_cpp LIBRARY DESTINATION .)

# ---------------------------------------------------------------------------
# Optional CUDA backend
# ---------------------------------------------------------------------------
set(_sciddica_build_cuda OFF)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sciddica_ss3/cuda/all_cuda.cu")
  if(SCIDDICA_BUILD_CUDA STREQUAL "ON")
    message(FATAL_ERROR "CUDA backend sources are absent; use SCIDDICA_BUILD_CUDA=OFF or AUTO")
  endif()
  message(STATUS "CUDA backend sources absent; building CPU backend only")
elseif(NOT SCIDDICA_BUILD_CUDA STREQUAL "OFF")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit)
    if(CUDAToolkit_FOUND)
      set(_sciddica_build_cuda ON)
    endif()
  endif()
  if(NOT _sciddica_build_cuda)
    if(SCIDDICA_BUILD_CUDA STREQUAL "ON")
      message(FATAL_ERROR "SCIDDICA_BUILD_CUDA=ON but CUDA toolkit/compiler was not found")
    else()
      message(STATUS "SCIDDICA_BUILD_CUDA=AUTO: CUDA not available, skipping sciddica_ss3_cuda")
    endif()
  endif()
endif()

if(_sciddica_build_cuda)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    if(DEFINED ENV{SCIDDICA_CUDA_ARCHITECTURES} AND NOT "$ENV{SCIDDICA_CUDA_ARCHITECTURES}" STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "$ENV{SCIDDICA_CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures" FORCE)
    else()
      set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures" FORCE)
    endif()
  endif()

  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  pybind11_add_module(
    sciddica_ss3_cuda MODULE
    sciddica_ss3/cuda/all_cuda.cu
  )

  target_include_directories(sciddica_ss3_cuda PRIVATE sciddica_ss3/cuda)
  target_link_libraries(sciddica_ss3_cuda PRIVATE CUDA::cudart)
  target_compile_definitions(sciddica_ss3_cuda PRIVATE SCIDDICA_CUDA_ENABLED=1)

  if(MSVC)
    target_compile_options(sciddica_ss3_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
  else()
    target_compile_options(sciddica_ss3_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -fno-lto>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo -fno-lto>
    )
    target_link_options(sciddica_ss3_cuda PRIVATE -fno-lto)
    set_target_properties(sciddica_ss3_cuda PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
  endif()

  set_target_properties(sciddica_ss3_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  set_target_properties(sciddica_ss3_cuda PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  install(TARGETS sciddica_ss3_cuda LIBRARY DESTINATION .)
  message(STATUS "Building sciddica_ss3_cuda (arch=${CMAKE_CUDA_ARCHITECTURES})")
endif()
