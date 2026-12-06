cmake_minimum_required(VERSION 3.24)
project(prefill_patch_test LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
option(PREFILL_PATCH_BASELINE "Run the test against ordinary token routing" OFF)
add_executable(prefill_patch_test prefill_patch_test.cpp "${STRATA_SOURCE}/src/kernels/cuda/nemo_moe.cu")
target_compile_features(prefill_patch_test PRIVATE cxx_std_17)
target_include_directories(prefill_patch_test PRIVATE "${STRATA_SOURCE}/include")
if(PREFILL_PATCH_BASELINE)
  target_compile_definitions(prefill_patch_test PRIVATE PREFILL_PATCH_BASELINE=1)
endif()
target_link_libraries(prefill_patch_test PRIVATE
  "${STRATA_BUILD}/Release/strata_nemotron_kernels.lib"
  "${STRATA_BUILD}/Release/strata_nemotron_fp4.lib"
  CUDA::cudart CUDA::cublas CUDA::cublasLt)
