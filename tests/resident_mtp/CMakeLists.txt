cmake_minimum_required(VERSION 3.24)
project(resident_mtp_test LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
add_executable(resident_mtp_test ../cuda/resident_mtp_test.cpp "${STRATA_SOURCE}/src/kernels/cuda/nemo_moe.cu")
target_compile_features(resident_mtp_test PRIVATE cxx_std_17)
target_include_directories(resident_mtp_test PRIVATE "${STRATA_SOURCE}/include")
target_link_libraries(resident_mtp_test PRIVATE
    "${STRATA_BUILD}/Release/strata_nemotron_kernels.lib"
    "${STRATA_BUILD}/Release/strata_nemotron_fp4.lib"
    CUDA::cudart CUDA::cublas CUDA::cublasLt)
