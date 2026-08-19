cmake_minimum_required(VERSION 3.18)
project(CudaImageProcessor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_processor main.cpp)

target_include_directories(cuda_processor PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(cuda_processor PRIVATE CUDA::nppig CUDA::nppif CUDA::nppc CUDA::cudart)
