cmake_minimum_required(VERSION 3.18)
project(cuda_test LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# 只编译你当前目录有的 ex2.cu
add_executable(hello_world hello_world.cu)
target_link_libraries(hello_world CUDA::cudart)