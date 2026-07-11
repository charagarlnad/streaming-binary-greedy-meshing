cmake_minimum_required(VERSION 3.20)
project(sbgm_benchmark LANGUAGES CXX)

add_executable(sbgm_benchmark main.cpp)

target_compile_features(sbgm_benchmark PRIVATE cxx_std_17)

if(MSVC)
    target_compile_options(sbgm_benchmark PRIVATE /O2 /W4 /arch:AVX2)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(sbgm_benchmark PRIVATE -O3 -Wall -Wextra -mavx2 -mbmi -mbmi2)
endif()
