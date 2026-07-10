cmake_minimum_required(VERSION 3.15)
project(wolverine_algorithm)

set(CMAKE_CXX_STANDARD 17)

# Create wolverine algorithm library
add_library(wolverine_algorithm STATIC
    src/wolverine.cpp
)

target_include_directories(wolverine_algorithm PUBLIC
    include
    hnsw_Wolverine  # Include real Wolverine hnswlib headers
)

target_compile_options(wolverine_algorithm PRIVATE
    -O3
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
)

find_package(OpenMP REQUIRED)
target_link_libraries(wolverine_algorithm PRIVATE
    OpenMP::OpenMP_CXX
)