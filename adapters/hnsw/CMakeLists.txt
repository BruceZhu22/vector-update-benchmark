# HNSW Adapter CMakeLists.txt

# Find OpenMP
find_package(OpenMP REQUIRED)

# Create HNSW adapter library
add_library(hnsw_adapter
    hnsw_adapter.cpp
    hnsw_adapter.hpp
)

# Include directories
target_include_directories(hnsw_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/benchmark
    ${PROJECT_SOURCE_DIR}/algorithms/hnswlib
)

# Link with framework core and OpenMP
target_link_libraries(hnsw_adapter
    framework_core
    OpenMP::OpenMP_CXX
)

# Set C++ standard
set_target_properties(hnsw_adapter PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

# Compiler-specific optimizations
target_compile_options(hnsw_adapter PRIVATE
    -O3
    -march=native
    $<$<CONFIG:Debug>:-g>
    $<$<CONFIG:Release>:-DNDEBUG>
)