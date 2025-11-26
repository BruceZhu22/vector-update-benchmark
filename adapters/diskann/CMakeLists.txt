# DiskANN Adapter
# NOTE: This adapter is not actually used in the benchmark to avoid symbol conflicts
# with CleANN. The "diskann" name in the benchmark uses CleANN implementation,
# which is based on DiskANN. We keep this file for reference and potential future use.

set(DISKANN_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/diskann)

# Create a minimal adapter library that doesn't register itself
add_library(diskann_adapter STATIC diskann_adapter.cpp)

target_include_directories(diskann_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${DISKANN_ROOT}/include
    ${MKL_INCLUDE_DIR}
)

target_compile_definitions(diskann_adapter PRIVATE
    USE_AVX2
)

# Link required libraries (minimal dependencies since we don't use this adapter)
find_package(OpenMP REQUIRED)
target_link_libraries(diskann_adapter PUBLIC 
    OpenMP::OpenMP_CXX
)

# No need to link libdiskann.a since this adapter is not actually used

# Set compile options
target_compile_options(diskann_adapter PRIVATE 
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)