# Greator Adapter
# Greator is based on FreshDiskANN with topology-aware local update strategy

set(GREATOR_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/Greator)
set(GREATOR_BUILD ${GREATOR_ROOT}/build)

# Check if Greator library exists
if(NOT EXISTS ${GREATOR_BUILD}/src/libdiskann.a)
    message(WARNING "Greator library not found. Please build Greator first:")
    message(WARNING "  cd ${GREATOR_ROOT} && mkdir -p build && cd build && cmake .. && make -j")
    return()
endif()

# Include Greator headers
include_directories(${GREATOR_ROOT}/include)

# Find MKL
find_path(MKL_INCLUDE_DIR mkl.h HINTS /usr/include/mkl /opt/intel/mkl/include)
if(MKL_INCLUDE_DIR)
    include_directories(${MKL_INCLUDE_DIR})
endif()

find_library(MKL_RT mkl_rt HINTS /usr/lib/x86_64-linux-gnu /opt/intel/mkl/lib/intel64)

# Find TBB (required by Greator)
find_package(TBB QUIET)

# Create Greator adapter library
add_library(greator_adapter STATIC
    greator_adapter.cpp
)

target_include_directories(greator_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${GREATOR_ROOT}/include
)

target_compile_definitions(greator_adapter PRIVATE
    USE_AVX2
)

# Link required libraries
find_package(OpenMP REQUIRED)

# MKL libraries
set(MKL_LIBS "")
if(MKL_RT)
    list(APPEND MKL_LIBS ${MKL_RT})
    message(STATUS "Greator: Found MKL runtime library: ${MKL_RT}")
else()
    find_package(BLAS QUIET)
    find_package(LAPACK QUIET)
    if(BLAS_FOUND AND LAPACK_FOUND)
        list(APPEND MKL_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    else()
        message(WARNING "Neither MKL nor BLAS/LAPACK found - Greator may have linking issues")
    endif()
endif()

# Link Greator pre-built library
target_link_libraries(greator_adapter PUBLIC 
    ${GREATOR_BUILD}/src/libdiskann.a
    OpenMP::OpenMP_CXX
    aio
    ${MKL_LIBS}
)

# Link TBB if found
if(TBB_FOUND)
    target_link_libraries(greator_adapter PUBLIC TBB::tbb)
else()
    # Try to find tbb manually
    find_library(TBB_LIB tbb)
    if(TBB_LIB)
        target_link_libraries(greator_adapter PUBLIC ${TBB_LIB})
    endif()
endif()

# Set compile options
target_compile_options(greator_adapter PRIVATE 
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)

message(STATUS "Greator adapter configured successfully")

