# CleANN Adapter

# Find CleANN
set(CLEANN_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/CleANN)

# Include CleANN headers
include_directories(${CLEANN_ROOT}/include)

# Find MKL
find_path(MKL_INCLUDE_DIR mkl.h HINTS /usr/include/mkl /opt/intel/mkl/include)
if(MKL_INCLUDE_DIR)
    include_directories(${MKL_INCLUDE_DIR})
endif()

# Find MKL libraries - using runtime library for simplicity
find_library(MKL_RT mkl_rt HINTS /usr/lib/x86_64-linux-gnu /opt/intel/mkl/lib/intel64)

# CleANN sources
file(GLOB CLEANN_SOURCES 
    ${CLEANN_ROOT}/src/*.cpp
)

# Create CleANN adapter library
add_library(cleann_adapter STATIC
    cleann_adapter.cpp
    ${CLEANN_SOURCES}
)

target_include_directories(cleann_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CLEANN_ROOT}/include
)

target_compile_definitions(cleann_adapter PRIVATE
    USE_AVX2
)

# Link required libraries
find_package(OpenMP REQUIRED)

# Check if we have MKL libraries
set(MKL_LIBS "")
if(MKL_RT)
    list(APPEND MKL_LIBS ${MKL_RT})
    message(STATUS "Found MKL runtime library: ${MKL_RT}")
else()
    # Try system BLAS/LAPACK as fallback
    find_package(BLAS QUIET)
    find_package(LAPACK QUIET)
    if(BLAS_FOUND AND LAPACK_FOUND)
        list(APPEND MKL_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
        message(STATUS "Using system BLAS/LAPACK: ${MKL_LIBS}")
    else()
        message(WARNING "Neither MKL nor BLAS/LAPACK found - CleANN may have linking issues")
    endif()
endif()

target_link_libraries(cleann_adapter PUBLIC 
    OpenMP::OpenMP_CXX
    aio
    ${MKL_LIBS}
)

# Set compile options
target_compile_options(cleann_adapter PRIVATE 
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)